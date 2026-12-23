"""Trimmed rigid ICP with sampled-CAD initialization and exact mesh refinement."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

from weldstudio.core.models import CorrectionResult, IDENTITY, WeldError
from .cloud_io import load_point_cloud
from .common import matrix, number, observability, result, rigid, transform

__all__ = ["load_point_cloud", "sample_cad_point_cloud", "solve_icp_correction", "ICPCorrectionDetail"]


@dataclass(frozen=True)
class ICPCorrectionDetail:
    result: CorrectionResult
    rms_mm: float | None
    inlier_ratio: float
    iterations: int
    converged: bool


def sample_cad_point_cloud(part, geometry, *, n_points=1500, true_offset_matrix=IDENTITY,
                           noise_mm=0., outlier_ratio=0., seed=20261223) -> np.ndarray:
    if type(n_points) is not int or n_points < 1:
        raise WeldError("ERR_ICP", "采样点数无效")
    sigma = number(noise_mm, "点云噪声", 0)
    ratio = number(outlier_ratio, "离群比例", 0, 1)
    rng = np.random.default_rng(seed)
    mesh = geometry.world_mesh(part)
    cloud, _ = trimesh.sample.sample_surface(mesh, n_points, seed=rng)
    cloud += rng.normal(0., sigma, cloud.shape)
    count = round(n_points*ratio)
    if count:
        margin = np.linalg.norm(mesh.extents)*.2
        cloud[rng.choice(n_points, count, replace=False)] = rng.uniform(
            mesh.bounds[0]-margin, mesh.bounds[1]+margin, (count, 3))
    return transform(cloud, matrix(true_offset_matrix))


def _kabsch(source, target):
    a, b = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source-a).T @ (target-b))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    return rigid(rotation, b-rotation @ a)


def solve_icp_correction(part, geometry, observed_points, *, init_matrix=IDENTITY, max_iters=60,
                         tol=1e-5, trim_fraction=.85, max_correspondence_mm=50.,
                         reference_points=3000, seed=20261223) -> ICPCorrectionDetail:
    try:
        cloud = np.asarray(observed_points, dtype=float)
    except (TypeError, ValueError) as exc:
        raise WeldError("ERR_ICP", "点云必须为 N×3") from exc
    if (cloud.ndim != 2 or cloud.shape[1] != 3 or len(cloud) < 12 or not np.isfinite(cloud).all()
            or type(max_iters) is not int or max_iters < 1
            or type(reference_points) is not int or reference_points < 12
            or not 0 < number(trim_fraction, "保留比例") <= 1
            or number(tol, "收敛阈值") <= 0 or number(max_correspondence_mm, "匹配半径") <= 0):
        raise WeldError("ERR_ICP", "点云不足、非有限坐标或配准参数错误")
    mesh = geometry.world_mesh(part)
    # Never reuse the measurement sampler's stream, even for the same user seed.
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    reference, _ = trimesh.sample.sample_surface(mesh, reference_points, seed=rng)
    tree = cKDTree(reference)
    pose = matrix(init_matrix)
    minimum = max(12, int(np.ceil(.35*len(cloud))))
    size = np.linalg.norm(mesh.extents)
    keep = int(len(cloud)*trim_fraction)
    ratio, rms, converged = 0., None, False

    def subset(distance):
        valid = np.flatnonzero(distance <= max_correspondence_mm)
        if len(valid) <= keep or keep == 0:
            return valid[:keep]
        cutoff = np.partition(distance[valid], keep-1)[keep-1]
        # Include ties within numerical precision, especially exact inliers
        # where arbitrary tie breaking can remove an entire face direction.
        return valid[distance[valid] <= cutoff+1e-8]

    # Solve in local CAD coordinates. Only the sampled points and triangle
    # queries live there; pose always maps nominal world to observed world.
    warmup = min(12, max_iters//2)
    previous_rms = np.inf
    for i in range(1, max_iters+1):
        local = (cloud-pose[:3, 3]) @ pose[:3, :3]
        if i <= warmup:
            distance, nearest = tree.query(local)
            selected = subset(distance)
            if len(selected) < minimum:
                break
            pose = _kabsch(reference[nearest[selected]], cloud[selected])
            continue
        closest, distance, faces = trimesh.proximity.closest_point(mesh, local)
        selected = subset(distance)
        if len(selected) < minimum:
            break
        # Keep under-represented side faces during approach to the solution.
        # The final fit and statistics always use the requested trim.
        if i <= warmup+5:
            radius = size*(.035, .035, .015, .005, .002)[i-warmup-1]
            gate = min(max_correspondence_mm, max(radius, 5*np.median(distance[selected])))
            selected = np.flatnonzero(distance <= gate)
        n = mesh.face_normals[faces[selected]]
        x, y = local[selected], closest[selected]
        design = np.column_stack((n, np.cross(x, n)))
        rhs = np.sum((y-x)*n, axis=1)
        if i > warmup+5:
            # Taper the trim boundary so points exchanging rank at the cutoff
            # cannot produce a persistent two-cycle.
            cutoff = max(distance[selected].max(), 1e-8)
            weight = np.minimum(1., 10*(1.-distance[selected]/cutoff))
            design, rhs = weight[:, None]*design, weight*rhs
        delta, _, rank, _ = np.linalg.lstsq(design, rhs, rcond=1e-9)
        if rank < 6:
            break
        step = rigid(Rotation.from_rotvec(delta[3:]).as_matrix(), delta[:3])
        pose = pose @ np.linalg.inv(step)
        if i > warmup+5:
            step_mm = np.linalg.norm(delta[:3])+size*np.linalg.norm(delta[3:])
            rms = float(np.sqrt(np.mean(distance[selected]**2)))
            if step_mm < tol or (step_mm < .001 and abs(previous_rms-rms) < tol):
                converged = True
                break
            previous_rms = rms

    local = (cloud-pose[:3, 3]) @ pose[:3, :3]
    closest, distance, faces = trimesh.proximity.closest_point(mesh, local)
    selected = subset(distance)
    gate = min(max_correspondence_mm, 1.5)
    ratio = float(np.mean(distance <= gate))
    if len(selected):
        rms = float(np.sqrt(np.mean(distance[selected]**2)))
        rank, condition = observability(closest[selected], mesh.face_normals[faces[selected]])
        converged = bool(converged and len(selected) >= minimum and rank == 6
                         and condition >= .001 and ratio >= .5 and rms <= .75)
    else:
        converged = False
    confidence = ratio/(1+rms) if converged else 0.
    return ICPCorrectionDetail(result(pose, "icp", confidence), rms, ratio, i, converged)
