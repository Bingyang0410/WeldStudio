"""Offline touch planning on mesh patches and measured-point to nominal-plane fitting."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from weldstudio.core.models import CorrectionResult, WeldError
from .common import matrix, number, observability, result, rigid


@dataclass(frozen=True)
class TouchPoint:
    target: tuple
    normal: tuple
    origin: tuple


@dataclass(frozen=True)
class TouchProbePlan:
    part_id: str
    points: tuple[TouchPoint, ...]
    backoff_mm: float
    travel_mm: float
    rank: int
    translation_rank: int
    part_matrix: tuple


@dataclass(frozen=True)
class TouchMeasurement:
    index: int
    hit: bool
    point: tuple | None
    reason: str = ""


@dataclass(frozen=True)
class TouchCorrectionDetail:
    result: CorrectionResult
    rms_mm: float
    max_residual_mm: float
    residuals_mm: tuple
    hit_count: int
    converged: bool
    mode: str
    rank: int


def _rays(mesh, origins, normals, travel):
    locations, indices, faces = mesh.ray.intersects_location(origins, -normals, multiple_hits=False)
    return {int(i): (p, face) for i, p, face in zip(indices, locations, faces)
            if np.linalg.norm(p-origins[i]) <= travel}


def plan_touch_points(part, geometry, *, backoff_mm=15., travel_mm=40.) -> TouchProbePlan:
    backoff = number(backoff_mm, "退距")
    travel = number(travel_mm, "行程")
    if not 0 < backoff < travel:
        raise WeldError("ERR_TOUCH", "探针行程必须大于正退距")
    mesh = geometry.world_mesh(part)
    # Distributed interior samples avoid edges and furnish rotational lever arms.
    faces = np.argsort(-mesh.area_faces, kind="stable")[:160]
    faces = faces[mesh.area_faces[faces] > 1e-8]
    if not len(faces):
        raise WeldError("ERR_TOUCH", "无有效触测面")
    bary = np.array([[.34, .33, .33], [.6, .2, .2], [.2, .6, .2], [.2, .2, .6]])
    targets = (bary @ mesh.triangles[faces]).reshape(-1, 3)
    normals = np.repeat(mesh.face_normals[faces], len(bary), axis=0)
    origins = targets+backoff*normals
    hits = _rays(mesh, origins, normals, travel)
    selected = [i for i, (p, _) in sorted(hits.items()) if np.linalg.norm(targets[i]-p) < 1e-5]
    if not selected:
        raise WeldError("ERR_TOUCH", "无可达触测点")
    rank, _ = observability(targets[selected], normals[selected])
    translation = int(np.linalg.matrix_rank(normals[selected], tol=1e-6))
    if translation < 3:
        raise WeldError("ERR_TOUCH_DEGENERATE", f"平移可观维度 {translation}/3，刚体 {rank}/6")
    points = tuple(TouchPoint(tuple(targets[i]), tuple(normals[i]), tuple(origins[i])) for i in selected)
    return TouchProbePlan(part.id, points, backoff, travel, rank, translation, tuple(part.matrix))


def simulate_touch_probe(part, geometry, true_offset_matrix, probe_plan, *, noise_mm=0.,
                         seed=20261223) -> tuple[TouchMeasurement, ...]:
    if part.id != probe_plan.part_id or tuple(part.matrix) != probe_plan.part_matrix:
        raise WeldError("ERR_TOUCH", "工件或位姿与触测计划不符")
    sigma = number(noise_mm, "触测噪声", 0)
    original = geometry.world_mesh(part)
    mesh = original.copy().apply_transform(matrix(true_offset_matrix))
    origins = np.array([p.origin for p in probe_plan.points])
    normals = np.array([p.normal for p in probe_plan.points])
    hits = _rays(mesh, origins, normals, probe_plan.travel_mm)
    rng = np.random.default_rng(seed)
    samples = []
    for i, n in enumerate(normals):
        if i not in hits:
            samples.append(TouchMeasurement(i, False, None, "miss"))
            continue
        hit, face = hits[i]
        # Identify the contacted mesh patch by its original index. A blocked
        # stroke is not a measurement of the requested plane.
        target = probe_plan.points[i].target
        valid = (original.face_normals[face] @ n > 1.-1e-7 and
                 abs((original.triangles[face, 0]-target) @ n) < 1e-6)
        samples.append(TouchMeasurement(i, bool(valid), tuple(hit+rng.normal(0, sigma)*n),
                                        "" if valid else "other_face"))
    return tuple(samples)


def _planar_observability(points, normals):
    xy = points[:, :2]
    scale = max(1., float(np.linalg.norm(xy - xy.mean(axis=0), axis=1).max())) if len(xy) else 1.
    yaw = (points[:, 0] * normals[:, 1] - points[:, 1] * normals[:, 0]) / scale
    jac = np.column_stack((normals[:, 0], normals[:, 1], yaw))
    values = np.linalg.svd(jac, compute_uv=False)
    if not len(values) or values[0] <= 1e-12:
        return 0, 0.
    rank = int(np.sum(values > values[0] * 1e-3))
    return rank, float(values[-1] / values[0])


def solve_touch_correction(probe_plan, measurements, *, mode="auto") -> TouchCorrectionDetail:
    if mode not in ("auto", "translation", "rigid", "planar"):
        raise WeldError("ERR_TOUCH", "未知求解模式")
    hits, seen = [], set()
    for value in measurements:
        i = value.index
        if type(i) is not int or i in seen or not 0 <= i < len(probe_plan.points):
            raise WeldError("ERR_TOUCH", "测点编号重复或越界")
        seen.add(i)
        if value.hit:
            if value.point is None or len(value.point) != 3 or not np.isfinite(value.point).all():
                raise WeldError("ERR_TOUCH", "触测坐标无效")
            hits.append((probe_plan.points[i], value.point))
    count = len(hits)
    if count < 3 or count < .35*len(probe_plan.points):
        raise WeldError("ERR_TOUCH_DEGENERATE", f"有效触测不足 {count}/{len(probe_plan.points)}")
    points = np.array([target.target for target, _ in hits])
    normals = np.array([target.normal for target, _ in hits])
    observed = np.array([value for _, value in hits])
    rank, condition = observability(observed, normals)
    if mode == "auto":
        mode = "rigid" if probe_plan.rank == 6 else "translation"
    rigid_mode = mode == "rigid"
    planar_mode = mode == "planar"
    if planar_mode:
        p_rank, p_cond = _planar_observability(observed, normals)
        if p_rank < 3 or p_cond < .001:
            raise WeldError("ERR_TOUCH_DEGENERATE", f"平面贴台约束退化，秩 {p_rank}/3")
    else:
        values = np.linalg.svd(normals, compute_uv=False)
        if values[-1] < values[0]*1e-3 or (rigid_mode and (rank < 6 or condition < .001)):
            raise WeldError("ERR_TOUCH_DEGENERATE", f"测点约束退化，秩 {rank}/6")

    def _pose(params):
        if planar_mode:
            return Rotation.from_euler("z", params[2]).as_matrix(), np.array([params[0], params[1], 0.])
        rotation = Rotation.from_rotvec(params[3:]).as_matrix() if rigid_mode else np.eye(3)
        return rotation, params[:3]

    def residual(params):
        rotation, shift = _pose(params)
        return np.sum(((observed-shift) @ rotation-points)*normals, axis=1)

    # Front-most ray hits can be on a different face after motion. Keep them
    # in the residual report; robust fitting prevents them dominating the pose.
    dof = 6 if rigid_mode else 3
    fit = least_squares(residual, np.zeros(dof), loss="soft_l1", f_scale=.05,
                        xtol=1e-12, ftol=1e-12, gtol=1e-12)
    errors = residual(fit.x)
    retained = abs(errors) <= max(.15, 4*np.median(abs(errors)))
    if retained.sum() < dof or retained.mean() < .7:
        raise WeldError("ERR_TOUCH_DEGENERATE", "一致触点不足")
    if not retained.all():
        fit = least_squares(lambda x: residual(x)[retained], fit.x)
    errors = residual(fit.x)
    rms = float(np.sqrt(np.mean(errors**2)))
    inlier_rms = float(np.sqrt(np.mean(errors[retained]**2)))
    rotation, shift = _pose(fit.x)
    if planar_mode:
        # Enforce exact zero Z/Rx/Ry so flush-mounted parts never sink into the bearing surface.
        rotation = Rotation.from_euler("z", float(fit.x[2])).as_matrix()
        rotation[2, :] = (0., 0., 1.)
        rotation[:, 2] = (0., 0., 1.)
        shift = np.array([float(fit.x[0]), float(fit.x[1]), 0.])
        rank, condition = _planar_observability(observed[retained], normals[retained] @ rotation.T)
        good = rank == 3 and condition >= .001
    else:
        rank, condition = observability(observed[retained], normals[retained] @ rotation.T)
        good = rank == 6 and condition >= .001 if rigid_mode else np.linalg.matrix_rank(normals[retained]) == 3
    converged = bool(fit.success and good and inlier_rms <= .5)
    confidence = retained.sum()/len(probe_plan.points)/(1+inlier_rms)
    if not rigid_mode and not planar_mode and probe_plan.rank < 6:
        confidence *= .5
    corrected = result(rigid(rotation, shift), "touch", confidence if converged else 0.)
    return TouchCorrectionDetail(corrected, rms, float(max(abs(errors))), tuple(map(float, errors)),
                                 count, converged, mode, rank)
