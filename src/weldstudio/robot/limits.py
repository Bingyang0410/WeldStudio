"""Joint and singularity checks in the robot base frame. No optimizer calls."""
import numpy as np

from weldstudio.core.models import (
    Diagnostic, PE_JOINT_FLIP, PE_JOINT_LIMIT, PE_JOINT_WRAP, PE_SINGULARITY,
)
from .kinematics import _walk, joint_vector


def check_limits(kin, q_deg):
    q = joint_vector(kin, q_deg)
    return [Diagnostic(PE_JOINT_LIMIT, dict(joint=j.name, q=float(value),
                                            limit=[j.lower, j.upper]))
            for j, value in zip(kin.active, q) if not j.lower <= value <= j.upper]


def check_jump(kin, prev_q, q_deg, threshold_deg=30.):
    """Compare physical (unwrapped) shaft positions, not aliases modulo one turn."""
    delta = joint_vector(kin, q_deg)-joint_vector(kin, prev_q)
    return [Diagnostic(PE_JOINT_FLIP, dict(joint=j.name, delta_deg=float(v),
                                           threshold_deg=threshold_deg))
            for j, v in zip(kin.active, delta) if j.kind != "prismatic" and abs(v) > threshold_deg]


def check_wrap(kin, trajectory, *, wrapped=False):
    """Report each excursion beyond a net turn. Set wrapped for modulo-360 encoder inputs."""
    totals = np.zeros(kin.dof)
    prev = None
    events = []
    for station, q in enumerate(trajectory):
        current = joint_vector(kin, q)
        if prev is not None:
            for i, j in enumerate(kin.active):
                if j.kind == "prismatic" or j.upper-j.lower <= 360.:
                    continue
                delta = current[i]-prev[i]
                if wrapped and abs(delta) > 180:
                    delta = (delta+180.) % 360. - 180.
                old = totals[i]
                totals[i] += delta
                if abs(totals[i]) > 360 and (abs(old) <= 360 or old*totals[i] < 0):
                    events.append(Diagnostic(PE_JOINT_WRAP, dict(
                        joint=j.name, station=station, wrap_total=float(totals[i]))))
        prev = current.copy()
    return events


def _jacobian(kin, q):
    axes, centers = [], []
    frame = None
    for j, origin, frame in _walk(kin, q):
        if j.kind != "fixed":
            axes.append(origin[:3, :3] @ j.axis)
            centers.append(origin[:3, 3])
    J = np.zeros((6, kin.dof))
    if axes:
        J[:3] = np.cross(axes, frame[:3, 3]-centers).T
        J[3:] = np.asarray(axes).T
        for i, j in enumerate(kin.active):
            if j.kind == "prismatic":
                J[:3, i], J[3:, i] = axes[i], 0.
    return J, axes, centers, frame


def geometric_jacobian(kin, q_deg, *, with_pose=False):
    """6×n flange twist Jacobian. Top rows mm/rad, bottom rad/rad (linear axes per mm)."""
    jac, _, _, flange = _jacobian(kin, q_deg)
    return (jac, flange) if with_pose else jac


def _classify(axes, centers, null, tolerance):
    # Physical degeneracies for an anthropomorphic arm with a spherical wrist.
    if len(axes) == 6:
        if np.linalg.norm(np.cross(axes[3], axes[5])) < tolerance:
            return "wrist"
        upper = centers[2]-centers[1]
        fore = centers[4]-centers[2]
        if np.linalg.norm(np.cross(upper, fore)) <= tolerance*np.linalg.norm(upper)*np.linalg.norm(fore):
            return "elbow"
        lever = centers[4]-centers[0]
        if np.linalg.norm(np.cross(axes[0], lever)) <= tolerance*np.linalg.norm(lever):
            return "shoulder"
    # For nonstandard chains this is a heuristic: dominant null-space joint.
    i = int(np.argmax(abs(null)))
    return "shoulder" if i < 2 else "elbow" if i == 2 else "wrist"


def _normalized_jacobian(kin, q_deg, length_mm):
    J, axes, centers, _ = _jacobian(kin, q_deg)
    length = max(kin.reach_mm, 1.) if length_mm is None else length_mm
    if not np.isfinite(length) or length <= 0:
        raise ValueError("特征长度无效")
    J[:3] /= length
    for i, j in enumerate(kin.active):
        if j.kind == "prismatic":
            J[:, i] *= length
    return J, axes, centers, length


def manipulability_ratio(kin, q_deg):
    """Dimensionless sigma_min / sigma_max with the same scaling as diagnostics."""
    J, _, _, _ = _normalized_jacobian(kin, q_deg, None)
    values = np.linalg.svd(J, compute_uv=False)
    return float(values[-1]/values[0]) if len(values) and values[0] else 0.


def check_singularity(kin, q_deg, threshold=1e-3, *, length_mm=None):
    if not 0 < threshold <= 1:
        raise ValueError("奇异阈值无效")
    J, axes, centers, length = _normalized_jacobian(kin, q_deg, length_mm)
    if not kin.dof:
        return []
    u, values, vt = np.linalg.svd(J, full_matrices=False)
    ratio = float(values[-1]/values[0]) if values[0] else 0.
    if ratio >= threshold:
        return []
    return [Diagnostic(PE_SINGULARITY, dict(
        sigma_min=float(values[-1]), sigma_max=float(values[0]), ratio=ratio,
        type=_classify(axes, centers, vt[-1], threshold), length_mm=length,
        direction=u[:, -1].tolist(), joint_direction=vt[-1].tolist()))]
