"""Base-frame kinematics. Public vectors contain movable joints only (deg/mm)."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from math import atan2, inf, radians
import warnings

import numpy as np
from ikpy.inverse_kinematics import IKConvergenceWarning
from scipy.spatial.transform import Rotation

from weldstudio.core.models import (
    Diagnostic, PE_IK_NO_CONVERGE, PE_IK_UNREACHABLE, PE_JOINT_LIMIT, WeldError,
)
from weldstudio.core.schema import check_matrix
from .urdf_loader import RobotKin

POSITION_MM = .1
ORIENTATION_RAD = .001
DEFAULT_BUDGET = 80
_DLS = ContextVar("weldstudio_ik_dls", default=True)


@contextmanager
def dls_mode(enabled):
    """Thread/task-local solver selection, including nested planning and wrist probes."""
    token = _DLS.set(enabled)
    try:
        yield
    finally:
        _DLS.reset(token)


def _matrix(values):
    m = np.asarray(values, dtype=float)
    if m.shape not in ((16,), (4, 4)):
        raise WeldError("ERR_INVALID_MATRIX", "需要 4×4 刚性变换")
    check_matrix(tuple(m.flat))
    return m.reshape(4, 4)


def joint_vector(kin, values):
    q = np.asarray(values, dtype=float)
    if q.shape != (kin.dof,) or not np.isfinite(q).all():
        raise WeldError("ERR_JOINT_VECTOR", f"需要 {kin.dof} 个有限关节值")
    return q


def _walk(kin, values):
    """Independent FK, yielding the joint frame before motion and child after motion."""
    values = joint_vector(kin, values)
    # One SciPy conversion per chain, with the same radians and axis order.
    rotations = [j.axis*radians(v) for j, v in zip(kin.active, values) if j.kind != "prismatic"]
    matrices = iter(Rotation.from_rotvec(rotations).as_matrix()) if rotations else iter(())
    linear = iter(v for j, v in zip(kin.active, values) if j.kind == "prismatic")
    frame = np.eye(4)
    for joint in kin.joints:
        origin = frame @ joint.origin
        frame = origin.copy()
        if joint.kind == "prismatic":
            frame[:3, 3] += origin[:3, :3] @ joint.axis * next(linear)
        elif joint.kind != "fixed":
            rot = next(matrices)
            frame[:3, :3] = origin[:3, :3] @ rot
        yield joint, origin, frame


def link_transforms(kin: RobotKin, q_deg) -> dict[str, np.ndarray]:
    """T_base_link for every link including base_link and the fixed flange."""
    frames = {"base_link": np.eye(4)}
    for j, _, frame in _walk(kin, q_deg):
        frames[j.child] = frame
    return frames


def fk(kin: RobotKin, q_deg) -> np.ndarray:
    return link_transforms(kin, q_deg)["tool_flange"]


def world_tcp(kin: RobotKin, q_deg, base_matrix, tcp_matrix) -> np.ndarray:
    return _matrix(base_matrix) @ fk(kin, q_deg) @ _matrix(tcp_matrix)


def residuals(actual, target):
    """Euclidean translation and geodesic SO(3) angle, in mm and radians."""
    return (float(np.linalg.norm(actual[:3, 3]-target[:3, 3])),
            float(Rotation.from_matrix(actual[:3, :3].T @ target[:3, :3]).magnitude()))


@dataclass(frozen=True)
class IKSolution:
    q_deg: tuple[float, ...]
    residual_mm: float
    orientation_error_rad: float
    within_limits: bool
    wrist_flip: bool
    code: str | None
    detail: dict

    @property
    def converged(self):
        return self.code is None


@dataclass(frozen=True)
class IKResult:
    solution: IKSolution | None
    diagnostics: tuple[Diagnostic, ...]
    attempts: int


def default_seeds(kin):
    """Two shoulder sides and two wrist branches; these do not enumerate all roots."""
    patterns = ((10, -60, 85, 15, -50, 30), (10, -60, 85, -150, 50, -150),
                (-150, 55, -80, 15, -55, 30), (-150, 55, -80, -150, 55, -150))
    home = kin.model.joint_zeros or (0.,)*kin.dof
    seeds = []
    for pattern in patterns:
        values = []
        for i, joint in enumerate(kin.active):
            value = home[i] if i >= 6 or joint.kind == "prismatic" else pattern[i]
            values.append(min(joint.upper, max(joint.lower, value)))
        seed = tuple(values)
        if seed not in seeds:
            seeds.append(seed)
    return seeds


def _seeds(kin, seeds_deg):
    if seeds_deg is None:
        return default_seeds(kin)
    values = np.asarray(list(seeds_deg), dtype=float)
    if values.size == 0:
        return default_seeds(kin)
    if values.ndim == 1:
        values = values[None, :]
    return [tuple(joint_vector(kin, v).tolist()) for v in values]


def _equivalent(kin, q, reference):
    """Keep continuous rotations near the previous unwrapped station, within physical stops."""
    result = np.array(q, dtype=float)
    for i, joint in enumerate(kin.active):
        if joint.kind == "prismatic":
            continue
        shift = round((reference[i]-result[i])/360.)
        if joint.lower <= result[i]+360.*shift <= joint.upper:
            result[i] += 360.*shift
    return result


def _sphere_gap(kin, target):
    return float(np.linalg.norm(target[:3, 3]-kin.reach_center_mm))-kin.reach_mm


def _wrist_gap(kin, target):
    envelope = kin.wrist_envelope
    if envelope is None:
        return -inf
    center, radius, offset = envelope
    # An orientation error theta can move the inferred wrist by at most
    # 2*sin(theta/2)*|offset| <= theta*|offset|. Also allow translation tolerance.
    wrist = target[:3, 3] + target[:3, :3] @ offset
    return float(np.linalg.norm(wrist-center)-radius-ORIENTATION_RAD*np.linalg.norm(offset)-1e-6)


def _outside(kin, target, reference, gap):
    # No optimization on a geometric rejection. Do not claim a true nearest pose.
    pos, ang = residuals(fk(kin, reference), target)
    detail = dict(reason="outside_envelope", target_mm=target[:3, 3].tolist(),
                  residual_mm=pos, orientation_error_rad=ang, seed_count=0,
                  residual_at="reference_pose", nearest_distance_mm=gap,
                  distance_kind="sphere_lower_bound")
    within = all(j.lower <= x <= j.upper for j, x in zip(kin.active, reference))
    return IKSolution(tuple(reference), pos, ang, within, False, PE_IK_UNREACHABLE, detail)


def _candidate(kin, target, seed, budget):
    initial = np.zeros(len(kin.joints))
    mask = kin.chain.active_joints_mask
    initial[mask] = np.asarray(seed)*kin.solver_scale
    solver_target = target.copy()
    solver_target[:3, 3] *= .001
    if kin.dof:
        # The numerical backend assumes SI. No SI values escape the adapter.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IKConvergenceWarning)
            result = kin.chain.inverse_kinematics_frame(
                solver_target, initial_position=initial, orientation_mode="all",
                optimizer_budget=budget, backend="numpy")
        if not np.isfinite(result).all():
            return IKSolution(tuple(seed), inf, inf, False, False, PE_IK_NO_CONVERGE, dict(
                reason="nonfinite_solver_output", seed_count=1, optimizer_budget=budget,
                residual_mm=None, orientation_error_rad=None, nearest_distance_mm=None,
                target_mm=target[:3, 3].tolist()))
        q = _equivalent(kin, result[mask]/kin.solver_scale, seed)
    else:
        q = np.empty(0)
    # Never accept on optimizer status alone. This path does not call ikpy FK.
    pos, ang = residuals(fk(kin, q), target)
    within = all(j.lower <= x <= j.upper for j, x in zip(kin.active, q))
    code = None
    if not within:
        code = PE_JOINT_LIMIT
    elif pos > POSITION_MM or ang > ORIENTATION_RAD:
        code = PE_IK_NO_CONVERGE
    detail = dict(residual_mm=pos, orientation_error_rad=ang, optimizer_budget=budget,
                  seed_count=1, nearest_distance_mm=pos, target_mm=target[:3, 3].tolist())
    return IKSolution(tuple(q.tolist()), pos, ang, within, bool(len(q) >= 5 and q[4] < 0), code, detail)


def ik_all(kin: RobotKin, target_flange_matrix, seeds_deg=None, *,
           optimizer_budget=DEFAULT_BUDGET) -> list[IKSolution]:
    """One audited attempt per seed, including failures. Filter on .converged before use."""
    target = _matrix(target_flange_matrix)
    if not isinstance(optimizer_budget, int) or optimizer_budget < 1:
        raise ValueError("optimizer_budget 应为正整数")
    seeds = _seeds(kin, seeds_deg)
    gap = _sphere_gap(kin, target)
    if gap > POSITION_MM:
        return [_outside(kin, target, seed, gap) for seed in seeds]
    return [_candidate(kin, target, seed, optimizer_budget) for seed in seeds]


def _rank(kin, candidate, previous, penalty):
    error = candidate.residual_mm/POSITION_MM + candidate.orientation_error_rad/ORIENTATION_RAD
    motion = 0. if previous is None else np.abs(candidate.q_deg-previous).sum()
    margin = min((min(value-j.lower, j.upper-value)
                  for j, value in zip(kin.active, candidate.q_deg)), default=inf)
    return error + penalty*motion + .1/(1.+margin)


def _warm_dls(kin, target, previous, budget, jump_deg):
    """Local 6R continuation only. All failures leave the original seed untouched."""
    from .limits import check_limits, check_singularity, geometric_jacobian
    if (kin.dof != 6 or any(j.kind == "prismatic" for j in kin.active)
            or budget < 3 or check_limits(kin, previous)):
        return None
    q = previous
    j, actual = geometric_jacobian(kin, q, with_pose=True)
    scale = max(kin.reach_mm*.35, 1.)

    def error(m):
        e = np.empty(6)
        e[:3] = (target[:3, 3]-m[:3, 3])/scale
        r = target[:3, :3] @ m[:3, :3].T
        # Local SO(3) logarithm. Outside the local chart defer to multistart IK.
        cosine = .5*(np.trace(r)-1.)
        if cosine < .8:
            e[3:] = inf
        else:
            v = np.array((r[2, 1]-r[1, 2], r[0, 2]-r[2, 0], r[1, 0]-r[0, 1]))*.5
            sine = float(v @ v)**.5
            e[3:] = v if sine < 1e-8 else v*(atan2(sine, cosine)/sine)
        return e

    delta = error(actual)
    # Do not change global branch search or exact revalidation of a supplied pose.
    if delta @ delta > .25 or np.array_equal(actual, target):
        return None
    damping = 1e-4
    j[:3] /= scale
    for iteration in range(min(10, budget)+1):
        if delta @ delta < 1e-17:
            pos, ang = residuals(fk(kin, q), target)
            if (pos >= POSITION_MM or ang >= ORIENTATION_RAD or check_limits(kin, q)
                    or _jumps(kin, previous, q, jump_deg) or check_singularity(kin, q, threshold=.003)):
                return None
            detail = dict(solver="dls", iterations=iteration, residual_mm=pos, orientation_error_rad=ang,
                          optimizer_budget=budget, seed_count=1, nearest_distance_mm=pos,
                          target_mm=target[:3, 3].tolist())
            return IKSolution(tuple(q.tolist()), pos, ang, True, bool(q[4] < 0), None, detail)
        if iteration >= min(10, budget):
            break
        h = j.T @ j
        h.flat[::7] += damping*damping
        try:
            step = np.rad2deg(np.linalg.solve(h, j.T @ delta))
        except np.linalg.LinAlgError:
            return None
        if not np.isfinite(step).all():
            return None
        for fraction in (1., .5, .25, .125):
            trial = q + fraction*step
            if any(x <= a.lower+1e-7 or x >= a.upper-1e-7 for a, x in zip(kin.active, trial)):
                return None
            next_j, trial_pose = geometric_jacobian(kin, trial, with_pose=True)
            next_error = error(trial_pose)
            if next_error @ next_error < delta @ delta:
                next_j[:3] /= scale
                j, q, delta = next_j, trial, next_error
                damping = max(1e-6, damping*.5) if fraction == 1. else damping*2
                break
        else:
            damping *= 10.
    return None


def recovery_seeds(kin):
    """Opposite shoulder and folded-elbow starts, never changes to Home or joint bounds."""
    if kin.dof != 6 or any(j.kind == "prismatic" for j in kin.active):
        return []
    patterns = [(side*90., 115., -183., 0., -40., side*90.) for side in (1., -1.)]
    return [tuple(min(j.upper, max(j.lower, q)) for j, q in zip(kin.active, seed))
            for seed in patterns]


def solve_ik(kin: RobotKin, target_flange_matrix, seeds_deg=None, *, prev_q=None,
             optimizer_budget=DEFAULT_BUDGET, jump_deg=30., penalty=.01,
             retry=True, use_dls=None) -> IKResult:
    """Diagnostic variant of ik_best. A budget-exhausted search is not a geometric proof."""
    target = _matrix(target_flange_matrix)
    previous = None if prev_q is None else joint_vector(kin, prev_q)
    excess = _sphere_gap(kin, target)
    if excess > POSITION_MM:
        reference = previous if previous is not None else (kin.model.joint_zeros or (0.,)*kin.dof)
        rejected = _outside(kin, target, reference, excess)
        return IKResult(None, (Diagnostic(PE_IK_UNREACHABLE, rejected.detail),), 0)

    wrist_gap = _wrist_gap(kin, target)
    if wrist_gap > POSITION_MM:
        reference = previous if previous is not None else (kin.model.joint_zeros or (0.,)*kin.dof)
        detail = _outside(kin, target, reference, wrist_gap).detail
        detail.update(reason="outside_wrist_envelope", distance_kind="wrist_lower_bound",
                      wrist_gap_mm=wrist_gap, reference_residual_mm=detail["residual_mm"])
        return IKResult(None, (Diagnostic(PE_IK_UNREACHABLE, detail),), 0)

    attempts = []
    if previous is not None:
        if (_DLS.get() if use_dls is None else use_dls):
            if not isinstance(optimizer_budget, int) or optimizer_budget < 1:
                raise ValueError("optimizer_budget 应为正整数")
            fast = _warm_dls(kin, target, previous, optimizer_budget, jump_deg)
            if fast is not None:
                return IKResult(fast, (), 1)
        warm = ik_all(kin, target, [previous], optimizer_budget=optimizer_budget)[0]
        if warm.converged and not _jumps(kin, previous, warm.q_deg, jump_deg):
            return IKResult(warm, (), 1)
        attempts.append(warm)

    seeds = _seeds(kin, seeds_deg)
    if previous is not None:
        seeds = list(dict.fromkeys([*seeds, *default_seeds(kin)]))
    attempts.extend(ik_all(kin, target, seeds, optimizer_budget=optimizer_budget))
    expanded = []
    if retry and not any(s.converged for s in attempts):
        expanded = list(dict.fromkeys([*seeds, *default_seeds(kin)]))
        attempts.extend(ik_all(kin, target, expanded, optimizer_budget=2*optimizer_budget))
    fallback = []
    if expanded and previous is not None and not any(s.converged for s in attempts):
        # Preserve the ordinary branch and cold-start budget. Retry only failed
        # continuation searches, with the same residual and mechanical checks.
        fallback = [seed for seed in recovery_seeds(kin) if seed not in expanded]
        for seed in fallback:
            result = _candidate(kin, target, seed, 2*optimizer_budget)
            attempts.append(replace(result, detail=dict(result.detail, recovery_seed_deg=seed,
                                                        seed_count=len(attempts)+1)))
    valid = [s for s in attempts if s.converged]
    if not valid:
        closest = min(attempts, key=lambda s: s.residual_mm)
        exhausted = len(expanded) > 1 and any(np.isfinite(s.residual_mm) for s in attempts)
        code = PE_IK_UNREACHABLE if exhausted else PE_IK_NO_CONVERGE
        detail = dict(closest.detail, seed_count=len(attempts), recovery_seeds=len(fallback),
                      optimizer_budget=optimizer_budget*(2 if retry else 1),
                      reason="search_exhausted" if exhausted else "no_convergence",
                      distance_kind="best_attempt_estimate")
        return IKResult(None, (Diagnostic(code, detail),), len(attempts))
    if previous is not None:
        valid = [replace(s, q_deg=tuple(_equivalent(kin, s.q_deg, previous).tolist())) for s in valid]
    best = min(valid, key=lambda s: _rank(kin, s, previous, penalty))
    warnings_out = () if previous is None else _jumps(kin, previous, best.q_deg, jump_deg)
    if warnings_out:
        previous_mm, _ = residuals(fk(kin, previous), target)
        warnings_out = tuple(Diagnostic(d.code, dict(d.detail, previous_residual_mm=previous_mm,
                                                     residual_mm=best.residual_mm))
                             for d in warnings_out)
    return IKResult(best, warnings_out, len(attempts))


def _jumps(kin, previous, q, threshold):
    from .limits import check_jump
    return tuple(check_jump(kin, previous, q, threshold))


def _wrap_in_limits(value: float, lower: float, upper: float, *, prefer: float = 0.) -> float | None:
    """Choose value + 360*k inside [lower, upper] with best stop margin (closest to prefer)."""
    if not np.isfinite([value, prefer]).all() or not lower <= upper:
        return None
    # Test only extrema of the piecewise-linear score, even for multi-turn shafts.
    choices = set()
    for goal in (prefer, lower, upper, lower+60., upper-60., (lower+upper)/2.):
        if np.isfinite(goal):
            k = round((goal-value)/360.)
            choices.update((k-1, k, k+1))
    candidates = []
    for k in sorted(choices):
        v = value + 360. * k
        if lower <= v <= upper:
            margin = min(v - lower, upper - v)
            candidates.append((margin, -abs(v - prefer), v))
    if not candidates:
        return None
    # Prefer large margin when near stops, otherwise stay close to prefer.
    return max(candidates, key=lambda item: (min(item[0], 60.), item[1]))[2]


def wrist_flip_seed(kin: RobotKin, q_deg) -> tuple[float, ...] | None:
    """Spherical-wrist branch-flip partner seed (J4±180, -J5, J6±180) inside joint limits."""
    if kin.dof < 6 or any(j.kind == "prismatic" for j in kin.active[3:6]):
        return None
    q = joint_vector(kin, q_deg).copy()
    j4, j5, j6 = kin.active[3], kin.active[4], kin.active[5]
    mid4 = 0. if not np.isfinite(j4.lower) or not np.isfinite(j4.upper) else .5 * (j4.lower + j4.upper)
    new4 = _wrap_in_limits(float(q[3]) + 180., j4.lower, j4.upper, prefer=mid4)
    new5 = -float(q[4])
    if new4 is None or not (j5.lower <= new5 <= j5.upper):
        return None
    new6 = _wrap_in_limits(float(q[5]) + 180., j6.lower, j6.upper, prefer=float(q[5]))
    if new6 is None:
        return None
    q[3], q[4], q[5] = new4, new5, new6
    return tuple(q.tolist())


def wrist_branch_candidates(kin: RobotKin, target_flange_matrix, *, prev_q=None,
                            optimizer_budget=DEFAULT_BUDGET) -> list[IKSolution]:
    """Return up to two distinct wrist-branch IK solutions (primary + wrist-flipped partner)."""
    primary = solve_ik(kin, target_flange_matrix, prev_q=prev_q,
                       optimizer_budget=optimizer_budget).solution
    if primary is None:
        return []
    out = [primary]
    seed = wrist_flip_seed(kin, primary.q_deg)
    if seed is None:
        return out
    target = _matrix(target_flange_matrix)
    alt = _candidate(kin, target, seed, optimizer_budget)
    if not alt.converged:
        alt = _candidate(kin, target, seed, 2 * optimizer_budget)
    if alt.converged:
        # Unwrap J4/J6 away from stops when possible while keeping distinct wrist branch.
        q_alt = list(alt.q_deg)
        for idx in (3, 5):
            j = kin.active[idx]
            if j.kind != "prismatic" and np.isfinite(j.lower) and np.isfinite(j.upper):
                mid = .5 * (j.lower + j.upper)
                wrapped = _wrap_in_limits(q_alt[idx], j.lower, j.upper, prefer=mid)
                if wrapped is not None:
                    q_alt[idx] = wrapped
        alt = replace(alt, q_deg=tuple(q_alt))
        dq = np.abs(np.asarray(alt.q_deg) - np.asarray(primary.q_deg))
        if len(dq) >= 6 and (dq[3] > 60. or dq[4] > 10. or dq[5] > 60.):
            out.append(alt)
    return out


def ik_best(kin: RobotKin, target_flange_matrix, seeds_deg=None, *, prev_q=None,
            optimizer_budget=DEFAULT_BUDGET, jump_deg=30., penalty=.01, retry=True) -> IKSolution | None:
    return solve_ik(kin, target_flange_matrix, seeds_deg, prev_q=prev_q,
                    optimizer_budget=optimizer_budget, jump_deg=jump_deg, penalty=penalty,
                    retry=retry).solution
