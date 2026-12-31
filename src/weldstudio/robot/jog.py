"""Pure virtual teach-pendant jogging helpers.

The module performs no I/O and imports neither Qt nor a viewer.  Safety checks are
reported as structured diagnostics so the UI can decide how to render them.
"""
from dataclasses import dataclass
from math import isfinite
import numpy as np
from scipy.spatial.transform import Rotation

from weldstudio.core.models import WeldError
from .limits import check_limits, check_singularity, manipulability_ratio


@dataclass(frozen=True)
class JogResult:
    value: object
    ok: bool = True
    diagnostics: tuple = ()
    clamped: bool = False

    @property
    def joints(self): return self.value
    @property
    def pose(self): return self.value
    def __iter__(self):
        return iter(self.value)
    def __len__(self):
        try: return len(self.value)
        except TypeError: return 0
    def __getitem__(self, item): return self.value[item]


def _limits_for(limits, index):
    if isinstance(limits, dict):
        keys = list(limits)
        raw = limits[keys[index]] if index < len(keys) else None
    else:
        raw = limits[index] if index < len(limits) else None
    if raw is None:
        raise WeldError("ERR_PENDANT", f"缺少第 {index+1} 轴限位")
    if hasattr(raw, "operating_limit"):
        raw = raw.operating_limit
    elif hasattr(raw, "soft_limit"):
        raw = raw.soft_limit or raw.limit
    if len(raw) != 2 or any(np.isnan(float(v)) for v in raw) or float(raw[0]) > float(raw[1]):
        raise WeldError("ERR_PENDANT", "关节限位无效")
    return float(raw[0]), float(raw[1])


def joint_jog(joints, axis, delta, limits):
    """Apply one joint increment, clamping only to the effective soft limit.

    ``axis`` is zero-based, or a key in a mapping. Out-of-range attempts return
    the clamped preview (never applied by the pendant) with an ERR_PENDANT diagnostic and ``ok=False``.
    """
    q = np.array(joints, dtype=float, copy=True)
    if q.ndim != 1 or not np.isfinite(q).all():
        raise WeldError("ERR_PENDANT", "关节向量无效")
    if isinstance(axis, (tuple, list)):
        if not isinstance(delta, (tuple, list)) or len(axis) != len(delta) or not axis:
            raise WeldError("ERR_PENDANT", "多轴点动数量不匹配")
        diagnostics = []
        current = tuple(q)
        for index, change in zip(axis, delta):
            move = joint_jog(current, index, change, limits)
            current = move.joints
            diagnostics.extend(move.diagnostics)
        return JogResult(current, not diagnostics, tuple(diagnostics), bool(diagnostics))
    if isinstance(axis, str) and isinstance(limits, dict):
        try: i = list(limits).index(axis)
        except ValueError: raise WeldError("ERR_PENDANT", f"未知关节 {axis}") from None
    else:
        if type(axis) is not int: raise WeldError("ERR_PENDANT", "axis 必须是整数")
        i = axis
    if not 0 <= i < len(q) or not isinstance(delta, (int, float)) or not isfinite(float(delta)):
        raise WeldError("ERR_PENDANT", "点动轴或增量无效")
    lo, hi = _limits_for(limits, i)
    target = float(q[i]) + float(delta)
    if target < lo or target > hi:
        q[i] = np.clip(target, lo, hi)
        return JogResult(tuple(map(float, q)), False,
                         ({"code": "ERR_PENDANT", "reason": "超出有效软限位", "axis": i,
                           "requested": target, "limit": (lo, hi)},), True)
    q[i] = target
    return JogResult(tuple(map(float, q)), True, (), False)


def _matrix(pose):
    arr = np.asarray(pose, dtype=float)
    if arr.shape == (16,): arr = arr.reshape(4, 4)
    if arr.shape != (4, 4) or not np.isfinite(arr).all():
        raise WeldError("ERR_PENDANT", "TCP 位姿无效")
    return arr


def cartesian_jog(pose, frame, delta_xyz=(0., 0., 0.), delta_rpy=(0., 0., 0.), fk=None, ik=None, **checks):
    """Compute one bounded Cartesian increment and run the supplied IK callback.

    ``fk`` and ``ik`` are deliberately callbacks, keeping this module usable with
    any existing robot model.  A failed callback is returned as a red diagnostic.
    """
    if frame == "base" and "base" not in checks:
        raise WeldError("ERR_PENDANT", "基座坐标点动须提供基座变换")
    if frame not in ("world", "base", "tool"):
        raise WeldError("ERR_PENDANT", "坐标系必须为 world、base 或 tool")
    xyz = np.asarray(delta_xyz, dtype=float); rpy = np.asarray(delta_rpy, dtype=float)
    if xyz.shape != (3,) or rpy.shape != (3,) or not np.isfinite(xyz).all() or not np.isfinite(rpy).all():
        raise WeldError("ERR_PENDANT", "笛卡尔增量无效")
    if np.linalg.norm(xyz) > 20 or np.linalg.norm(rpy) > 5:
        return JogResult(_matrix(pose), False, ({"code": "ERR_PENDANT", "reason": "单次笛卡尔点动超过 20 mm / 5°"},), False)
    target = _matrix(pose).copy()
    if frame == "tool":
        target[:3, 3] += target[:3, :3] @ xyz
        target[:3, :3] = target[:3, :3] @ Rotation.from_euler("xyz", rpy, degrees=True).as_matrix()
    else:
        basis = _matrix(checks["base"])[:3, :3] if frame == "base" else np.eye(3)
        target[:3, 3] += basis @ xyz
        rot = Rotation.from_euler("xyz", rpy, degrees=True).as_matrix()
        target[:3, :3] = basis @ rot @ basis.T @ target[:3, :3]
    if ik is None:
        # A pose preview alone is never a checked jog.
        return JogResult(tuple(map(tuple, target.tolist())), False,
                         (dict(code="ERR_PENDANT", reason="仅计算目标位姿，尚未执行 IK"),))
    try:
        candidate = ik(target)
    except Exception as exc:  # callback diagnostics must not crash the pendant
        return JogResult(_matrix(pose), False, ({"code": "ERR_PENDANT", "reason": f"IK 失败，{exc}"},), False)
    q = getattr(candidate, "q_deg", None)
    if q is None: q = getattr(getattr(candidate, "solution", None), "q_deg", None)
    if q is None and isinstance(candidate, (tuple, list, np.ndarray)): q = candidate
    if q is None:
        return JogResult(_matrix(pose), False, ({"code": "ERR_PENDANT", "reason": "IK 未返回关节解"},), False)
    diagnostics = []
    if fk and not np.allclose(fk(q), target, atol=1e-3, rtol=0):
        diagnostics.append(dict(code="ERR_PENDANT", reason="FK 与目标不符"))
    limit_check = checks.get("limit_check")
    if limit_check is not None:
        diagnostics.extend(limit_check(q) or ())
    singularity_check = checks.get("singularity_check")
    if singularity_check is not None:
        diagnostics.extend(singularity_check(q) or ())
    collision_check = checks.get("collision_check")
    if collision_check is not None and not collision_check(q, target):
        diagnostics.append({"code": "PE_COLLISION", "reason": "点动位姿碰撞"})
    if diagnostics:
        return JogResult(_matrix(pose), False, tuple(diagnostics), False)
    return JogResult(tuple(map(tuple, target.tolist())), True, (), False)


def singularity_index(joints, kin):
    """Return the same dimensionless manipulability ratio used by safety checks."""
    try:
        return float(manipulability_ratio(kin, joints))
    except (ValueError, TypeError, np.linalg.LinAlgError):
        return 0.0


def limit_margin(joints, limits):
    q = np.array(joints, dtype=float, copy=True)
    values = []
    for i, value in enumerate(q):
        lo, hi = _limits_for(limits, i)
        span = hi-lo
        if not np.isfinite(span):
            values.append(1.0)
        elif span <= 0:
            values.append(0.0)
        else:
            values.append(max(0., min((float(value)-lo)/span, (hi-float(value))/span)))
    return tuple(values)




def jog_checked(project, kin, start, axes, limits, *, goal=None, frame="world", xyz=(0.,)*3, rpy=(0.,)*3):
    """Check the complete interpolated path, including the current pose."""
    from weldstudio.collision.scene import StaticScene, Station, scan_stations
    from weldstudio.trajectory.program import cell_mounts
    from .kinematics import solve_ik, world_tcp
    from .limits import check_jump
    if len(project.robots) != 1:
        raise WeldError("ERR_PENDANT", "点动仅支持单臂工作站")
    scene = StaticScene(project, project.robots[0], kin, mounts=cell_mounts(project))
    base = scene.base_at(axes)
    def fk(q):
        return world_tcp(kin, q, base, scene.flange_tcp)
    if goal is None:
        solutions = []
        def ik(target):
            result = solve_ik(kin, np.linalg.inv(base) @ target @ np.linalg.inv(scene.flange_tcp), prev_q=start)
            if result.solution:
                solutions.append(result.solution.q_deg)
            return result
        move = cartesian_jog(fk(start), frame, xyz, rpy, fk, ik, base=base)
        if not move.ok:
            return JogResult(tuple(start), False, move.diagnostics)
        goal = solutions[0]
    errors = check_limits(kin, goal)+check_singularity(kin, goal)+check_jump(kin, start, goal)
    if errors:
        return JogResult(tuple(start), False, (dict(code="ERR_PENDANT", reason=errors[0].code),))
    count = max(1, int(np.ceil(np.max(np.abs(np.asarray(goal)-start)))))
    requests = [Station(fk(q), joints_deg=tuple(q), positioner_joints=axes)
                for q in np.linspace(start, goal, count+1)]
    report = scan_stations(project, project.robots[0], kin, requests, static_scene=scene,
                           initial_q=start, joint_limits=limits)
    if report.status != "CLEAR":
        return JogResult(tuple(start), False, (dict(code="ERR_PENDANT", reason=str(report.code_counts)),))
    return JogResult(tuple(map(float, goal)))


def record_pose(project, robot_id, joints, kind):
    """Validate an isolated candidate before installing any explicit segment."""
    from copy import deepcopy
    from weldstudio.core.models import ProgramSegment
    from weldstudio.core.project_io import validate_project
    from weldstudio.trajectory.program import make_program
    candidate = deepcopy(project)
    robot = next(r for r in candidate.robots if r.id == robot_id)
    program = next((p for p in candidate.programs if p.robot_id == robot_id), None)
    if not program:
        program = make_program(candidate, robot, candidate.welds)
        candidate.programs.append(program)
    if kind == "home":
        program.home_joints = tuple(joints)
        if program.segments[0].phase != "home":
            raise WeldError("ERR_PENDANT", "程序缺少 Home 段")
        program.segments[0].joints = tuple(joints)
        if program.segments[-1].phase == "park":
            program.segments[-1].joints = tuple(joints)
    elif kind == "point":
        index = 1
        while index < len(program.segments) and program.segments[index].joint_mode == "explicit":
            index += 1
        program.segments.insert(index, ProgramSegment("transition", joint_mode="explicit", joints=tuple(joints)))
    else:
        raise WeldError("ERR_PENDANT", "未知示教记录类型")
    validate_project(candidate)
    return candidate
