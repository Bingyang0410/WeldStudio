"""Deterministic robot/positioner coordination interpolation.

This module only constructs audited samples.  It never turns a failed sample into
an exportable trajectory and contains no viewer or controller dependencies.
"""
from dataclasses import dataclass
from math import isfinite
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from weldstudio.core.models import WeldError


@dataclass(frozen=True)
class CoordinationSample:
    t_s: float
    tcp: object
    positioner_deg: float
    joints_deg: tuple | None
    diagnostics: tuple = ()
    status: str = "NOT_CHECKED"

    @property
    def tcp_matrix(self): return self.tcp
    @property
    def external_angle_deg(self): return self.positioner_deg
    @property
    def unsafe(self): return self.status != "CLEAR"


@dataclass(frozen=True)
class CoordinationPlan:
    samples: tuple[CoordinationSample, ...]
    unsafe: bool
    reason: str = ""
    checked_points: int = 0
    total_points: int = 0
    axis_id: str | None = None

    @property
    def status(self): return "NOT_CHECKED" if self.reason == "NOT_CHECKED" else "UNSAFE" if self.unsafe else "CLEAR"
    @property
    def positioner_joints(self): return tuple((s.positioner_deg,) for s in self.samples)


def _pose(value):
    a = np.asarray(value, dtype=float)
    if a.shape == (16,): a = a.reshape(4, 4)
    if a.shape != (4, 4) or not np.isfinite(a).all():
        raise WeldError("ERR_SYNC", "协调 TCP 位姿无效")
    return a


def _poses(segment):
    if isinstance(segment, dict):
        values = segment.get("poses") or segment.get("points") or ()
    else:
        values = getattr(segment, "poses", None) or getattr(segment, "points", None) or segment
    values = list(values or ())
    if len(values) < 2: raise WeldError("ERR_SYNC", "协调段至少需要两个 TCP 采样点")
    out = []
    for value in values:
        if hasattr(value, "xyz"):
            m = np.eye(4); m[:3, 3] = np.asarray(value.xyz, dtype=float)
            out.append(m)
        else:
            out.append(_pose(value))
    return out


def plan_coordination(weld_segment, positioner_axis, start, end, speed_ratio=1., *,
                      smooth="linear", speed_mm_s=10., transform=None, distances=None,
                      ik=None, collision_check=None, limit_check=None, singularity_check=None,
                      axis_id=None):
    """Interpolate in the moving part frame. A geometry preview is never clearance."""
    if smooth not in ("linear", "scurve") or not .1 <= speed_ratio <= 1 or not 0 < speed_mm_s < np.inf:
        raise WeldError("ERR_SYNC", "协调速率或插补模式无效")
    if isinstance(positioner_axis, dict):
        hard = positioner_axis["limit"]
        soft = positioner_axis.get("soft_limit") or hard
        lo, hi = max(hard[0], soft[0]), min(hard[1], soft[1])
        axis_id = axis_id or positioner_axis.get("id")
    else:
        lo, hi = positioner_axis.operating_limit
    if not lo <= start <= hi or not lo <= end <= hi:
        raise WeldError("ERR_SYNC", "协调角度超出行程")
    poses = _poses(weld_segment)
    if distances is None:
        distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff([p[:3, 3] for p in poses], axis=0), axis=1))]
    total = distances[-1]
    if not isfinite(total) or total <= 0 or np.any(np.diff(distances) < 0):
        raise WeldError("ERR_SYNC", "焊缝弧长无效")
    def world(d, pose):
        u = d/total
        z = u*u*(3-2*u) if smooth == "scurve" else u
        angle = end if u == 1 else start+(end-start)*z
        return angle, pose if transform is None else transform(angle) @ pose

    def split(d0, a, d1, b, depth=0):
        angle0, first = world(d0, a)
        angle, last = world(d1, b)
        if abs(angle-angle0) <= 1 and np.linalg.norm(last[:3, 3]-first[:3, 3]) <= 1.98 and d1-d0 <= 2:
            yield d1, angle, last
            return
        if depth >= 18:
            raise WeldError("ERR_SYNC", "无法满足联动采样上限")
        mid = np.eye(4)
        mid[:3, 3] = (a[:3, 3]+b[:3, 3])*.5
        mid[:3, :3] = Slerp([0, 1], Rotation.from_matrix([a[:3, :3], b[:3, :3]]))(.5).as_matrix()
        d = (d0+d1)*.5
        yield from split(d0, a, d, mid, depth+1)
        yield from split(d, mid, d1, b, depth+1)

    rows = [(0., *world(0., poses[0]))]
    for i in range(1, len(poses)):
        rows.extend(split(distances[i-1], poses[i-1], distances[i], poses[i]))
    samples = []
    complete = all(callable(c) for c in (ik, limit_check, singularity_check, collision_check))
    for d, angle, tcp in rows:
        result = ik(tcp, angle) if ik else None
        q = getattr(getattr(result, "solution", result), "q_deg", result)
        errors = list(getattr(result, "diagnostics", ()))
        if ik and (q is None or hasattr(q, "solution") or np.ndim(q) != 1
                   or not len(q) or not np.isfinite(q).all()):
            errors.append("PE_IK_NO_CONVERGE")
            q = None
        for check, code in ((limit_check, "PE_JOINT_LIMIT"), (singularity_check, "PE_SINGULARITY"),
                            (collision_check, "PE_COLLISION")):
            if check and (q is not None or not ik):
                value = check(q, angle, tcp) if check is collision_check else check(q, angle)
                if isinstance(value, (tuple, list)):
                    errors.extend(value)
                elif not isinstance(value, (bool, np.bool_)) or not value:
                    errors.append(code)
        status = "UNSAFE" if errors else "CLEAR" if complete else "NOT_CHECKED"
        samples.append(CoordinationSample(d/(speed_mm_s*speed_ratio), tcp, angle,
                                          None if q is None else tuple(q), tuple(errors), status))
    bad = next((s for s in samples if s.diagnostics), None)
    return CoordinationPlan(tuple(samples), bool(bad or not complete),
                            str(bad.diagnostics[0]) if bad else "" if complete else "NOT_CHECKED",
                            len(rows) if complete else 0, len(rows), axis_id)


def bind_motion(project, weld, axis_id, start_deg, end_deg, smooth="linear", speed_ratio=1.):
    """Build and validate the entire candidate before updating a program."""
    from copy import deepcopy
    from weldstudio.core.project_io import validate_project
    from .program import cell_mounts, make_program, process_for
    if len(project.robots) != 1 or not .1 <= speed_ratio <= 1:
        raise WeldError("ERR_SYNC", "需要单臂工作站，速度系数应在 0.1–1.0 内")
    table = next((p for p in project.positioners if p.id == axis_id), None)
    if not table or (not table.carries_robot and cell_mounts(project).get(weld.part_id) != axis_id):
        raise WeldError("ERR_SYNC", "焊缝工件未装夹到指定外轴")
    candidate = deepcopy(project)
    if not candidate.programs:
        candidate.programs.append(make_program(project, project.robots[0], project.welds))
    process = process_for(project, weld)
    segments = [s for s in candidate.programs[0].segments if s.phase == "weld" and s.weld_id == weld.id]
    if not segments:
        raise WeldError("ERR_SYNC", "当前程序未包含该焊缝")
    angles = np.linspace(start_deg, end_deg, len(segments)+1).tolist()
    for i, seg in enumerate(segments):
        spec = process.passes[seg.pass_index] if seg.pass_index is not None else None
        seg.speed_mm_s = (spec and spec.speed_mm_s or process.speed_mm_s)*speed_ratio
        seg.positioner_motion = dict(axis_id=axis_id, start_deg=angles[i], end_deg=angles[i+1], smooth=smooth)
    validate_project(candidate)
    project.programs = candidate.programs
