"""Controller-neutral sampled trajectory. Points are one-based; segment indices are zero-based.

Matrices map child to parent with column vectors. T_world_user specifies the
user frame in world coordinates. Exported TCP coordinates are T_user_tcp.
W, P, R are extrinsic X, Y, Z rotations in degrees (Rz(R) Ry(P) Rx(W)).
"""
from dataclasses import dataclass, field, replace
from math import atan2, degrees, hypot, isfinite
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

from weldstudio.core.models import DUAL_PHASES, IDENTITY, PHASES, SYNC_WAIT_PHASE, WeldError
from weldstudio.core.schema import check_matrix
from weldstudio.robot.kinematics import world_tcp
from weldstudio.trajectory.program import pass_weld
from weldstudio.welds.setups import require_setup_scope


@dataclass(frozen=True)
class IRProcess:
    name: str
    voltage_v: float
    current_a: float
    speed_mm_s: float
    arc_start_s: float
    arc_end_s: float
    weave: bool
    weave_width_mm: float = 0.
    pass_name: str | None = None
    weave_pattern: str = "zigzag"
    weave_frequency_hz: float = 1.5
    weave_dwell_s: float = 0.2
    weave_shape_mm: float = 0.


@dataclass(frozen=True)
class IRFrameRef:
    uframe_num: int = 1
    utool_num: int = 1
    base_matrix: tuple = IDENTITY
    flange_tcp: tuple = IDENTITY
    user_frame_matrix: tuple = IDENTITY


@dataclass(frozen=True)
class IRPoint:
    index: int
    segment_index: int
    phase: str
    weld_id: str | None
    weld_name: str | None
    motion_type: Literal["joint", "linear"]
    joints_deg: tuple[float, ...]
    positioner_joints: dict[str, tuple[float, ...]]
    tcp_xyz_mm: tuple[float, ...]
    tcp_wpr_deg: tuple[float, ...]
    tcp_matrix: tuple[tuple[float, ...], ...]
    speed_mm_s: float
    speed_pct: int
    process: IRProcess | None
    arc_event: Literal["none", "start", "end", "start_end"]
    status: str
    t_s: float
    pass_index: int | None = None
    dwell_s: float = 0.
    sense_index: int | None = None
    coordination: dict | None = None


@dataclass(frozen=True)
class IRWeldSummary:
    weld_id: str
    name: str
    group: str
    length_mm: float
    work_angle_deg: float
    travel_angle_deg: float
    process: IRProcess
    segment_index: int
    first_point: int
    last_point: int
    pass_index: int | None = None
    lateral_offset_mm: float = 0.
    height_offset_mm: float = 0.


@dataclass(frozen=True)
class TrajectoryIR:
    program_name: str
    program_id: str
    robot_name: str
    dof: int
    frame_ref: IRFrameRef
    points: tuple[IRPoint, ...]
    weld_summaries: tuple[IRWeldSummary, ...]
    source_status: str
    code_counts: dict[str, int]
    duration_s: float
    unsafe: bool
    warnings: tuple[str, ...]
    external_units: dict[str, tuple[str, ...]]
    joint_units: tuple[str, ...]
    setup_info: dict[str, str] = field(default_factory=dict, kw_only=True)
    weave_strategy: str = field(default="native", kw_only=True)
    sense_instructions: tuple = field(default=(), kw_only=True)
    coordination: bool = field(default=False, kw_only=True)


def _matrix(value):
    m = np.asarray(value, dtype=float)
    if m.shape not in ((16,), (4, 4)):
        raise WeldError("ERR_INVALID_MATRIX", "需要 4×4 刚体变换")
    check_matrix(tuple(m.flat))
    return m.reshape(4, 4)


def xyz_wpr_to_matrix(xyz_mm, wpr_deg):
    xyz, wpr = np.asarray(xyz_mm, float), np.asarray(wpr_deg, float)
    if xyz.shape != (3,) or wpr.shape != (3,) or not np.isfinite([xyz, wpr]).all():
        raise WeldError("ERR_INVALID_MATRIX", "XYZ 与 WPR 必须各含三个有限数值")
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("xyz", wpr, degrees=True).as_matrix()
    m[:3, 3] = xyz
    return m


def matrix_to_xyz_wpr(matrix):
    m = _matrix(matrix)
    cp = hypot(m[0, 0], m[1, 0])
    p = atan2(-m[2, 0], cp)
    if cp <= 1e-10:
        # At either pole only the combined rotation is observable. Choose R=0.
        w, r = atan2(-m[1, 2], m[1, 1]), 0.
    else:
        w, r = atan2(m[2, 1], m[2, 2]), atan2(m[1, 0], m[0, 0])
    return tuple(m[:3, 3].tolist()), tuple(map(degrees, (w, p, r)))


def _unsafe(reason):
    raise WeldError("ERR_EXPORT_UNSAFE", reason)


def require_exportable(solved, *, allow_unsafe=False):
    """Never fabricate commanded joints. Drafts may contain solved collisions/warnings only."""
    if type(allow_unsafe) is not bool:
        raise WeldError("ERR_EXPORT_OPTION", "allow_unsafe 必须为布尔值")
    if solved is None or not getattr(solved, "frames", None):
        _unsafe("请先完成整机规划与扫描")
    report = solved.report
    counts = ", ".join(f"{k}={n}" for k, n in sorted(report.code_counts.items()))
    if solved.cancelled:
        _unsafe(f"规划已取消，禁止导出。{counts}")
    if len(report.samples) != len(solved.frames):
        _unsafe("检测记录与轨迹点数量不一致")
    if any(f.joints_deg is None for f in solved.frames):
        _unsafe(f"存在无关节解站位。{counts}")
    if not allow_unsafe and (report.status != "CLEAR" or
                             any(f.status != "CLEAR" or f.diagnostics for f in solved.frames)):
        _unsafe(f"轨迹未通过整机扫描。{report.status} {counts}")
    if allow_unsafe:
        return (f"!!! UNSAFE DRAFT !!! Simulation only. {report.status} {counts}".strip(),)
    return ()


def _summary(settings, weld, segment, index, first, last):
    name = segment.process or weld.settings["weld_process"]
    process = settings.get(name)
    if not process:
        raise WeldError("ERR_REFERENCE", f"工艺不存在 {name}")
    spec = None
    if segment.pass_index is not None:
        if not 0 <= segment.pass_index < len(process.passes):
            _unsafe("焊接道次已失效")
        spec = process.passes[segment.pass_index]
    weld = pass_weld(weld, spec)

    def effective(field):
        override = getattr(spec, field, None)
        return getattr(process, field) if override is None else override

    if not all(isfinite(v) and v >= 0 for v in (effective("voltage_v"), effective("current_a"),
                                                process.arc_start_s, process.arc_end_s)):
        _unsafe(f"无效工艺参数 {name}")
    # The solved segment's speed wins over a library default.
    parameters = IRProcess(name, effective("voltage_v"), effective("current_a"), segment.speed_mm_s,
                           process.arc_start_s, process.arc_end_s, effective("weave"),
                           spec.weave_width_mm if spec else 0., spec.name if spec else None,
                           getattr(spec, "weave_pattern", "zigzag") if spec else "zigzag",
                           getattr(spec, "weave_frequency_hz", 1.5) if spec else 1.5,
                           getattr(spec, "weave_dwell_s", 0.2) if spec else 0.2,
                           getattr(spec, "weave_shape_mm", 0.) if spec else 0.)
    return IRWeldSummary(weld.id, weld.name, weld.group, weld.length, weld.work_angle_deg,
                         weld.travel_angle_deg, parameters, index, first, last, segment.pass_index,
                         spec.lateral_offset_mm if spec else 0., spec.height_offset_mm if spec else 0.)


def _arc_event(i, first, last):
    if first == last:
        return "start_end"
    if i == first:
        return "start"
    return "end" if i == last else "none"


def require_current_source(project, solved):
    if len(project.robots) > 1:
        _unsafe("多臂工作站需联合复验，请使用双臂成对导出")
    robot = next((r for r in project.robots if r.id == solved.program.robot_id), None)
    if robot is None or robot.id != solved.kin.model.id:
        _unsafe("机器人与求解结果不匹配")
    if not solved.matches_source(project, robot):
        _unsafe("工作站、焊缝几何或程序已修改，请重新规划")
    return robot


def build_ir(project, solved, *, program_name=None, uframe_num=1, utool_num=1,
             allow_unsafe=False, user_frame_matrix=IDENTITY, joint_speed_pct=20,
             weave_strategy=None, sense_instructions=(), coordination=False,
             _strict_fk=False) -> TrajectoryIR:
    if weave_strategy is None:
        weave_strategy = getattr(solved, "weave_strategy", "native")
    if weave_strategy not in ("native", "sampled"):
        raise WeldError("ERR_EXPORT_OPTION", "weave_strategy 必须为 native 或 sampled")
    warnings = require_exportable(solved, allow_unsafe=allow_unsafe)
    if sense_instructions or coordination:
        raise WeldError("ERR_EXPORT_OPTION", "寻位和联动必须来自已全检的程序，禁止从导出参数注入")
    coordination = any(s.positioner_motion for s in solved.program.segments)
    robot = require_current_source(project, solved)
    if (weave_strategy == "sampled" or coordination or solved.verified_motion) and any(
            p.id == solved.program.id and p != solved.program for p in project.programs):
        _unsafe("工艺或程序已变化，请重新规划")
    if solved.weave_strategy != weave_strategy:
        from weldstudio.trajectory.plan import plan_program
        options = dict(solved.planning_options)
        if not options:
            _unsafe("缺少完整的摆动复验条件")
        by_id = {w.id: w for w in project.welds}
        welds = [by_id[k] for k in options.pop("selected_ids")]
        solved = plan_program(project, robot, solved.kin, welds, program=solved.program,
                              weave_strategy=weave_strategy, **options)
        warnings = require_exportable(solved, allow_unsafe=allow_unsafe)
        require_current_source(project, solved)
    from weldstudio.sensing.probe_plan import bound_plan
    instructions = []
    for weld in project.welds:
        if not any(seg.phase == "weld" and seg.weld_id == weld.id for seg in solved.program.segments):
            continue
        probe = bound_plan(weld)
        if probe:
            indices = [(i, f.sense_index) for i, f in enumerate(solved.frames, 1)
                       if f.weld_id == weld.id and f.phase == "retract" and f.sense_index is not None]
            if [j for _, j in indices] != list(range(len(probe.contact_points))):
                _unsafe("寻位触测点未完整复验")
            instructions.append(dict(weld_id=weld.id, points=[i for i, _ in indices],
                                     mode=probe.mode, backoff_mm=probe.backoff_mm))
    sense_instructions = tuple(instructions)
    if solved.verified_motion and not allow_unsafe:
        from weldstudio.trajectory.diagnostics import fully_clear
        if not fully_clear(solved):
            _unsafe("高阶轨迹未通过完整复验")
    if _strict_fk and any(p.id == solved.program.id and p != solved.program for p in project.programs):
        _unsafe("程序已修改，请重新规划")
    return _build_ir(project, solved, robot, program_name=program_name, uframe_num=uframe_num,
                     utool_num=utool_num, user_frame_matrix=user_frame_matrix, joint_speed_pct=joint_speed_pct,
                     allow_unsafe=allow_unsafe, warnings=warnings, strict_fk=_strict_fk,
                     weave_strategy=weave_strategy, sense_instructions=sense_instructions,
                     coordination=coordination)


def _build_ir(project, solved, robot, *, program_name=None, uframe_num=1, utool_num=1,
              user_frame_matrix=IDENTITY, joint_speed_pct=20, allow_unsafe=False, warnings=(), dual=False,
              strict_fk=False, weave_strategy="native", sense_instructions=(), coordination=False):
    """Shared point conversion after the appropriate single or joint source check."""
    if dual and any(w.sensing and w.sensing.get("enabled", True) for w in project.welds):
        _unsafe("寻位程序须在单臂工作站完成逐点全检")
    phases = DUAL_PHASES if dual else PHASES
    for key, n, lo, hi in (("UFRAME", uframe_num, 0, 99), ("UTOOL", utool_num, 0, 99),
                           ("joint_speed_pct", joint_speed_pct, 1, 100)):
        if type(n) is not int or not lo <= n <= hi:
            raise WeldError("ERR_EXPORT_OPTION", f"{key} 应为 {lo}–{hi} 的整数")
    program = solved.program
    base, tcp, user = map(_matrix, (solved.base, solved.flange_tcp, user_frame_matrix))
    if not (np.allclose(base, _matrix(robot.base_matrix), atol=1e-8, rtol=0)
            and np.allclose(tcp, _matrix(project.cell.tcp_matrix), atol=1e-8, rtol=0)):
        _unsafe("基座或 TCP 标定已修改，请重算")
    ref = IRFrameRef(uframe_num, utool_num, *(tuple(m.ravel().tolist()) for m in (base, tcp, user)))
    user_world = np.linalg.inv(user)
    welds = {w.id: w for w in project.welds}
    settings = {s.name: s for s in project.settings if s.kind == "weld_process"}
    external_units = {p.id: tuple("deg" if a.kind == "revolute" else "mm" for a in p.axes)
                      for p in project.positioners}
    units = tuple("mm" if j.kind == "prismatic" else "deg" for j in solved.kin.active)
    ranges = {}
    previous, time = -1, -1.
    for i, f in enumerate(solved.frames, 1):
        idx = f.segment_index
        if (idx < 0 or idx >= len(program.segments) or idx not in (previous, previous+1)
                or not isfinite(f.t_s) or f.t_s < 0 or f.t_s <= time):
            _unsafe(f"轨迹段序或时间戳无效 P[{i}]")
        ranges[idx] = (ranges.get(idx, (i, i))[0], i)
        previous, time = idx, f.t_s
    if len(ranges) != len(program.segments):
        _unsafe("存在未求解程序段")

    points, summaries = [], []
    for i, (f, sample) in enumerate(zip(solved.frames, solved.report.samples), 1):
        segment = program.segments[f.segment_index]
        if (f.phase not in phases or (segment.phase, segment.weld_id) != (f.phase, f.weld_id)
                or not isfinite(segment.speed_mm_s) or segment.speed_mm_s <= 0):
            _unsafe(f"程序段与点位不一致 P[{i}]")
        q = tuple(f.joints_deg)
        if (len(q) != solved.kin.dof or not all(map(isfinite, q)) or sample.index != i-1
                or sample.joints != q or sample.diagnostics != f.diagnostics):
            _unsafe(f"关节向量或诊断记录不一致 P[{i}]")
        if (f.positioner_joints.keys() != external_units.keys() or
                any(len(f.positioner_joints[k]) != len(v) or not all(map(isfinite, f.positioner_joints[k]))
                    for k, v in external_units.items())):
            _unsafe(f"外轴向量不完整 P[{i}]")
        axes = {k: tuple(map(float, f.positioner_joints[k])) for k in external_units}
        for key, target in segment.positioner_targets.items():
            if axes.get(key) != tuple(target):
                _unsafe("变位机实测角度与焊接段目标不一致")
        world = _matrix(f.tcp_matrix)
        recorded = _matrix(sample.matrix)
        actual = world_tcp(solved.kin, q, solved.base_at(axes), tcp)
        if (not np.allclose(world, recorded, atol=1e-6, rtol=0)
                or not np.allclose(world, actual, atol=1e-6, rtol=0)
                or (dual or strict_fk) and (
                    not np.allclose(actual, recorded, atol=1e-6, rtol=0)
                    or any(np.linalg.norm(actual[:3, 3]-m[:3, 3]) > 1e-6 for m in (world, recorded)))):
            _unsafe(f"TCP 与检测记录或 FK 不一致 P[{i}]")
        local = user_world @ world
        xyz, wpr = matrix_to_xyz_wpr(local)
        if not np.allclose(local, xyz_wpr_to_matrix(xyz, wpr), atol=1e-6, rtol=0):
            _unsafe(f"坐标变换往返误差超限 P[{i}]")
        weld = welds.get(f.weld_id)
        if (f.weld_id or f.phase == "weld") and not weld:
            raise WeldError("ERR_REFERENCE", f"焊缝不存在 {f.weld_id}")
        event, process = "none", None
        if f.phase == "weld":
            first, last = ranges[f.segment_index]
            event = _arc_event(i, first, last)
            if i == first:
                summaries.append(_summary(settings, weld, segment, f.segment_index, first, last))
                params = summaries[-1].process
                if params.weave:
                    if weave_strategy == "sampled" or params.weave_pattern == "straight":
                        params = replace(params, weave=False)
                    elif params.weave_pattern == "sinusoid":
                        params = replace(params, weave_dwell_s=0.)
                    if params.weave_pattern != "circular":
                        params = replace(params, weave_shape_mm=0.)
                    summaries[-1] = replace(summaries[-1], process=params)
            process = summaries[-1].process
        motion = "joint" if f.phase in ("home", "transition", "park", SYNC_WAIT_PHASE) else "linear"
        coord = None
        if segment.positioner_motion:
            saved = segment.positioner_motion
            key = saved["axis_id"]
            first, last = ranges[f.segment_index]
            setting = settings[segment.process or weld.settings["weld_process"]]
            spec = setting.passes[segment.pass_index] if segment.pass_index is not None else None
            ratio = segment.speed_mm_s/(spec and spec.speed_mm_s or setting.speed_mm_s)
            coord = dict(saved, ratio=ratio)
            if (key not in axes or not .1 <= ratio <= 1 or
                    i == first and abs(axes[key][0]-saved["start_deg"]) > 1e-8 or
                    i == last and abs(axes[key][0]-saved["end_deg"]) > 1e-8):
                _unsafe("联动边界或速度系数错误")
            if i > first and (abs(axes[key][0]-points[-1].positioner_joints[key][0]) > 1+1e-9 or
                              np.linalg.norm(local[:3, 3]-points[-1].tcp_xyz_mm) > 2+1e-9):
                _unsafe("联动步长超限，请重新规划")
        points.append(IRPoint(i, f.segment_index, f.phase, f.weld_id, weld.name if weld else None,
                              motion, q, axes, xyz, wpr, tuple(map(tuple, local.tolist())),
                              segment.speed_mm_s, max(1, int(joint_speed_pct*ratio)) if coord else joint_speed_pct,
                              process, event, f.status, f.t_s,
                              segment.pass_index, getattr(f, "dwell_s", 0.), getattr(f, "sense_index", None), coord))
    setup_info = {}
    name = program_name or project.name
    if project.active_setup_id:
        try:
            setup = require_setup_scope(project)
        except WeldError as exc:
            _unsafe(str(exc))
        setup_info = dict(setup_id=setup.id, setup_name=setup.name, flip_note=setup.flip_note)
        if not isinstance(name, str):
            raise WeldError("ERR_EXPORT_OPTION", "名称必须为字符串")
        if not name.casefold().endswith("_"+setup.id.casefold()):
            name += "_"+setup.id
    return TrajectoryIR(name, program.id, robot.name, len(units), ref,
                        tuple(points), tuple(summaries), solved.report.status, solved.report.code_counts,
                        solved.duration_s, allow_unsafe, warnings, external_units, units, setup_info=setup_info,
                        weave_strategy=weave_strategy, sense_instructions=tuple(sense_instructions),
                        coordination=bool(coordination))
