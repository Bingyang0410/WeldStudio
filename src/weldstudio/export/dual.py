"""Paired offline programs. No controller connection or single-arm draft override."""
from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Literal

import numpy as np

from weldstudio.collision.scene import carrier_motion
from weldstudio.core.models import IDENTITY, SYNC_WAIT_PHASE, WeldError
from weldstudio.trajectory.diagnostics import fully_clear
from weldstudio.trajectory.dual_plan import DualSolvedTrajectory, SyncBarrier
from weldstudio.trajectory.program import weld_runs
from .base import ExportResult, _render, get_plugin
from .ir import TrajectoryIR, _build_ir, _unsafe
from .plugins.common import identifier, setup_stem

DUAL_WARNING = ("双机离线仿真审查专用，未经实体双机控制器验证，严禁直接上机。"
                "请核验双机急停联锁、导轨硬限位、光幕、I/O 映射及送丝机和管线包干涉。")
TIMING_WARNING = ("净距为采样时刻包围盒分离下界，未验证连续扫掠。节拍含规划等待，"
                  "未计实体加减速、起收弧和信号延迟，须复核控制器时序与信号复位。")
SUFFIXES = {"fanuc_ls": "_ARM", "abb_rapid": "_ROB", "yaskawa_inform": "_R", "kuka_krl": "_R"}


@dataclass(frozen=True)
class IRSyncEvent:
    sync_id: int
    role: Literal["wait", "signal", "rendezvous"]
    signal_num: int
    partner_slot: int
    point_index: int
    wait_s: float
    reason_zh: str


@dataclass(frozen=True)
class DualTrajectoryIR:
    arm_irs: dict[str, TrajectoryIR]
    robot_ids: tuple[str, str]
    sync_barriers: tuple[SyncBarrier, ...]
    arm_sync_events: dict[str, tuple[IRSyncEvent, ...]]
    duration_s: float
    single_arm_reference_s: float
    speedup_ratio: float
    balance_ratio: float
    min_clearance_mm: float | None
    min_saddle_gap_mm: float | None
    observed_min_saddle_gap_mm: float | None
    source_status: str
    code_counts: dict[str, int]
    warnings: tuple[str, ...]
    _options: dict = field(default_factory=dict, repr=False, compare=False)


@dataclass(frozen=True)
class DualExportResult:
    plugin_id: str
    display_name: str
    files: tuple[ExportResult, ...]
    arm_results: dict[str, ExportResult]
    sync_barriers: tuple[SyncBarrier, ...]
    warnings: tuple[str, ...]
    metadata: dict


@dataclass(frozen=True)
class _PairedArmIR(TrajectoryIR):
    """Only paired rendering supplies this point map. User options never inject instructions."""
    arm_slot: int
    sync_by_point: dict[int, IRSyncEvent]


def _check_scan(project, s):
    if not isinstance(s, DualSolvedTrajectory) or s.cancelled:
        _unsafe("请先完成双臂联合规划，取消的扫描不能导出")
    if s.status != "CLEAR" or s.conflicts != () or s.code_counts:
        _unsafe(f"双臂联合检查未通过，禁止导出。{s.status} {s.code_counts}")
    if not s.matches_source(project):
        _unsafe("工程、标定或焊缝已修改，请按 F8 重新规划")
    ids = tuple(r.id for r in project.robots)
    a = s.assignment
    if (len(set(ids)) != 2 or ids != s.robot_ids or ids != a.robot_ids
            or set(s.arm_trajectories) != set(ids) or set(a.arm_weld_ids) != set(ids)):
        _unsafe("双臂槽位与规划快照不符")
    enabled = {w.id: w for w in project.welds if w.enabled}
    if not enabled or a.unassigned_weld_ids or set(a.assignments) != set(enabled):
        _unsafe("有未分配或未扫描的启用焊缝，禁止部分导出")
    planned = [(wid, rid) for rid in ids for wid in a.arm_weld_ids[rid]]
    if (len(planned) != len(enabled) or dict(planned) != a.assignments or
            any(enabled[w].robot_id not in (None, r) for w, r in planned)):
        _unsafe("焊缝归属与轨迹不符")
    if not s.matches_verification():
        _unsafe("联合复验记录缺失或已变化，请重新扫描")
    if (not s.sample_times_s or s.sample_times_s[0] != 0. or s.sample_times_s[-1] != s.duration_s
            or not isfinite(s.duration_s) or s.duration_s <= 0 or s.min_clearance_mm is None
            or not isfinite(s.min_clearance_mm) or s.min_clearance_mm < 0):
        _unsafe("联合采样或净距记录不完整")
    if s.min_saddle_gap_mm is not None:
        gap = s.observed_min_saddle_gap_mm
        if gap is None or not isfinite(gap) or not gap >= s.min_saddle_gap_mm > 0:
            _unsafe("共梁滑鞍未满足最小中心距")
    for robot in project.robots:
        rid = robot.id
        arm = s.arm_trajectories[rid]
        if (arm.program.robot_id != rid or arm.kin.model != robot or not fully_clear(arm)
                or arm.frames[0].phase != "home" or arm.frames[0].t_s != 0.
                or arm.frames[-1].phase != ("park" if a.arm_weld_ids[rid] else "home")):
            _unsafe("单臂运动或停靠未通过完整检查")
        expected = [(w.id, i) for _, w, i, _ in weld_runs(project, [enabled[k] for k in a.arm_weld_ids[rid]])]
        if expected != [(seg.weld_id, seg.pass_index) for seg in arm.program.segments if seg.phase == "weld"]:
            _unsafe("焊缝道次与分配顺序不符")
        carrier = carrier_motion(project, robot)
        if ((arm.carrier is None) != (carrier is None) or carrier and
                (arm.carrier.pos != carrier.pos or not np.array_equal(arm.carrier.parent, carrier.parent)
                 or not np.array_equal(arm.carrier.inverse_home, carrier.inverse_home))):
            _unsafe("承载轴与工程标定不一致")


def _events(s, abb):
    arms = s.arm_trajectories
    ids = s.robot_ids
    events = {rid: {} for rid in ids}
    for index, b in enumerate(s.sync_barriers, 1):
        low, high = b.waiting_robot_id, b.releasing_robot_id
        if (type(b.sync_id) is not int or index != b.sync_id or {low, high} != set(ids)
                or not 0 <= b.wait_start_s < b.wait_end_s <= s.duration_s):
            _unsafe("同步编号、角色或时间窗无效")
        for rid in (low, high):
            frames = arms[rid].frames
            matches = [i for i, f in enumerate(frames) if f.t_s == b.wait_end_s]
            if len(matches) != 1:
                _unsafe(f"同步屏障 {index} 无唯一精确落点")
            i, = matches
            f = frames[i]
            if rid == low:
                prev = frames[i-1]
                if (not i or i+1 >= len(frames) or f.phase != SYNC_WAIT_PHASE
                        or prev.phase not in ("home", "park") or prev.t_s != b.wait_start_s
                        or f.joints_deg != prev.joints_deg or f.positioner_joints != prev.positioner_joints
                        or f.joints_deg != arms[rid].program.home_joints
                        or frames[i+1].weld_id != b.after_weld_id):
                    _unsafe(f"同步屏障 {index} 未在安全停靠位静止等待")
            elif (f.phase not in ("park", "retract", "home")
                  or i+1 < len(frames) and frames[i+1].segment_index == f.segment_index):
                _unsafe(f"同步屏障 {index} 放行点须为退枪或停靠终点")
            if i+1 in events[rid]:
                _unsafe("同一点有重复握手")
            role = "rendezvous" if abb else "wait" if rid == low else "signal"
            events[rid][i+1] = IRSyncEvent(index, role, 100+index, 2-ids.index(rid), i+1,
                                           b.wait_end_s-b.wait_start_s, b.reason_zh)
    for rid in ids:
        for i, f in enumerate(arms[rid].frames, 1):
            if f.phase == SYNC_WAIT_PHASE and i not in events[rid]:
                _unsafe("存在未绑定握手的等待点")
    return {rid: tuple(v[k] for k in sorted(v)) for rid, v in events.items()}


def build_dual_ir(project, dual_solved, *, plugin_id=None, program_name=None, uframe_num=1,
                  utool_num=1, user_frame_matrix=IDENTITY, joint_speed_pct=20,
                  allow_unsafe=False) -> DualTrajectoryIR:
    if allow_unsafe is not False:
        _unsafe("双臂程序与联合报表均不允许绕过安全检查")
    s = dual_solved
    options = dict(program_name=program_name, uframe_num=uframe_num, utool_num=utool_num,
                   user_frame_matrix=user_frame_matrix, joint_speed_pct=joint_speed_pct)
    warnings = (DUAL_WARNING, TIMING_WARNING)
    try:
        _check_scan(project, s)
        events = _events(s, plugin_id == "abb_rapid")
        arms = {}
        for robot in project.robots:
            # Place the local slide first, followed by shared workpiece axes.
            positions = [p for p in project.positioners if p.carries_robot == robot.id]
            positions.extend(p for p in project.positioners if p.carries_robot is None)
            local = replace(project, positioners=positions)
            arms[robot.id] = _build_ir(local, s.arm_trajectories[robot.id], robot,
                                        dual=True, warnings=warnings, **options)
    except WeldError as exc:
        if exc.code in ("ERR_EXPORT_OPTION", "ERR_EXPORT_UNSAFE"):
            raise
        _unsafe(f"双臂复验数据无效，{exc}")
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, ArithmeticError) as exc:
        _unsafe(f"无法确认双臂轨迹安全，{exc}")
    return DualTrajectoryIR(arms, s.robot_ids, s.sync_barriers, events, s.duration_s,
                            s.single_arm_reference_s, s.speedup_ratio, s.assignment.balance_ratio,
                            s.min_clearance_mm, s.min_saddle_gap_mm, s.observed_min_saddle_gap_mm,
                            s.status, dict(s.code_counts), warnings, dict(options, plugin_id=plugin_id))


def require_dual_exportable(project, dual_solved, *, allow_unsafe=False):
    """Run the same source, sampling, joint, FK and barrier checks used by both exporters."""
    build_dual_ir(project, dual_solved, allow_unsafe=allow_unsafe)


def export_dual_program(plugin_id, project, dual_solved, **options) -> DualExportResult:
    plugin = get_plugin(plugin_id)
    if plugin_id not in SUFFIXES or not plugin.is_complete:
        raise WeldError("ERR_EXPORT_PLUGIN", "仅支持已实现成对握手的后处理器")
    keys = ("program_name", "uframe_num", "utool_num", "user_frame_matrix", "joint_speed_pct", "allow_unsafe")
    ir = build_dual_ir(project, dual_solved, plugin_id=plugin_id,
                       **{k: options.pop(k) for k in keys if k in options})
    primary = ir.arm_irs[ir.robot_ids[0]]
    stem = setup_stem(primary) if primary.setup_info else identifier(primary.program_name, 27)
    results = {}
    for slot, rid in enumerate(ir.robot_ids, 1):
        filename = f"{stem}{SUFFIXES[plugin_id]}{slot}{plugin.file_extension}"
        name = f"{stem}_ROB{slot}" if plugin_id == "abb_rapid" else f"{stem[:6]}_{slot}"
        arm = ir.arm_irs[rid]
        if not arm.setup_info and plugin_id != "kuka_krl":
            arm = replace(arm, program_name=name)
        events = ir.arm_sync_events[rid]
        paired = _PairedArmIR(**vars(arm), arm_slot=slot, sync_by_point={e.point_index: e for e in events})
        result = _render(plugin, paired, project, **options)
        # Multi-file processors bind the module name to both physical filenames.
        tags = dict(arm_slot=slot, robot_id=rid, sync_events=events)
        companions = tuple(replace(c, metadata=dict(c.metadata, **tags)) for c in result.companions)
        results[rid] = replace(result, filename=result.filename if companions else filename,
                               companions=companions, metadata=dict(result.metadata, **tags))
    files = tuple(f for arm in results.values() for f in arm.files)
    warnings = tuple(dict.fromkeys(w for f in files for w in f.warnings))
    metadata = dict(point_count=sum(len(a.points) for a in ir.arm_irs.values()), source_status=ir.source_status,
                    sync_count=len(ir.sync_barriers), duration_s=ir.duration_s, unsafe=False,
                    arm_point_counts={rid: len(a.points) for rid, a in ir.arm_irs.items()})
    metadata.update(primary.setup_info)
    return DualExportResult(plugin_id, plugin.display_name, files, results, ir.sync_barriers, warnings, metadata)
