"""Explain physical planning events and verify repairs on private project snapshots."""
from copy import deepcopy
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

from weldstudio.core.models import (
    PE_ARM_INTERFERENCE, PE_CHAIN_UNSUPPORTED, PE_SADDLE_GAP, PE_COLLISION, PE_IK_NO_CONVERGE,
    PE_IK_UNREACHABLE, PE_JOINT_FLIP, PE_JOINT_LIMIT, PE_JOINT_WRAP, PE_NOT_CHECKED,
    PE_SINGULARITY, PE_URDF_INVALID, Project, WeldError,
)
from weldstudio.correction import apply_correction
from weldstudio.robot.layout import bearing_surface, recompute_recommended_station, place_gantry_inverted_workcell
from weldstudio.collision.scene import carrier_motion
from weldstudio.robot.platforms import ENV_PEDESTAL, ENV_RISERS, ENV_TABLE, build_stable_workcell, is_platform
from .optimize import optimize_torch_angles
from .plan import SolvedTrajectory, plan_program
from .program import home_axes, make_program

CLEAR_TEXT = "整机规划全部站位安全通过（CLEAR），可导出机器人程序与工艺报表"
_PHASES = {"home": "起始", "transition": "转场", "approach": "进枪", "weld": "焊接",
           "retract": "退枪", "park": "返回"}


@dataclass(frozen=True)
class ErrorCatalogEntry:
    code: str
    name_zh: str
    severity_zh: str
    cause_zh: str
    fix_zh: str


ERROR_CATALOG: tuple[ErrorCatalogEntry, ...] = (
    ErrorCatalogEntry(
        PE_COLLISION, "实体碰撞干涉", "严重（阻断导出）",
        "焊枪、机器人连杆、滑鞍或夹具与工件/工作台/底座/自身发生几何干涉。",
        "1) 双击报错行查看 3D 标红干涉部位；2) 焊枪撞工件优先按 F9 姿态寻优或调大工作角（如 45°→65°）/翻转焊缝；"
        "3) 撞工作台请点「加装 60mm 垫块」或垫高工件；4) 连杆撞底座/工件请点「重算推荐站位」或绕 Z 旋 90°。"
    ),
    ErrorCatalogEntry(
        PE_IK_UNREACHABLE, "目标不可达或搜索耗尽", "严重（阻断导出）",
        "目标超出参考臂展或多初值搜索耗尽。搜索失败本身不能证明超出物理臂展。",
        "1) 点「重算推荐站位」让基座靠近焊缝；2) 绕 Z 旋转工件 90° 将远端焊缝转近；"
        "3) 超长件/宽件请在向导中切换为「悬臂龙门倒挂工作站」或换更大臂展机器人。"
    ),
    ErrorCatalogEntry(
        PE_IK_NO_CONVERGE, "逆运动学未收敛", "严重（阻断导出）",
        "目标虽在参考球臂展内，但当前焊枪姿态受关节限位/构型约束导致无精确逆解。",
        "1) 调整该焊缝工作角/行走角（或按 F9 自动寻优）；2) 翻转焊缝行走方向；"
        "3) 微调机器人基座距离/标高（重算推荐站位）或将立/仰焊通过翻身工步/变位机转为平角焊。"
    ),
    ErrorCatalogEntry(
        PE_JOINT_LIMIT, "关节或外轴超限", "严重（阻断导出）",
        "某一关节（J1–J6 或外轴）所需位置超出物理硬限位或右侧设置的软限位。",
        "1) 核对右侧「工作站」面板中的 J2 软下限或外轴限位是否设得过紧；"
        "2) 翻转焊缝或按 F9 换枪姿；3) 调整基座朝向与距离（重算推荐站位）。"
    ),
    ErrorCatalogEntry(
        PE_JOINT_FLIP, "关节突变 / 腕部翻折", "警告（阻断正式导出）",
        "相邻两站间某关节角发生大幅跳变（典型为腕部 J4/J6 180° 翻转），真机易甩枪。",
        "1) 轻微调整行走角（如 ±5°~15°）或按 F9 避开腕部翻转区；"
        "2) 翻转焊缝方向或将长焊缝拆分为两段（Split）重新进枪。"
    ),
    ErrorCatalogEntry(
        PE_SINGULARITY, "接近运动学奇异点", "警告（阻断正式导出）",
        "机械臂接近腕部奇异（J5≈0°）、肩部奇异或肘部拉直奇异，微移会导致关节高速剧转。",
        "1) 调整工作角/行走角 5°~15°（避开 J5=0° 直线共轴）；"
        "2) 稍微移近/移远机器人基座，避免手臂完全拉直或手腕位于 J1 正上方。"
    ),
    ErrorCatalogEntry(
        PE_JOINT_WRAP, "关节多圈缠绕风险", "警告（阻断正式导出）",
        "连续轨迹中手腕轴（常为 J4/J6）累计旋转超过安全圈数，易扯断焊枪电缆与送丝管。",
        "1) 调整 Home 起始姿态或将焊缝分段；2) 优化焊缝顺序（缩短空程）或翻转部分焊缝方向使腕部回正。"
    ),
    ErrorCatalogEntry(
        PE_NOT_CHECKED, "未完成校验 / 规划中断", "严重（阻断导出）",
        "扫描被手动取消、缺少起点位姿或模型几何缺失，当前结果未完成安全复验。",
        "补齐机器人/工件几何后重新按 F8 跑完整个扫描流程，未通过前请勿导出。"
    ),
    ErrorCatalogEntry(
        PE_ARM_INTERFERENCE, "双臂时空互碰干涉", "严重（阻断导出）",
        "双臂模式下，同一时刻 Arm-1 与 Arm-2 的连杆、焊枪或滑鞍占据重叠空间。",
        "1) 使用「空间分区」策略或手动将中心跨界焊缝改派给同一臂；"
        "2) 调整双臂焊缝次序，或让系统插入同步等待屏障（SyncWait）错峰进入共享区。"
    ),
    ErrorCatalogEntry(
        PE_SADDLE_GAP, "双滑鞍安全间距不足", "严重（阻断导出）",
        "单梁双滑鞍龙门模式下，左右滑鞍沿横梁的中心距小于最小物理防撞间距。",
        "1) 将相邻焊缝分区隔开，避免两臂同时焊接中段邻近焊缝；"
        "2) 调整焊缝顺序或增大龙门总行程后按 F8 重新联合调度。"
    ),
    ErrorCatalogEntry(
        PE_CHAIN_UNSUPPORTED, "运动链结构不受支持", "严重（加载失败）",
        "导入的机器人组件不包含可解算的串联主运动链或自由度为 0。",
        "请更换带有效 6 轴串联链的 .hecz 机器人或标准 URDF 模型。"
    ),
    ErrorCatalogEntry(
        PE_URDF_INVALID, "URDF 模型定义无效", "严重（加载失败）",
        "URDF 文件缺失关节、网格文件损坏或包含非法路径/数值。",
        "请检查机器人 URDF 与关联 STL 网格是否完整，或重新生成标准机器人资产。"
    ),
)
ERROR_CATALOG_MAP: dict[str, ErrorCatalogEntry] = {e.code: e for e in ERROR_CATALOG}


@dataclass(frozen=True)
class GroupedErrorSummary:
    code: str
    name_zh: str
    severity_zh: str
    weld_id: str | None
    weld_name: str
    count: int
    first_row: int
    first_station: int | None
    sample_detail_zh: str
    fix_zh: str


def summarize_plan_errors(project, solved, diagnosis=None) -> tuple[GroupedErrorSummary, ...]:
    """Aggregate frame-level diagnostics by (code, weld) so users see actionable groups at a glance."""
    if solved is None:
        return ()
    weld_names = {w.id: w.name for w in project.welds}
    buckets = {}
    order = []
    row_idx = 0
    for station_idx, frame in enumerate(solved.frames):
        for event in frame.diagnostics:
            code = event.code
            wid = frame.weld_id
            key = (code, wid)
            if key not in buckets:
                entry = ERROR_CATALOG_MAP.get(code)
                name_zh = entry.name_zh if entry else code
                sev_zh = entry.severity_zh if entry else "异常"
                issue = diagnosis.issues[row_idx] if (diagnosis and row_idx < len(diagnosis.issues)) else None
                sample = issue.headline_zh if issue else name_zh
                fix = issue.advice_zh if issue else (entry.fix_zh if entry else "调整参数后按 F8 重新规划。")
                wname = weld_names.get(wid, "非焊接段 / 转场") if wid else "起始 / 转场"
                buckets[key] = [code, name_zh, sev_zh, wid, wname, 1, row_idx, station_idx, sample, fix]
                order.append(key)
            else:
                buckets[key][5] += 1
            row_idx += 1
    return tuple(GroupedErrorSummary(*buckets[k]) for k in order)


@dataclass(frozen=True)
class DiagnosisIssue:
    category: str
    code: str
    station_index: int
    weld_id: str | None
    headline_zh: str
    advice_zh: str
    recommended_actions: tuple[str, ...]
    pair: tuple[str, ...] = ()
    overreach_mm: float | None = None
    contact_mm: tuple[float, ...] | None = None


@dataclass(frozen=True)
class PlanDiagnosis:
    status: str
    summary_zh: str
    headline_zh: str
    advice_zh: str
    issues: tuple[DiagnosisIssue, ...]
    recommended_actions: tuple[str, ...]
    affected_weld_ids: tuple[str, ...]
    station_summaries: dict[int, str]
    planning_details: dict | None = None

    @property
    def category(self):
        if self.status == "CLEAR":
            return "clear"
        return next((e.category for e in self.issues if e.headline_zh == self.headline_zh), "cancelled")


def _contact(pair):
    keys = set(pair)
    kinds = [key.partition(":")[0] for key in pair]
    if "torch" in kinds and "part" in kinds:
        return ("torch_part_collision", "焊枪与工件干涉", "用 F9 优化枪姿，或翻转焊缝行走方向。",
                ("optimize_angles", "flip_weld"))
    if ("link" in kinds or "torch" in kinds) and keys & {"fixture:"+ENV_TABLE, "fixture:"+ENV_RISERS}:
        action = "焊枪" if "torch" in kinds else "机械臂连杆"
        obstacle = "垫块" if "fixture:"+ENV_RISERS in keys else "工作台"
        if obstacle == "垫块":
            return ("table_collision", action+"撞到垫块", "检查垫块位置，尝试 F9 优化枪姿或绕 Z 轴旋转工件 90°。",
                    ("optimize_angles", "rotate_part_z90"))
        return ("table_collision", action+"撞到焊接工作台", "加装 60 mm 平行垫块，或用 F9 优化枪姿、绕 Z 轴旋转工件 90°。",
                ("add_risers", "optimize_angles", "rotate_part_z90"))
    if kinds.count("link") == 2 or "fixture:"+ENV_PEDESTAL in keys and "link" in kinds:
        title = "机械臂发生自碰撞" if kinds.count("link") == 2 else "机械臂连杆撞到底座"
        return ("self_or_pedestal_collision", title, "重算推荐站位，检查基座和腕部姿态，或用 F9 优化枪姿。",
                ("recompute_station", "optimize_angles"))
    if "fixture" in kinds or "positioner" in kinds:
        return ("fixture_collision", "与工装夹具或变位机干涉", "用 F9 优化枪姿，或调整夹具位置并重新扫描。",
                ("optimize_angles",))
    if "link" in kinds and "part" in kinds:
        return ("link_part_collision", "机械臂连杆与工件干涉", "调整站位或绕 Z 轴旋转工件 90° 后重算。",
                ("recompute_station", "rotate_part_z90"))
    return ("collision", "检测到实体干涉", "核对碰撞对及安装位置，调整后重新扫描。", ("optimize_angles",))


def _axis_text(code, detail):
    joint = detail.get("joint", "关节")
    if code == PE_JOINT_LIMIT:
        if "q" in detail and "limit" in detail:
            lo, hi = detail["limit"]
            return f"{joint} 超限，实际 {detail['q']:.1f}，允许 {lo:g} 至 {hi:g}"
        return f"{joint} 超限"
    if code == PE_JOINT_FLIP:
        return f"{joint} 关节翻转" + (f"，突变 {detail['delta_deg']:+.1f}°" if "delta_deg" in detail else "")
    if code == PE_JOINT_WRAP:
        return f"{joint} 关节缠绕" + (f"，累计 {detail['wrap_total']:+.1f}°" if "wrap_total" in detail else "")
    region = {"wrist": "腕部", "shoulder": "肩部", "elbow": "肘部"}.get(detail.get("type"), "机械臂")
    direction = detail.get("joint_direction")
    if direction is not None and len(direction):
        joint = f"J{np.argmax(np.abs(direction))+1}"
    return f"{region}接近奇异位形，重点检查 {joint}"


def _excess(project, kin, frame, detail):
    # IK diagnostics include a base-frame flange target. Use the matching sphere,
    # never the IK residual (which can be large even inside that sphere).
    if "target_mm" in detail:
        delta = np.asarray(detail["target_mm"])-kin.reach_center_mm
    else:
        base = np.reshape(kin.model.base_matrix, (4, 4))
        carrier = carrier_motion(project, kin.model)
        if carrier:
            base = carrier.delta(frame.positioner_joints) @ base
        shoulder = base[:3, :3] @ kin.reach_center_mm + base[:3, 3]
        delta = np.asarray(detail.get("target_tcp_mm", np.reshape(frame.tcp_matrix, (4, 4))[:3, 3]))-shoulder
    return max(0., float(np.linalg.norm(delta)-kin.reach_mm))


def dual_explanation(event):
    d = event.detail
    if event.code == PE_SADDLE_GAP:
        return (f"共梁滑鞍中心距不足，实测 {d['gap_mm']:.2f} mm，要求至少 {d['min_gap_mm']:.2f} mm",
                "调整两臂分区站位或错峰进入共梁中段，复核左右滑鞍顺序及停靠位置。")
    if event.code == PE_ARM_INTERFERENCE:
        return ("双臂互碰    ·    "+"  /  ".join(d["names"]),
                "两臂同时占用同一空间。请在进入共享区前设置等待，或调整焊缝归属与次序，再按 F8 全程复验。")
    raise ValueError(event.code)


def diagnose_station(project, frame, kin, station_index=0):
    """Return one issue per event, in the same order as the diagnostic rows."""
    issues = []
    for event in frame.diagnostics:
        code = event.code
        d = event.detail if isinstance(event.detail, dict) else {}
        pair = tuple(d.get("pair", ()))
        excess = None
        if code in (PE_ARM_INTERFERENCE, PE_SADDLE_GAP):
            title, advice = dual_explanation(event)
            category, actions = "dual_collision", ()
        elif code == PE_COLLISION:
            category, title, advice, actions = _contact(pair)
            if d.get("names"):
                title += "（"+" / ".join(d["names"])+"）"
        elif code in (PE_IK_UNREACHABLE, PE_IK_NO_CONVERGE):
            category = "unreachable"
            excess = _excess(project, kin, frame, d)
            title = "目标位姿不可达" if code == PE_IK_UNREACHABLE else "目标位姿逆解未收敛"
            if d.get("reason") == "outside_wrist_envelope":
                gap = d.get("wrist_gap_mm", d["nearest_distance_mm"])
                title = f"腕心超出可达包络下界 {gap:.2f} mm"
            elif d.get("reason") == "search_exhausted":
                title = f"逆解搜索耗尽（{d.get('seed_count', 0)} 次），尚不能判定物理不可达"
            elif excess > 0:
                title += f"，超出约 {excess:.1f} mm"
            else:
                title += "，位于参考臂展内，需检查姿态与关节约束"
            advice = "重算推荐站位，使基座靠近工作台，或评估龙门导轨。"
            if any(pos.carries_robot == kin.model.id for pos in project.positioners):
                advice = "重算龙门分区站位，检查导轨行程、横向偏置和倒挂净高。"
            actions = ("recompute_station", "optimize_angles")
        elif code in (PE_JOINT_LIMIT, PE_JOINT_FLIP, PE_JOINT_WRAP, PE_SINGULARITY):
            category, title = "kinematic_warning", _axis_text(code, d)
            advice = "检查关节行程与起始姿态，尝试 F9 优化枪姿或翻转行走方向。"
            actions = ("optimize_angles", "flip_weld", "recompute_station")
        elif code == PE_NOT_CHECKED:
            category = "cancelled"
            title = {"cancelled": "规划已取消", "unknown_start_pose": "起点位姿未知，未完成检查",
                     "missing_link_geometry": "连杆几何缺失，未完成检查"}.get(d.get("reason"), "未完成检查")
            advice, actions = "补齐模型并重新执行 F8 全程检查，通过前请勿导出。", ()
        else:
            category, title = "unchecked", f"规划异常（{code}）"
            advice, actions = "核对机器人模型及运动链后重新扫描。", ()
        point = d.get("point_mm")
        issues.append(DiagnosisIssue(category, code, station_index, frame.weld_id, title, advice,
                                     ("auto_heal", *actions) if actions else (), pair, excess,
                                     tuple(point) if point is not None else None))
    return tuple(issues)


def planning_summary(details):
    if not details:
        return ""
    phase = {"entry_rrt": "进场转场", "return_rrt": "回程转场", "dual_sync": "双臂同步",
             **_PHASES}.get(details["failed_stage"])
    reason = {"success": "成功", "start_in_collision": "起点碰撞", "goal_in_collision": "终点碰撞",
              "cancelled": "已取消", "max_iterations": "迭代耗尽", "not_entered": "未进入"}
    counts = f"已检 {details['checked_frames']} / {details['total_frames']} 帧"
    fields = [counts]
    if phase:
        fields.append("首个异常 · "+phase)
    if "rrt_reason" in details:
        r = details["rrt_reason"]
        fields.append("RRT "+reason.get(r, r))
    if details.get("collision_pairs"):
        fields.append(" ↔ ".join(details["collision_pairs"][0]))
    trials = details.get("candidates", ())
    rejected = sum("rejected" in c for c in trials)
    if rejected:
        fields.append(f"候选受阻 {rejected}/{len(trials)}")
    if phase:
        fields.append("禁止导出")
    return "    ·    ".join(fields)


def fully_clear(solved):
    """Reject incomplete scans, warnings and inconsistencies between samples and frames."""
    if (not solved or solved.cancelled or solved.status != "CLEAR" or not solved.frames
            or len(solved.frames) != len(solved.report.samples) or solved.report.conflicts):
        return False
    segments = solved.program.segments
    if tuple(dict.fromkeys(f.segment_index for f in solved.frames)) != tuple(range(len(segments))):
        return False
    return all(f.status == "CLEAR" and not f.diagnostics and f.joints_deg is not None
               and np.isfinite(f.joints_deg).all() and np.isfinite(f.tcp_matrix).all() and np.isfinite(f.t_s)
               and f.phase == segments[f.segment_index].phase and f.weld_id == segments[f.segment_index].weld_id
               and not s.codes and s.joints == f.joints_deg and s.index == i
               for i, (f, s) in enumerate(zip(solved.frames, solved.report.samples)))


def diagnose_plan(project, solved, kin, geometry=None) -> PlanDiagnosis:
    names = {w.id: w.name for w in project.welds}
    issues, summaries = [], {}
    for i, frame in enumerate(solved.frames):
        events = diagnose_station(project, frame, kin, i)
        issues.extend(events)
        prefix = f"#{i:03}  {_PHASES.get(frame.phase, frame.phase)}  {names.get(frame.weld_id, '')}".strip()
        reason = "；".join(dict.fromkeys(e.headline_zh for e in events))
        summaries[i] = prefix+" · "+(reason or ("该站检查通过" if frame.status == "CLEAR" else "该站未通过检查"))
    details = solved.planning_details
    if fully_clear(solved):
        return PlanDiagnosis("CLEAR", CLEAR_TEXT, "整机规划全部站位安全通过（CLEAR）",
                             "可导出机器人程序与工艺报表", (), (), (), summaries, details)
    status = "NOT_CHECKED" if solved.cancelled or solved.status == "CLEAR" else solved.status
    if solved.cancelled or not issues:
        title = "规划已取消" if solved.cancelled else "轨迹未完成检查"
        return PlanDiagnosis(status, title+"，请重新执行 F8。", title, "重新执行 F8 全程检查，通过前请勿导出。",
                             tuple(issues), (), (), summaries, details)
    priority = ("torch_part_collision", "table_collision", "self_or_pedestal_collision", "fixture_collision",
                "unreachable", "kinematic_warning")
    first = min(issues, key=lambda e: priority.index(e.category) if e.category in priority else len(priority))
    actions = tuple(dict.fromkeys(a for e in (first, *issues) for a in e.recommended_actions))
    ids = tuple(dict.fromkeys(e.weld_id for e in issues if e.weld_id))
    count = len({e.station_index for e in issues})
    summary = f"{count} 个异常站位 · {first.headline_zh}。{first.advice_zh}"
    return PlanDiagnosis(status, summary, first.headline_zh, first.advice_zh, tuple(issues), actions, ids, summaries, details)


@dataclass(frozen=True)
class HealAttempt:
    step: int
    action: str
    summary_zh: str
    before_conflicts: int
    after_conflicts: int
    status: str
    accepted: bool
    elapsed_s: float
    before_issues: int
    after_issues: int


@dataclass(frozen=True)
class AutoHealResult:
    healed: bool
    changed: bool
    cancelled: bool
    summary_zh: str
    attempts: tuple[HealAttempt, ...]
    candidate_project: Project | None
    solved: SolvedTrajectory | None
    diagnosis: PlanDiagnosis | None
    best_partial: HealAttempt | None = None


def add_risers(project, geometry, kin):
    """Keep the weld datum and table dimensions, with 60 mm below the work."""
    installed = {f.id: f for f in project.fixtures if is_platform(f)}
    if ENV_TABLE not in installed or ENV_RISERS in installed or not geometry:
        raise WeldError("ERR_REFERENCE", "需要已有工作台、未安装垫块且有可见工件")
    surface = bearing_surface(project)
    table = installed[ENV_TABLE]
    preset = table.envelope["path"].split("/env_")[-1][:-4]
    custom = None
    if preset == "table_custom":
        from weldstudio.collision.scene import _fixture_mesh
        custom = _fixture_mesh(table, project.assets).extents
    track = next((p for p in project.positioners if p.carries_robot == kin.model.id and p.kind == "linear_track"), None)
    if track:
        from weldstudio.robot.platforms import SADDLE_HEIGHT
        placement = np.reshape(track.placement, (4, 4))
        lateral = placement[:2, 1] @ (placement[:2, 3]-surface.center_xy)
        return place_gantry_inverted_workcell(
            project, geometry, kin, table_preset=preset, custom_table_mm=custom, add_risers=True,
            gantry_stroke_mm=float(np.ptp(track.axes[0].limit)), gantry_lateral_mm=lateral,
            gantry_height_mm=placement[2, 3]-surface.top_z+SADDLE_HEIGHT, anchor=(*surface.center_xy, surface.top_z))
    return build_stable_workcell(project, geometry, kin=kin, table_preset=preset, custom_table_mm=custom,
                                 add_risers=True, add_pedestal=ENV_PEDESTAL in installed,
                                 anchor=(*surface.center_xy, surface.top_z))


def _ordered_ids(program):
    return tuple(s.weld_id for s in program.segments if s.phase == "weld" and s.pass_index in (None, 0))


def _program(project, robot, welds, solved):
    current = next((p for p in project.programs if p.robot_id == robot.id), None)
    # Never shorten an existing program to obtain a passing result, even when
    # the caller selects only some seams for repair.
    if current:
        disabled = {w.id for w in project.welds if not w.enabled}
        if any(s.weld_id in disabled for s in current.segments):
            # Remove whole disabled runs only on the isolated copy. Preserve
            # the remaining passes, speeds, order, Home and park.
            current.segments[:] = [s for s in current.segments if s.weld_id not in disabled]
            if not _ordered_ids(current):
                project.programs.remove(current)
                current = None
        if current:
            return current
    if solved and solved.program.robot_id == robot.id and solved.matches_source(project, robot):
        program = deepcopy(solved.program)
    else:
        by_id = {w.id: w for w in project.welds}
        selected = [by_id[w.id] for w in welds] if welds is not None else project.welds
        program = make_program(project, robot, selected)
    project.programs.append(program)
    return program


def _reposition(project, geometry, arm):
    """Station change only. All routing and acceptance remain in the common verifier."""
    if geometry is None:
        from weldstudio.cad.importer import read_geometry
        geometry = {p.id: read_geometry(p) for p in project.parts if p.visible}
    recompute_recommended_station(project, geometry, arm)


class _Cancelled(Exception):
    pass


_LABELS = {"preflight": "检查原轨迹", "optimize_angles": "逐缝姿态寻优",
           "flip_and_optimize": "翻转行走方向并寻优", "add_risers": "加装 60 mm 平行垫块",
           "recompute_station": "重算推荐站位与底座", "gantry_stationing": "重算龙门分区站位"}


def _counts(result):
    if result is None:
        return 0, 0
    return len(result.report.conflicts), sum(bool(s.codes) for s in result.report.samples)


class _Heal:
    def __init__(self, project, model, kin, welds, solved, geometry, axes, limits, correction, targets,
                 cancel_check, progress_cb):
        self.original = deepcopy(project)
        self.robot_index = next(i for i, r in enumerate(self.original.robots) if r.id == model.id)
        robot = self.original.robots[self.robot_index]
        self.kin = replace(kin, model=robot)
        enabled_ids = {w.id for w in self.original.welds if w.enabled}
        welds = None if welds is None else tuple(w for w in welds if w.enabled and w.id in enabled_ids)
        if not enabled_ids or welds == ():
            raise WeldError("ERR_PROGRAM", "请先启用至少一条焊缝")
        self.program = _program(self.original, robot, welds, solved)
        self.ids = _ordered_ids(self.program)
        self.selected = set(self.ids) if welds is None else {w.id for w in welds}
        if not self.selected or not self.selected <= set(self.ids):
            raise WeldError("ERR_PROGRAM", "请选择当前轨迹程序中的焊缝")
        self.geometry, self.axes, self.limits = geometry, axes, limits
        self.track = next((pos for pos in self.original.positioners if pos.carries_robot == robot.id
                           and pos.kind == "linear_track"), None)
        self.correction, self.targets = correction, targets
        self.cancel_check, self.progress_cb = cancel_check, progress_cb
        self.stopped = False
        self.attempts = []
        self.baseline = self.diagnosis = self.partial = None
        self.supplied = solved
        self.step, self.action = 0, "preflight"

    def stop(self):
        self.stopped = self.stopped or bool(self.cancel_check and self.cancel_check())
        return self.stopped

    def notify(self, message=""):
        if self.progress_cb and not self.stopped:
            self.progress_cb(_LABELS[self.action]+message, self.step, 3)
        if self.stop():
            raise _Cancelled

    def verify(self, project, arm):
        welds = {w.id: w for w in project.welds}
        program = next(p for p in project.programs if p.id == self.program.id)
        self.notify(" · 全轨迹复核")
        result = plan_program(project, arm.model, arm, [welds[i] for i in self.ids], program=program,
                              positioner_joints=self.axes, joint_limits=self.limits, use_rrt=True,
                              correction=self.correction, correction_weld_ids=self.targets,
                              cancel_check=self.stop,
                              progress_cb=lambda n, total: self.notify(f" · 复核 {n}/{total} 段"))
        if self.stop() or result.cancelled:
            raise _Cancelled
        if result.program != program:
            project.programs[project.programs.index(program)] = result.program
        if not result.matches_source(project, arm.model):
            raise WeldError("ERR_PROGRAM", "复核结果与工程快照不一致")
        return result

    def tune(self, project, arm, ids):
        source = (apply_correction(project, self.correction, weld_ids=self.targets)
                  if self.correction else project)
        source_welds = {w.id: w for w in source.welds}
        model = source.robots[self.robot_index]
        notes = []
        for weld in project.welds:
            if weld.id not in ids or weld.id not in self.selected:
                continue
            self.notify(" · "+weld.name)
            axes = self.axes
            if axes and not isinstance(axes, dict):
                axes = axes[self.ids.index(weld.id)]
            angles = optimize_torch_angles(source, model, arm, source_welds[weld.id],
                                           positioner_joints=axes, joint_limits=self.limits,
                                           progress_cb=lambda i, n: self.notify(f" · {weld.name} · 枪姿 {i}/{n}"),
                                           cancel_check=self.stop)
            if angles.cancelled or self.stop():
                raise _Cancelled
            if angles.feasible:
                weld.work_angle_deg, weld.travel_angle_deg = angles.work_angle_deg, angles.travel_angle_deg
                notes.append(f"{weld.name} {weld.work_angle_deg:g}° / {weld.travel_angle_deg:g}°")
            else:
                notes.append(f"{weld.name} 未找到可行枪姿")
        return "，".join(notes)

    def record(self, result, status, accepted, note):
        before, n = _counts(self.baseline)
        after, m = _counts(result) if result else (before, n)
        title = _LABELS[self.action]+(" · "+note if note else "")
        attempt = HealAttempt(self.step, self.action, title, before, after, status, accepted,
                              perf_counter()-self.started, n, m)
        self.attempts.append(attempt)
        if result and not accepted and not result.cancelled and (m, after) < (n, before):
            if self.partial is None or (m, after) < (self.partial.after_issues, self.partial.after_conflicts):
                self.partial = attempt

    def trial(self, step, action):
        self.step, self.action, self.started = step, action, perf_counter()
        self.notify()
        candidate = deepcopy(self.intermediate if step == 2 else self.original)
        arm = replace(self.kin, model=candidate.robots[self.robot_index])
        affected = self.remaining if step == 2 else self.diagnosis.affected_weld_ids
        note = ""
        if step < 3:
            if step == 2:
                for weld in candidate.welds:
                    if weld.id in affected and weld.id in self.selected:
                        weld.flip()
            note = self.tune(candidate, arm, affected)
        elif action == "add_risers":
            add_risers(candidate, self.geometry, arm)
        elif action == "gantry_stationing":
            # Release only this slide. Other positioners retain their per-run targets.
            from weldstudio.robot.layout import compute_gantry_stationing
            by_id = {w.id: w for w in candidate.welds}
            stations = compute_gantry_stationing(candidate, [by_id[i] for i in self.ids], arm)
            old = self.axes if isinstance(self.axes, (tuple, list)) else [self.axes or {}]*len(stations)
            self.axes = [{**x, **station} for x, station in zip(old, stations, strict=True)]
            note = " / ".join(f"{x[self.track.id][0]:.1f}" for x in stations)+" mm"
        else:
            _reposition(candidate, self.geometry, arm)
        result = self.verify(candidate, arm)
        if step == 3 and not fully_clear(result):
            # A new layout may require a different wrist orientation.
            pending = diagnose_plan(candidate, result, arm).affected_weld_ids
            if pending:
                tuned = deepcopy(candidate)
                tuned_arm = replace(arm, model=tuned.robots[self.robot_index])
                detail = self.tune(tuned, tuned_arm, pending)
                followup = self.verify(tuned, tuned_arm)
                if fully_clear(followup) or _counts(followup)[1] < _counts(result)[1]:
                    candidate, arm, result, note = tuned, tuned_arm, followup, detail
        self.notify(" · 汇总复核结果")
        ok = fully_clear(result)
        diagnosis = diagnose_plan(candidate, result, arm)
        if step == 1 and not ok and diagnosis.affected_weld_ids:
            self.intermediate, self.remaining = candidate, diagnosis.affected_weld_ids
        if self.stop():
            raise _Cancelled
        self.record(result, diagnosis.status, ok, note if ok else (note+" "+diagnosis.headline_zh).strip())
        if ok:
            return AutoHealResult(True, True, False, _LABELS[action]+"后，"+CLEAR_TEXT,
                                  tuple(self.attempts), candidate, result, diagnosis)

    def failed(self, summary, cancelled=False):
        return AutoHealResult(False, False, cancelled, summary, tuple(self.attempts), None,
                              self.baseline, self.diagnosis, self.partial)

    def run(self):
        self.started = perf_counter()
        try:
            self.notify()
            result = self.supplied
            # Axis requests and operating limits are not part of matches_source().
            home = home_axes(self.original)
            if (self.track and result and not self.axes and not result.cancelled
                    and result.program == self.program and result.matches_source(self.original, self.kin.model)):
                previous = {f.weld_id: f.positioner_joints for f in result.frames if f.phase == "weld"}
                if all(uid in previous for uid in self.ids):
                    self.axes = [previous[uid] for uid in self.ids]
            if (not result or result.cancelled or result.program != self.program
                    or not result.matches_source(self.original, self.kin.model)
                    or result.correction != self.correction or result.correction_weld_ids != self.targets
                    or self.limits or (self.axes and self.axes != home)
                    or any(f.positioner_joints != home for f in result.frames)):
                result = self.verify(self.original, self.kin)
            self.baseline = result
            self.diagnosis = diagnose_plan(self.original, result, self.kin, self.geometry)
            self.notify(" · 诊断完成")
            ok = fully_clear(result)
            self.record(result, self.diagnosis.status, ok, self.diagnosis.headline_zh)
            if ok:
                return AutoHealResult(True, False, False, CLEAR_TEXT, tuple(self.attempts),
                                      self.original, result, self.diagnosis)
            kinds = {e.category for e in self.diagnosis.issues}
            self.intermediate, self.remaining = self.original, self.diagnosis.affected_weld_ids
            stages = []
            if self.track and "unreachable" in kinds:
                # A fixed rail pose can be metres away. Repartition before
                # searching wrist angles that cannot span that distance.
                stages.append((3, "gantry_stationing"))
            if self.diagnosis.affected_weld_ids and self.diagnosis.recommended_actions:
                stages.extend(((1, "optimize_angles"), (2, "flip_and_optimize")))
            fixtures = {f.id for f in self.original.fixtures if is_platform(f)}
            fixed = self.correction is not None
            if not fixed and self.robot_index == 0:
                if self.geometry and "table_collision" in kinds and ENV_TABLE in fixtures and ENV_RISERS not in fixtures:
                    stages.append((3, "add_risers"))
                if not self.track and kinds & {"unreachable", "self_or_pedestal_collision"}:
                    stages.append((3, "recompute_station"))
            for step, action in stages:
                try:
                    accepted = self.trial(step, action)
                    if accepted:
                        return accepted
                except WeldError as exc:
                    self.record(None, "NOT_CHECKED", False, str(exc))
            reason = "自愈未通过，已保留原工程。"+self.diagnosis.summary_zh
            if self.partial:
                reason += f"仅部分改善，仍有 {self.partial.after_issues} 个异常站位。"+self.partial.summary_zh+"。"
            if fixed:
                reason += "当前有固定纠偏，未移动工作站，请核实偏移。"
            elif not self.geometry and "table_collision" in kinds:
                reason += "缺少工件几何，未改动工作站。"
            return self.failed(reason)
        except _Cancelled:
            self.record(None, "NOT_CHECKED", False, "用户取消，未采纳")
            return self.failed("已取消自愈，原工程未修改。请重新执行 F8 检查。", True)


def auto_heal_plan(project, robot_model, kin, welds=None, *, solved=None, geometry=None,
                   positioner_joints=None, joint_limits=None, correction=None, correction_weld_ids=None,
                   cancel_check=None, progress_cb=None) -> AutoHealResult:
    """Bounded search. Only publish a complete, source-matched, fully clear trajectory."""
    return _Heal(project, robot_model, kin, welds, solved, geometry, positioner_joints, joint_limits,
                 correction, correction_weld_ids, cancel_check, progress_cb).run()
