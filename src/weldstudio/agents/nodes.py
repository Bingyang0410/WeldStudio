"""Shared engineering nodes and optional offline process simulations."""
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from weldstudio.cad.importer import read_geometry
from weldstudio.correction import apply_correction
from weldstudio.correction.icp import load_point_cloud, solve_icp_correction
from weldstudio.core.models import PE_ARM_INTERFERENCE, PE_SADDLE_GAP, WeldError
from weldstudio.export import export_dual_program, export_program
from weldstudio.export.report import export_dual_report, export_report
from weldstudio.robot import load_robot
from weldstudio.robot.dual_arm import assign_dual_welds
from weldstudio.robot.layout import (
    assess_gantry_reach, auto_lay_flat_on_table, bearing_surface, compute_gantry_stationing,
    compute_reach_envelope, SADDLE_HEIGHT,
)
from weldstudio.robot.platforms import rests_on_surface
from weldstudio.trajectory.diagnostics import auto_heal_plan, fully_clear
from weldstudio.trajectory.dual_plan import plan_dual_program
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.program import make_program
from weldstudio.welds.classify import classify_project_welds
from weldstudio.welds.detector import detect_assembly_seams, detect_fillets
from weldstudio.welds.process_library import (
    DEFAULTED, apply_process_matches, load_builtin_process_library, preview_process_matches,
)
from weldstudio.welds.sequencing import order_welds
from weldstudio.welds.setups import (
    activate_setup, auto_split_double_sided_setups, auto_split_yaw180_setups, require_setup_scope,
)
from . import sim_tools as sim
from .models import AgentSpec, StepStatus, WeldLineage, CORE_KEYS, FULL_KEYS
from .store import step_path


SPECS = (
    AgentSpec("00", "00", "总控任务规划及管控智能体", "decision", "识别工作站，选择后处理器及依赖图"),
    AgentSpec("01", "01", "工件分析与装夹智能体", "atomic", "测量世界包围盒与承载面接触", ("00",)),
    AgentSpec("02", "02", "焊缝识别与语义分析智能体", "atomic", "识别接头和焊位，统计端面包角", ("01",)),
    AgentSpec("03", "03", "三维配准纠偏智能体", "atomic", "扫描点云配准与偏移校验", ("02",), optional=True),
    AgentSpec("04", "04", "工步拆分与防变形排序智能体", "control", "选择装夹工步和焊接顺序", ("03",)),
    AgentSpec("05", "05", "机器人任务分配智能体", "control", "评估臂展、外轴与任务负载", ("04",), "plan_prep"),
    AgentSpec("06", "06", "焊接工艺参数推荐智能体", "atomic", "匹配板厚、道次与线能量", ("04",), "plan_prep"),
    AgentSpec("07", "07", "轨迹规划与防碰自愈智能体", "control", "整机逐站规划与安全复验", ("05", "06")),
    AgentSpec("08", "08", "控制程序生成与质量溯源智能体", "control", "复核安全快照，生成程序及工艺报表", ("07",)),
)
FULL_SPECS = (
    *SPECS[:2],
    AgentSpec("02", "02", "3D 多视角粗扫仿真智能体", "atomic", sim.SCAN_NOTE, ("01",)),
    SPECS[3],
    replace(SPECS[2], id="04", code="04", deps=("03",)),
    AgentSpec("05", "05", "线激光精扫与 RANSAC 坡口重建智能体", "atomic", sim.LASER_NOTE, ("04",)),
    replace(SPECS[4], id="06", code="06", deps=("05",)),
    replace(SPECS[5], id="07", code="07", deps=("06",)),
    replace(SPECS[6], id="08", code="08", deps=("06",)),
    AgentSpec("09", "09", "焊接热输入与熔深经验仿真智能体", "atomic", sim.HEAT_NOTE, ("08",)),
    replace(SPECS[7], id="10", code="10", deps=("07", "09")),
    replace(SPECS[8], id="11", code="11", deps=("10",)),
)
BRANDS = ("fanuc_ls", "abb_rapid", "yaskawa_inform", "kuka_krl")


@dataclass(frozen=True)
class WorkflowOptions:
    target_brand: str | None = None
    auto_lay_flat: bool = False
    redetect: bool = False
    scan_points: object = None  # N x 3 world mm or a local cloud path
    scan_part_id: str | None = None
    setup_mode: str = "auto"  # auto, keep, flip, yaw180
    order_strategy: str = "thermal_balanced"
    dual_strategy: str = "spatial_split"
    default_thickness_mm: float = 10.
    auto_heal: bool = False  # RRT is always on; extra physical edits require opt-in
    joint_limits: dict | None = None
    positioner_joints: dict | None = None
    profile: str = "core_8"  # Preserve the original headless API. The primary desktop action uses full_12.
    title: str = ""
    execution_mode: str = "auto"
    review_process: bool = False


def workstation(project, options):
    ids = {f.id for f in project.fixtures}
    rails = [p for p in project.positioners if p.carries_robot and p.kind == "linear_track"]
    if len(project.robots) == 2:
        kind = "dual_gantry_inverted" if rails else "dual_floor_opposed"
    elif any(r.id == "zhongke_floor_rail" for r in rails):
        kind = "zhongke_v1_large"
    elif "std_scene_zhongke_table" in ids:
        kind = "zhongke_v1"
    elif rails:
        kind = "gantry_inverted" if "env_gantry_frame" in ids else "linear_track"
    elif any(not pos.carries_robot for pos in project.positioners):
        kind = "positioner"
    else:
        kind = "fixed"
    kuka = any("KUKA" in r.name.upper() or r.name.upper().startswith("KR") for r in project.robots)
    brand = options.target_brand or ("kuka_krl" if kuka else "fanuc_ls")
    if brand not in BRANDS:
        raise ValueError("未知后处理品牌")
    return kind, brand


def gantry_details(project):
    """Describe the installed cell, independently of the host's current cache availability."""
    arms = []
    for r in project.robots:
        source = getattr(project, "_gantry_origin", {}).get((r.id, r.urdf_file), "当前工程内嵌")
        home = next((pg.home_joints for pg in project.programs if pg.robot_id == r.id),
                    r.joint_zeros or (0.,)*6)
        arms.append(dict(model=r.name, source=source, home_deg=list(home)))
    rail = next(p for p in project.positioners if p.carries_robot and p.kind == "linear_track")
    height = rail.placement[11]+SADDLE_HEIGHT-bearing_surface(project).top_z
    return dict(arms=arms, tcp_offset_mm=list(project.cell.tcp_matrix[3:12:4]), beam_height_mm=round(height, 6))


def gantry_description(details):
    def vector(xs):
        return "("+", ".join(f"{v:g}" for v in xs)+")"
    arms = details["arms"]
    lines = []
    for i, a in enumerate(arms):
        if i and a == arms[0]:
            continue
        label = "双臂" if len(arms) == 2 and arms[0] == arms[1] else f"臂 {i+1}"
        model = a["model"].removeprefix("中科 1.0 (").removesuffix(")") if a["source"] == "本地缓存" else a["model"]
        lines.append(f"{label} · {model}（{a['source']}） · Home {vector(a['home_deg'])}°")
    lines.append(f"TCP 偏移 {vector(details['tcp_offset_mm'])} mm · 梁高 {details['beam_height_mm']:g} mm（相对台面）")
    return "\n".join(lines)


def supervise(t):
    p = t.project
    kind, brand = t.call(workstation, p, t.options, describe=lambda pair: list(pair))
    if len(p.robots) not in (1, 2):
        raise WeldError("ERR_REFERENCE", "工作站需要一台或两台机器人")
    t.context.chains = [t.call(load_robot, r, p.assets, params={"robot": r.name},
                               describe=lambda k: {"dof": k.dof, "reach_mm": k.reach_mm}) for r in p.robots]
    t.metrics.update(workstation_kind=kind, target_brand=brand, robots=[r.name for r in p.robots],
                     plan=t.context.plan.to_dict())
    if kind == "dual_gantry_inverted":
        t.metrics["gantry"] = gantry_details(p)
        t.note(gantry_description(t.metrics["gantry"]))
    source = "用户指定" if t.options.target_brand else "根据机器人型号选择默认品牌"
    plan = t.context.plan
    t.metrics["profile"] = plan.profile
    t.note(f"{source} {brand}。{plan.code('sequence')} 完成后并发执行 {plan.code('assign')} 和 "
           f"{plan.code('recommend')}，汇合后才允许规划。")
    t.step.summary = f"{kind}，{len(p.robots)} 台机器人，后处理 {brand}"


def _contact(p, g):
    surface = bearing_surface(p)
    holder = surface.holder_fixture
    if not holder:
        return dict(table=None, seating_error_mm=None, holds_verified=None, fits_table=None)
    bounds = {part.id: g[part.id].world_mesh(part).bounds for part in p.parts}
    a, b = surface.bounds_xy
    slab = np.array([[*a, surface.top_z], [*b, surface.top_z]])
    seated = {key for key, box in bounds.items() if rests_on_surface(box, slab)}
    error = min((v[0, 2]-surface.top_z for v in bounds.values()), default=None)
    fits = all(np.all(box[0, :2] >= slab[0, :2]-1e-5) and np.all(box[1, :2] <= slab[1, :2]+1e-5)
               for box in bounds.values())
    return dict(table=holder.name, top_z_mm=surface.top_z, seating_error_mm=error,
                holds_verified=bool(seated) and seated == set(holder.holds) and abs(error) < 1e-5,
                fits_table=bool(bounds) and fits)


def load_cad(part, geometry):
    """Resolve supplied geometry, or read this part's embedded CAD bytes in the worker."""
    if part.id not in geometry:
        geometry[part.id] = read_geometry(part)
    return geometry[part.id]


def analyze(t):
    p, g = t.project, t.geometry
    for part in p.parts:
        t.call(load_cad, part, g, params={"part": part.name, "source": "已载入" if part.id in g else "read_geometry"},
               describe=lambda geo: {"triangles": len(geo.mesh.faces)})
    if not p.parts:
        if not p.welds:
            raise ValueError("工程没有工件或焊缝")
        t.warn("缺少工件网格，只能核验已建模的环境及焊缝")
    if t.options.auto_lay_flat:
        if p.setups or any(not v.carries_robot for v in p.positioners):
            raise ValueError("已有工步或工件变位机，请先核对装夹，不能自动重定位")
        fit = t.call(auto_lay_flat_on_table, p, g, describe=lambda r: {"tilt_deg": r.tilt_corrected_deg})
        t.metrics["shift_mm"] = list(fit.shift_mm)
    rows = []
    for part in p.parts:
        geo = g[part.id]
        mesh = t.call(geo.world_mesh, part, params={"part": part.name},
                      describe=lambda m: {"bounds_mm": m.bounds.tolist()})
        count = len(geo.solids) if geo.solids else len(mesh.split(only_watertight=True, repair=False))
        rows.append(dict(id=part.id, name=part.name, bounds_mm=mesh.bounds.tolist(), solids=count,
                         solid_source="CAD 实体" if geo.solids else "闭合网格分量",
                         watertight=bool(mesh.is_watertight), triangles=len(mesh.faces)))
        if not mesh.is_watertight:
            t.warn(f"{part.name} 非水密，内部包含关系须复核")
    bounds = np.array([r["bounds_mm"] for r in rows])
    box = [bounds[:, 0].min(0).tolist(), bounds[:, 1].max(0).tolist()] if rows else None
    contact = t.call(_contact, p, g, describe=dict)
    t.metrics.update(parts=rows, bounds_mm=box, solid_count=sum(r["solids"] for r in rows),
                     watertight=all(r["watertight"] for r in rows) if rows else None, **contact)
    if contact["holds_verified"] is False and rows:
        t.warn("承载面贴合或 holds 复核未通过")
        if t.options.auto_lay_flat:
            raise ValueError("自动装夹未通过承载面复核")
    if contact["fits_table"] is False and rows:
        t.warn("工件投影超出台面范围")
    t.note("按实际装夹矩阵测量全部工件，含隐藏障碍。未配置标准承载台时不推定贴台。")
    t.step.summary = f"{len(rows)} 个工件，{t.metrics['solid_count']} 个实体或闭合分量"


def identify(t):
    p, g = t.project, t.geometry
    detect = t.options.redetect or not p.welds
    if detect:
        if p.setups or any(s.positioner_targets for pg in p.programs for s in pg.segments):
            raise ValueError("重新识缝将使已保存工步或分缝外轴失效，请先复核")
        if len(p.parts) == 1:
            part, = p.parts
            p.welds = t.call(detect_fillets, g[part.id], part, cell=p.cell, describe=len)
        else:
            p.welds = t.call(detect_assembly_seams, p.parts, g, cell=p.cell, describe=len)
        p.programs.clear()
    if not p.welds or len({w.id for w in p.welds}) != len(p.welds):
        raise ValueError("未检测到焊缝或焊缝编号重复")
    labels = t.call(classify_project_welds, p, g, describe=len)
    counts = Counter(v.position_code for v in labels.values())
    t.metrics["candidates"] = [
        dict(weld_id=w.id, name=w.name, position=labels[w.id].position_code,
             end_wrap=bool(labels[w.id].end_wrap), length_mm=w.length, enabled=w.enabled,
             work_angle_deg=w.work_angle_deg, travel_angle_deg=w.travel_angle_deg,
             groove_angle_deg=w.points[len(w.points)//2].groove_angle_deg if w.points else None)
        for w in p.welds]
    t.metrics.update(weld_count=len(p.welds), detected=detect, enabled=sum(w.enabled for w in p.welds),
                     positions={code: counts[code] for code in ("PB/2F", "PF/3F", "PC/2G", "PD/4F")},
                     end_wrap_count=sum(int(v.end_wrap) for v in labels.values()),
                     total_length_mm=sum(w.length for w in p.welds),
                     by_weld={key: v.position_code for key, v in labels.items()})
    t.note("从装配几何重新识别接头。" if detect else "保留已有焊缝的方向、启用集及关联部件。")
    t.step.summary = f"{len(p.welds)} 条焊缝，总长 {t.metrics['total_length_mm']:.2f} mm"


def register(t):
    cloud, key = t.options.scan_points, t.options.scan_part_id
    if cloud is None:
        t.step.status = StepStatus.SKIPPED
        t.metrics["translation_mm"] = [0., 0., 0.]
        t.step.summary = "未提供外部点云，按标称零偏移跳过"
        t.note(t.step.summary)
        return
    p = t.project
    parts = [part for part in p.parts if key is None or part.id == key]
    if len(parts) != 1:
        raise ValueError("请明确扫描点云对应的唯一 CAD 部件")
    part, = parts
    if isinstance(cloud, (str, Path)):
        cloud = t.call(load_point_cloud, cloud, describe=len)
    fit = t.call(solve_icp_correction, part, t.geometry[part.id], cloud,
                 params={"part": part.name, "points": len(cloud)}, describe=lambda x: x.converged)
    m = np.reshape(fit.result.offset_matrix, (4, 4))
    t.metrics.update(rmse_mm=fit.rms_mm, fitness=fit.inlier_ratio, iterations=fit.iterations,
                     converged=fit.converged, offset_matrix=m.tolist(), translation_mm=m[:3, 3].tolist())
    if not fit.converged or fit.result.confidence <= 0:
        raise ValueError("ICP 未收敛，禁止使用该偏移")
    corrected = t.call(apply_correction, p, fit.result, part_ids=[part.id], describe=lambda x: len(x.parts))
    if corrected.active_setup_id:
        active = require_setup_scope(corrected)
        active.part_matrices.update({v.id: v.matrix for v in corrected.parts})
    t.context.project = corrected
    t.metrics["contact_after"] = _contact(corrected, t.geometry)
    if t.metrics["contact_after"]["holds_verified"] is False:
        t.warn("配准后贴台关系已变化，请复核")
    t.note("只对扫描件和共用接头的关联部件施加一次刚体变换，夹具不随动。")
    t.step.summary = f"ICP 均方根误差 {fit.rms_mm:.6g} mm，内点率 {fit.inlier_ratio:.1%}"


def _fixed_coverage(p, chain):
    e = compute_reach_envelope(chain, bearing_surface(p).top_z)
    covered = {}
    for w in p.welds:
        if w.enabled:
            distances = np.linalg.norm(np.array([pt.xyz for pt in w.points])-e.shoulder_world_mm, axis=1)
            covered[w.id] = float(np.mean(distances <= chain.reach_mm))
    return covered


def _saved_axes(p):
    targets = {}
    for program in p.programs:
        for seg in program.segments:
            if seg.positioner_targets:
                if (seg.phase != "weld"
                        or targets.setdefault(seg.weld_id, seg.positioner_targets) != seg.positioner_targets):
                    raise ValueError("已保存的分缝变位机角度冲突")
    return targets


def sequence(t):
    p, g, kin = t.project, t.geometry, t.context.chains[0]
    mode = t.options.setup_mode
    if mode not in ("keep", "auto", "yaw180", "flip"):
        raise ValueError("未知工步策略")
    if any(w.enabled and w.needs_recompute for w in p.welds):
        raise ValueError("启用焊缝已失效，请重新识缝")
    selected = {w.id for w in p.welds if w.enabled}
    labels = t.call(classify_project_welds, p, g, describe=len)
    t.metrics["by_weld"] = {k: v.position_code for k, v in labels.items()}
    split = None
    if p.setups:
        if not t.call(require_setup_scope, p, describe=lambda x: x.id if x else None):
            raise ValueError("请先激活装夹工步")
        t.note("保留已有工步和启用范围，其他装夹须另行复验。")
    elif t.options.execution_mode == "gates":
        t.note("保留人工确认的当前装夹与逐缝方向，不自动拆分或替换已批准的范围。")
    elif mode == "keep" or _saved_axes(p):
        t.note("按指定范围或已保存的分缝转角保留当前装夹。")
    else:
        possible = (len(p.robots) == 1 and not any(not a.carries_robot for a in p.positioners)
                    and p.parts and bearing_surface(p).holder_fixture is not None)
        if mode == "yaw180" or (mode == "auto" and possible):
            if p.positioners:
                rates = t.call(assess_gantry_reach, p, g, kin,
                               describe=lambda r: r["coverage_pct"])["welds"]
            else:
                rates = t.call(_fixed_coverage, p, kin, describe=dict)
            if mode == "yaw180" or any(v < 1 for v in rates.values()):
                yaw = t.call(auto_split_yaw180_setups, p, g, kin, details=True, describe=lambda r: r.summary)
                if mode == "yaw180" or selected.intersection(yaw.setups[1].weld_ids):
                    split = yaw.setups
                    t.metrics.update(uncovered=yaw.uncovered, seating_errors_mm=list(yaw.seating_errors_mm))
                    t.note(yaw.summary)
        if split is None and (mode == "flip" or
                              any(labels[key].position_code == "PD/4F" for key in selected)):
            split = t.call(auto_split_double_sided_setups, p, g, describe=len)
            t.note("按仰焊与正面焊位分组。翻身后须重新装夹和扫描。")
        if split:
            first = next((s for s in split if s.id != "YAW_PENDING" and selected.intersection(s.weld_ids)), None)
            if not first:
                raise ValueError("没有在工步包络内的启用焊缝")
            p.setups = split
            t.call(activate_setup, p, first.id, params={"setup_id": first.id}, describe=lambda s: s.name)
            for w in p.welds:
                w.enabled = w.enabled and w.id in selected
        else:
            t.note("未发现需要翻身或可通过水平调头补充的焊缝，保留单工步。")
    seq = t.call(order_welds, p.welds, strategy=t.options.order_strategy, allow_flip=False,
                 params={"strategy": t.options.order_strategy, "allow_flip": False}, describe=lambda s: s.summary_zh)
    if not seq.enabled_count:
        raise ValueError("当前工步没有启用焊缝")
    # Preserve approved directions, saved Home settings and per-seam rotary targets.
    p.welds[:] = seq.ordered_welds
    t.metrics.update(active_setup_id=p.active_setup_id, setups=[dict(id=s.id, name=s.name, count=len(s.weld_ids),
                                                                     note=s.flip_note) for s in p.setups],
                     order=[w.id for w in p.welds if w.enabled], strategy=seq.strategy,
                     before_travel_mm=seq.before_travel_mm, after_travel_mm=seq.after_travel_mm,
                     before_spacing_mm=seq.before_min_spacing_mm, after_spacing_mm=seq.after_min_spacing_mm,
                     before_mean_spacing_mm=seq.before_mean_spacing_mm, after_mean_spacing_mm=seq.after_mean_spacing_mm)
    t.step.summary = seq.summary_zh


def assign(t):
    p, chains = t.project, t.context.chains
    enabled = [w for w in p.welds if w.enabled]
    if len(chains) == 2:
        a = t.call(assign_dual_welds, p, chains, strategy=t.options.dual_strategy, geometry=t.geometry,
                   params={"strategy": t.options.dual_strategy}, describe=lambda r: r.summary_zh)
        t.metrics.update(assignments=a.assignments, arm_counts={k: len(v) for k, v in a.arm_weld_ids.items()},
                         estimated_times_s=a.estimated_times_s, balance_ratio=a.balance_ratio,
                         unassigned=list(a.unassigned_weld_ids))
        t.step.warnings.extend(a.warnings)
        t.note("分配基于匹配前的工艺估时，轨迹规划按实际绑定的道次重算，保留用户指定归属。")
        t.step.summary = a.summary_zh
        return a.assignments
    k, = chains
    if any(a.carries_robot == k.model.id for a in p.positioners):
        result = t.call(assess_gantry_reach, p, t.geometry, k, describe=lambda r: r["coverage_pct"])
        rates = result["welds"]
        targets = t.call(compute_gantry_stationing, p, enabled, k, describe=len)
        t.metrics.update(stations_mm=dict(zip((w.id for w in enabled), targets, strict=True)),
                         travel_mm=result["travel_mm"])
    else:
        rates = t.call(_fixed_coverage, p, k, describe=dict)
    count = sum(v == 1. for v in rates.values())
    route = {w.id: k.model.id for w in enabled}
    t.metrics.update(assignments=route, coverage=rates, covered_welds=count,
                     coverage_pct=100.*count/len(enabled))
    t.note("末端工作点包络仅用于筛选，长缝跟随、焊枪偏置与可达性以逐站整机结果为准。")
    if count < len(enabled):
        t.warn("存在包络外焊缝，保留全部启用项进行整机复验")
    t.step.summary = f"单臂几何包络覆盖 {count}/{len(enabled)} 条"
    return route


def recommend(t):
    library = t.call(load_builtin_process_library, describe=lambda lib: len(lib.entries))
    thickness = t.options.default_thickness_mm
    matches = t.call(preview_process_matches, t.project, t.geometry, library, default_thickness_mm=thickness,
                     params={"default_thickness_mm": thickness}, describe=len)
    data = {}
    t.metrics.update(eta=.8, by_weld=data)
    for row in matches:
        e = row.entry
        if not e:
            raise ValueError(f"{row.weld_name} 匹配失败，{row.reason}")
        if row.thickness_source == DEFAULTED:
            t.warn(f"{row.weld_name} 使用默认回退板厚 {row.thickness_mm:g} mm")
        data[row.weld_id] = dict(position=row.position, process_type=e.process_type,
                                 process_name=e.name, current_a=e.current_a,
                                 voltage_v=e.voltage_v, travel_speed_mm_s=e.travel_speed_mm_s,
                                 wire_diameter_mm=e.wire_diameter_mm, leg_size_mm=e.leg_size_mm,
                                 pass_count=row.pass_count, passes=[asdict(x) for x in e.passes],
                                 thickness_source=row.thickness_source, thickness_mm=row.thickness_mm,
                                 thickness_reason=row.estimate.reason, estimated_time_s=row.estimated_time_s,
                                 heat_input_kj_mm=.8*e.voltage_v*e.current_a/(1000*e.travel_speed_mm_s))
        for spec in data[row.weld_id]["passes"]:
            speed = spec["speed_mm_s"] or e.travel_speed_mm_s
            amps = spec["current_a"] or e.current_a
            volts = spec["voltage_v"] or e.voltage_v
            spec["heat_input_kj_mm"] = .8*volts*amps/(1000*speed)
    t.note("按条目名义焊速估算线能量 Q = η·U·I / (1000·v)，η = 0.8，单位 kJ/mm。各道实际速度见道次表。")
    t.step.summary = f"匹配 {len(matches)} 条焊缝，共 {sum(r.pass_count for r in matches)} 道"
    return matches


def merge_preparation(t, proposal):
    """Only called by the scheduler after both worker futures are complete."""
    if t.step.code == t.context.plan.code("assign"):
        t.context.assignment = dict(proposal)
    else:
        applied = t.call(apply_process_matches, t.project, proposal,
                         selected_weld_ids=[w.id for w in t.project.welds if w.enabled],
                         describe=lambda a: {"bindings": a.bindings, "passes": a.total_passes})
        for key, name in applied.bindings.items():
            t.metrics["by_weld"][key]["process_name"] = name
        t.metrics.update(total_passes=applied.total_passes, estimated_time_s=applied.estimated_time_s)
        t.context.preparation = t.metrics["by_weld"]


def _single(t, welds):
    p, kin = t.project, t.context.chains[0]
    model, = p.robots
    old = next((pg for pg in p.programs if pg.robot_id == model.id), None)
    program = make_program(p, model, welds,
                           home_joints=old.home_joints if old else model.joint_zeros or (0.,)*kin.dof,
                           return_home=bool(old and old.segments and old.segments[-1].phase == "park"))
    targets = _saved_axes(p)
    for seg in program.segments:
        if seg.phase == "weld":
            seg.positioner_targets = targets.get(seg.weld_id, {}).copy()
    p.programs = [program]
    s = t.call(plan_program, p, model, kin, welds, program=program, use_rrt=True,
               joint_limits=t.options.joint_limits, positioner_joints=t.options.positioner_joints,
               cancel_check=t.cancelled, progress_cb=t.progress,
               params={"use_rrt": True, "welds": len(welds)}, describe=lambda x: x.status)
    if not fully_clear(s) and t.options.auto_heal:
        t.metrics["before_heal"] = dict(status=s.status, codes=s.report.code_counts)
        heal = t.call(auto_heal_plan, p, model, kin, welds, solved=s, geometry=t.geometry,
                      joint_limits=t.options.joint_limits, positioner_joints=t.options.positioner_joints,
                      cancel_check=t.cancelled, progress_cb=lambda msg, n, total: t.progress(n, total, msg),
                      describe=lambda h: h.summary_zh)
        t.note(heal.summary_zh)
        if heal.healed and fully_clear(heal.solved) and heal.candidate_project:
            candidate = heal.candidate_project
            if (t.options.execution_mode == "gates" and
                    [(w.id, w.enabled, w.points, w.settings) for w in candidate.welds] !=
                    [(w.id, w.enabled, w.points, w.settings) for w in p.welds]):
                t.warn("自愈方案改变已确认的路径或绑定，未自动采纳")
            elif (candidate.fixtures != p.fixtures or candidate.positioners != p.positioners
                    or candidate.parts != p.parts or candidate.robots != p.robots):
                t.warn("自愈建议改变实体安装或夹具，未自动采纳，须重新确认工作站")
            else:
                t.context.project, s = candidate, heal.solved
                t.warn("自愈后的枪姿或行走方向须人工确认")
    return s


def _axis_summary(frames, project):
    axes = {}
    for pos in project.positioners:
        values = [f.positioner_joints[pos.id] for f in frames if pos.id in f.positioner_joints]
        if values:
            axes[pos.id] = [
                dict(unit="mm" if a.kind == "prismatic" else "deg", start=column[0], end=column[-1],
                     minimum=min(column), maximum=max(column))
                for a, column in zip(pos.axes, zip(*values), strict=True)]
    return axes


def solve(t):
    p, chains = t.project, t.context.chains
    enabled = [w for w in p.welds if w.enabled]
    dual = len(chains) == 2
    t.metrics["enabled_ids"] = [w.id for w in enabled]
    t.note(f"按 {len(enabled)} 条启用焊缝逐站检查碰撞、限位、跳变与奇异点。仅全检通过方可导出。")
    if dual:
        if _saved_axes(p):
            raise ValueError("双臂联合规划不支持分缝变位机角度，禁止忽略已保存的转角")
        s = t.call(plan_dual_program, p, chains, welds=enabled, geometry=t.geometry,
                   positioner_joints=t.options.positioner_joints,
                   joint_limits={p.robots[0].id: t.options.joint_limits} if t.options.joint_limits else None,
                   strategy=t.options.dual_strategy, use_rrt=True, cancel_check=t.cancelled,
                   progress_cb=t.progress, params={"strategy": t.options.dual_strategy, "use_rrt": True},
                   describe=lambda x: x.status)
        arms, codes = s.arm_trajectories, s.code_counts
        clear = (s.status == "CLEAR" and not s.conflicts and not codes and s.matches_verification()
                 and s.matches_source(p) and all(fully_clear(a) for a in arms.values()))
        t.metrics.update(joint_samples=len(s.sample_times_s), min_dual_clearance_mm=s.min_clearance_mm,
                         min_saddle_gap_mm=s.observed_min_saddle_gap_mm, required_gap_mm=s.min_saddle_gap_mm,
                         barriers=len(s.sync_barriers), resolution_log=list(s.resolution_log),
                         assignments=s.assignment.assignments, balance_ratio=s.assignment.balance_ratio,
                         joint_conflicts=len(s.conflicts))
        t.metrics["arm_interferences"] = sum(c.code == PE_ARM_INTERFERENCE for c in s.conflicts)
        changes = [w.id for w in enabled if s.assignment.assignments.get(w.id) != t.context.assignment.get(w.id)]
        t.metrics["reassigned_ids"] = changes
        t.metrics["saddle_violations"] = sum(c.code == PE_SADDLE_GAP for c in s.conflicts)
        if changes:
            t.warn(f"联合复验重新分配 {len(changes)} 条焊缝，血缘按最终执行臂记录")
        t.note("双臂净距为联合采样下包围盒距离下界，滑鞍距为实测中心距。")
    else:
        s = _single(t, enabled)
        p = t.context.project
        arms, codes = {p.robots[0].id: s}, s.report.code_counts
        clear = fully_clear(s) and s.matches_source(p, p.robots[0])
        t.metrics.update(rrt_transitions=list(s.transitions_rrt), assignments=t.context.assignment)
    by_weld = {}
    for rid, arm in arms.items():
        grouped = {}
        for frame, sample in zip(arm.frames, arm.report.samples, strict=True):
            if frame.weld_id:
                row = grouped.setdefault(frame.weld_id, [[], 0])
                if frame.phase == "weld":
                    row[0].append(frame)
                row[1] += len(sample.hits)
        for key, (frames, hits) in grouped.items():
            if dual:
                hits += sum(c.code == PE_ARM_INTERFERENCE and key in c.weld_ids.values() for c in s.conflicts)
            by_weld[key] = dict(robot_id=rid, collision_count=hits, weld_stations=len(frames),
                                external_axis_summary=_axis_summary(frames, p))
    stations = sum(len(a.frames) for a in arms.values())
    contacts = sum(len(sample.hits) for a in arms.values() for sample in a.report.samples)
    t.metrics.update(plan_status=s.status, station_count=stations, duration_s=s.duration_s,
                     code_counts=codes, by_weld=by_weld, collision_count=contacts+t.metrics.get("arm_interferences", 0),
                     conflict_stations=sum(len(a.report.conflicts) for a in arms.values()),
                     arm_stations={rid: len(a.frames) for rid, a in arms.items()})
    t.note("碰撞次数按各臂逐站接触对及联合互碰计数，滑鞍间距违规单列。转场和 Home 同样参与否决。")
    t.step.summary = f"{s.status}，{stations} 站，节拍 {s.duration_s:.3f} s"
    t.context.diagnostic_trajectory = s
    t.call(require_verified_scope, clear, s.status, codes, by_weld, enabled)
    t.context.solved = s


def require_verified_scope(clear, status, codes, by_weld, enabled):
    if not clear or {k for k, row in by_weld.items() if row["weld_stations"]} != {w.id for w in enabled}:
        raise WeldError("ERR_EXPORT_UNSAFE", f"整机未通过完整复验，禁止导出。{status} {codes}")


def publish(t):
    p, s, brand = t.project, t.context.solved, t.context.plan.target_brand
    if not s or s.status != "CLEAR":
        raise WeldError("ERR_EXPORT_UNSAFE", "缺少已通过全检的轨迹")
    dual = len(p.robots) == 2
    program_fn, report_fn = (export_dual_program, export_dual_report) if dual else (export_program, export_report)
    output = t.call(program_fn, brand, p, s, params={"brand": brand}, describe=lambda r: [f.filename for f in r.files])
    reports = [t.call(report_fn, p, s, fmt=fmt, params={"format": fmt}, describe=lambda r: r.filename)
               for fmt in ("json", "md", "csv")]
    if any(r.metadata.get("unsafe") is not False for r in [output, *reports]):
        raise WeldError("ERR_EXPORT_UNSAFE", "不能发布草稿或未通过复验的文件")
    per_arm = output.arm_results if dual else {p.robots[0].id: output}
    if set(per_arm) != {r.id for r in p.robots} or not all(a.files for a in per_arm.values()):
        raise WeldError("ERR_EXPORT_UNSAFE", "机械臂与导出文件未完整对应")
    t.metrics.update(program_count=len(output.files), report_count=len(reports), brand=brand,
                     by_robot={k: ["artifacts/"+f.filename for f in v.files] for k, v in per_arm.items()},
                     offline_notes=list(output.warnings))
    t.note("按当前工程快照通过程序及三格式报表安全门禁后，整套文件一并归档。")
    t.step.summary = f"{brand} 程序 {len(output.files)} 份，报表 {len(reports)} 份"
    return [(f.filename, f.content, "program", f.display_name) for f in output.files]+[
        (f.filename, f.content, "report", f.display_name) for f in reports]


SIMULATION_NOTES = (sim.SCAN_NOTE, sim.LASER_NOTE, sim.HEAT_NOTE, sim.BAND_NOTE)


def coarse(t):
    t.note(sim.SCAN_NOTE)
    t.metrics["disclaimer"] = sim.SCAN_NOTE
    if not t.project.parts:
        t.warn("没有工件，不生成仿真点云")
        t.step.summary = "粗扫缺少网格"
        return
    result = t.call(sim.simulate_coarse_3d_scan, sim.world_triangles(t.project, t.geometry),
                    params=dict(sigma_mm=.25, seed=1202), describe=lambda r: r["total_points"])
    t.metrics.update(result)
    t.note(result["coverage_method"]+"，不将合成测点传入 ICP。")
    t.step.summary = f"离线仿真 · {result['total_points']} 个测点，表面覆盖 {result['coverage_pct']:.1f}%"


def laser(t):
    t.note(sim.LASER_NOTE)
    t.note(f"本次启用 {sum(w.enabled for w in t.project.welds)}/{len(t.project.welds)} 条焊缝。")
    t.note("截取真实三角面与焊缝法平面的交线，含 15% 模拟离群点。双线 RANSAC 后用内点正交最小二乘精修。")
    rows = {}
    t.metrics.update(disclaimer=sim.LASER_NOTE, by_weld=rows)
    welds = [w for w in t.project.welds if w.enabled]
    meshes = {p.id: t.geometry[p.id].world_mesh(p).triangles for p in t.project.parts}
    for i, weld in enumerate(welds):
        t.progress(i, len(welds), weld.name)
        try:
            ids = weld.part_ids or tuple(meshes)
            if not ids or not set(ids) <= meshes.keys():
                raise ValueError("缺少关联工件")
            mesh = np.concatenate([meshes[k] for k in ids])
            seed = 1205+i
            rows[weld.id] = t.call(sim.simulate_laser_groove_ransac, weld, mesh, seed=seed,
                                   params=dict(weld=weld.name, seed=seed, outlier_ratio=.15),
                                   describe=lambda r: {k: round(r[k], 4) for k in
                                                       ("groove_angle_deg", "root_error_mm", "inlier_ratio_pct")})
        except ValueError as exc:
            t.warn(f"{weld.name} · {exc}")
            rows[weld.id] = dict(weld_name=weld.name, error=str(exc), disclaimer=sim.LASER_NOTE)
    n = sum("error" not in v for v in rows.values())
    t.metrics.update(reconstructed=n, requested=len(welds))
    t.step.summary = f"离线仿真 · RANSAC 拟合 {n}/{len(welds)} 条"


def thermal(t):
    t.note(sim.HEAT_NOTE)
    t.note(sim.BAND_NOTE)
    rows = {}
    t.metrics.update(disclaimer=sim.HEAT_NOTE, reference_note=sim.BAND_NOTE, eta=.8, by_weld=rows)
    processes = {p.name: p for p in t.project.settings if p.kind == "weld_process"}
    for weld in t.project.welds:
        if not weld.enabled:
            continue
        match = t.context.preparation[weld.id]
        process = processes[weld.settings["weld_process"]]
        if process.name != match["process_name"]:
            raise ValueError("工艺绑定已变化，不能估算")
        row = t.call(sim.simulate_thermal_penetration, process, match["thickness_mm"], match["position"],
                     process_type=match["process_type"], thickness_source=match["thickness_source"],
                     params=dict(weld=weld.name, process=process.name, thickness_mm=match["thickness_mm"]),
                     describe=lambda r: r["status"])
        rows[weld.id] = dict(row, weld_name=weld.name)
        if row["risks"]:
            t.warn(f"{weld.name} · {row['status']}，{'、'.join(row['risks'])}")
    alerts = sum(bool(v["risks"]) for v in rows.values())
    t.metrics["alert_count"] = alerts
    if rows:
        t.note(next(iter(rows.values()))["formula"])
    t.step.summary = f"离线经验估算 · {len(rows)} 条，热输入告警 {alerts} 条"


HANDLERS = dict(zip((s.id for s in SPECS), (
    supervise, analyze, identify, register, sequence, assign, recommend, solve, publish,
), strict=True))


_BY_KEY = dict(zip(CORE_KEYS, HANDLERS.values(), strict=True), coarse=coarse, laser=laser, thermal=thermal)
FULL_HANDLERS = {s.id: _BY_KEY[key] for s, key in zip(FULL_SPECS, FULL_KEYS, strict=True)}


def _simulation(run, key):
    laser_row = run.node("laser").metrics.get("by_weld", {}).get(key, {})
    heat = run.node("thermal").metrics.get("by_weld", {}).get(key, {})
    data = {k: laser_row[k] for k in ("groove_angle_deg", "root_error_mm", "inlier_ratio_pct", "error")
            if k in laser_row}
    data.update(disclaimers=list(SIMULATION_NOTES[:3]), coverage_pct=run.node("coarse").metrics.get("coverage_pct"))
    if heat:
        data.update(thermal_status=heat["status"], risks=heat["risks"], passes=heat["passes"],
                    heat_input_kj_mm=heat["heat_input_kj_mm"], penetration_mm=heat["penetration_mm"],
                    penetration_ratio=heat["penetration_ratio"], thickness_mm=heat["thickness_mm"])
    return data


def lineage(project, run):
    """Use only archived measurements. Unscanned welds never receive invented zero collisions."""
    steps = run.steps
    plan = run.node("solve").metrics
    last = run.node("publish")
    exported = last.metrics.get("by_robot", {}) if last.status == StepStatus.COMPLETED else {}
    owners = {key: setup.id for setup in project.setups for key in setup.weld_ids}
    refs = {s.code: step_path(s) for s in steps.values()}
    local_warnings = {run.plan.code("recommend")}
    if run.profile == "full_12":
        local_warnings.update((run.plan.code("laser"), run.plan.code("thermal")))
    rows = []
    for w in project.welds:
        key = w.id
        pose = run.node("sequence").metrics.get("by_weld", run.node("identify").metrics.get("by_weld", {})).get(key)
        prep = run.node("recommend").metrics
        match = prep.get("by_weld", {}).get(key, {}) if prep.get("merged") else {}
        record = plan.get("by_weld", {}).get(key, {})
        route = run.node("assign").metrics
        assignments = route.get("assignments", {}) if route.get("merged") else {}
        robot = record.get("robot_id", assignments.get(key, w.robot_id))
        row = WeldLineage(key, w.name, setup_id=owners.get(key), position=match.get("position", pose),
                          length_mm=w.length, robot_id=robot, step_refs=refs.copy())
        for attr in ("process_name", "current_a", "voltage_v", "travel_speed_mm_s",
                     "heat_input_kj_mm", "pass_count", "thickness_source"):
            setattr(row, attr, match.get(attr))
        for review in run.reviews:
            if review["gate"] == "weld_review":
                row.reviews.append(dict(gate=review["gate"], at=review["at"],
                                        enabled=key in review["enabled_weld_ids"],
                                        flipped=key in review["flipped_weld_ids"]))
            elif key in review["approved_ids"]:
                row.reviews.append(dict(gate=review["gate"], at=review["at"],
                                        change=review["changes"].get(key)))
        reasons = row.verdict_reasons
        if run.profile == "full_12":
            row.simulation = data = _simulation(run, key)
            if w.enabled and row.groove_angle_deg is None:
                reasons.append(data.get("error", "缺少仿真截面，需复核"))
            if data.get("risks"):
                reasons.append(data["thermal_status"]+" · "+"、".join(data["risks"]))
        if record:
            row.plan_status = plan["plan_status"]
            row.collision_count = record["collision_count"]
            row.min_dual_clearance_mm = plan.get("min_dual_clearance_mm")
            row.external_axis_summary = record["external_axis_summary"]
            row.exported_files = exported.get(robot, []).copy()
        if row.setup_id == "YAW_PENDING":
            row.verdict = "异常"
            reasons.append(run.node("sequence").metrics.get("uncovered", {}).get(key, "双侧均超包络"))
        elif not w.enabled:
            reasons.append("未激活工步或已禁用，未参与本次规划")
        elif run.status == StepStatus.CANCELLED:
            reasons.append("工单取消，未发布程序")
        elif not row.exported_files or row.plan_status != "CLEAR":
            row.verdict = "异常"
            reasons.extend(s.error for s in steps.values() if s.error and s.status == StepStatus.FAILED)
            reasons.append(last.error or "未通过完整安全门禁")
        else:
            if steps["03"].status == StepStatus.SKIPPED:
                reasons.append(steps["03"].summary)
            if row.thickness_source == DEFAULTED:
                reasons.append("默认回退板厚须人工确认")
            for step in steps.values():
                if step.code not in local_warnings:
                    reasons.extend(step.warnings)
            if not reasons:
                row.verdict = "放行"
                reasons.append("几何板厚估算、配准及整机复验通过，已生成离线程序")
        rows.append(row)
    return rows
