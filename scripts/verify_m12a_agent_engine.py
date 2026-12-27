"""Reproducible headless runs using the bundled demo and the two local KR70 stations."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import get_ident

import numpy as np
import trimesh

from weldstudio import EXAMPLES
from weldstudio.agents import WorkflowOptions, load_run, run_workflow
from weldstudio.cad.importer import read_geometry
from weldstudio.core.models import Fixture, Project, Workpiece, WeldPoint, WeldSeam, uid
from weldstudio.core.project_io import load_project
from weldstudio.core.standard_scenes import build_standard_scene
from weldstudio.correction.icp import sample_cad_point_cloud
from weldstudio.robot import load_robot
from weldstudio.robot.layout import place_dual_gantry_workcell
from weldstudio.robot.mount import torch_mount


def demo(*, obstacle=False, scan=False):
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    part, = p.parts
    g = {part.id: read_geometry(part)}
    if obstacle:
        m = np.eye(4)
        m[:3, 3] = (0., -38., 37.)
        p.fixtures.append(Fixture("焊中挡块", (), dict(kind="box", size_mm=[48.]*3), tuple(m.flat)))
    cloud = None
    if scan:
        offset = np.eye(4)
        offset[0, 3] = .3
        cloud = sample_cad_point_cloud(part, g[part.id], true_offset_matrix=tuple(offset.flat))
    return p, g, cloud


def beam(length, height, rib, centers, side, work):
    base = trimesh.creation.box((length, 160., height)).apply_translation((0., 0., height/2))
    web = trimesh.creation.box((length-100., rib, 75.)).apply_translation((0., 0., height+37.5))
    plate = Workpiece("合成 T 型加筋梁", "stl", trimesh.util.concatenate((base, web)).export(file_type="stl"))
    g = {plate.id: read_geometry(plate)}
    p = Project(parts=[plate])
    for i, center in enumerate(centers, 1):
        pts = [WeldPoint((center+x, side*rib/2, height), (1., 0., 0.)) for x in (-30., 30.)]
        normal = tuple(np.array((0., side, 1.))/np.sqrt(2.))
        p.welds.append(WeldSeam(f"W{i:03}", pts, normal, work_angle_deg=work, part_id=plate.id))
    return p, g


def dual(half_spacing=405.):
    p, g = beam(1000., 80., 8., (-half_spacing, half_spacing), -1., 70.)
    template = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    arm, = template.robots
    p.robots, p.assets = [arm, replace(arm, id=uid())], template.assets
    p.cell.stickout_clearance_mm = 28.
    p.cell.tcp_matrix = torch_mount(p.cell)
    chains = [load_robot(r, p.assets) for r in p.robots]
    place_dual_gantry_workcell(p, g, chains, table_preset="table_adaptive", gantry_lateral_mm=-264.)
    return p, g, None


def zhongke(large):
    p, g = beam(1200., 90., 8., (360.,), 1., 45.)
    cell = build_standard_scene("zhongke_v1_large" if large else "zhongke_v1", p, g,
                                robot_source="zhongke_kr70_r2100")
    return cell["project"], g, None


def check_case(base, label, scene, *, brand=None, expected_kind, expected_programs, reject_code=None):
    project, geometry, scan = scene
    options = WorkflowOptions(scan_points=scan, target_brand=brand)
    events = []
    run = run_workflow(project, geometry, options=options, base_dir=base,
                       on_event=lambda event: events.append(event["type"]))
    folder = base/run.run_id
    if run != load_run(folder, base):
        raise RuntimeError(f"{label} 归档复读不一致")
    steps = run.steps
    assert events[0] == "run_started" and events[-1] == "run_finished"
    assert run.workstation_kind == expected_kind
    assert run.target_brand == (brand or ("kuka_krl" if expected_kind.startswith("zhongke") else "fanuc_ls"))
    if scan is None:
        assert steps["03"].status == "skipped" and "rmse_mm" not in steps["03"].metrics
    else:
        reg = steps["03"].metrics
        assert reg["converged"] and reg["fitness"] > .99 and reg["rmse_mm"] < .001
        np.testing.assert_allclose(reg["translation_mm"], [.3, 0., 0.], atol=.001)
    prep = [steps[key].metrics for key in ("05", "06")]
    assert all(v.get("merged") and v["merge_thread"] == get_ident() for v in prep)
    workers = [v["worker_thread"] for v in prep]
    assert len(set(workers)) == 2 and get_ident() not in workers
    assert run.summary["parallel_overlap_ms"] > 0
    parallel = dict(group="plan_prep", workers=workers, merge_thread=get_ident(), merged_in_order=["05", "06"],
                    worker_overlap_ms=run.summary["parallel_overlap_ms"],
                    post_barrier_overlap_ms=run.summary["post_barrier_overlap_ms"])
    plan = steps["07"].metrics
    files = [a for a in steps["08"].outputs if a.kind in ("program", "report")]
    programs = [a for a in files if a.kind == "program"]
    for f in files:
        data = (folder/f.path).read_bytes()
        assert data and len(data) == f.size_bytes and sha256(data).hexdigest() == f.sha256
    assert run.summary["program_count"] == len(programs) == expected_programs
    assert len(run.lineage) == len(project.welds)
    if reject_code:
        assert run.status == "failed" and steps["07"].status == "failed" and steps["08"].status == "blocked"
        assert plan["code_counts"][reject_code] > 0 and not files
        assert all(w.verdict == "异常" and not w.exported_files for w in run.lineage)
        assert not any(f.suffix != ".json" for f in (folder/"artifacts").iterdir())
    else:
        assert run.status == "completed" and plan["plan_status"] == "CLEAR" and plan["collision_count"] == 0
        assert {Path(f.path).suffix for f in files if f.kind == "report"} == {".md", ".csv", ".json"}
        assert {f.path for f in programs} == {path for w in run.lineage for path in w.exported_files}
        assert all(w.verdict == ("放行" if scan is not None else "复检") for w in run.lineage)
        if run.target_brand == "kuka_krl":
            assert all({Path(f).suffix for f in w.exported_files} == {".src", ".dat"} for w in run.lineage)
    if expected_kind == "dual_gantry_inverted":
        assert list(prep[0]["arm_counts"].values()) == [1, 1]
        assert (plan["min_saddle_gap_mm"] < plan["required_gap_mm"]) == bool(reject_code)
    print(label, run.run_id, run.summary, flush=True)
    return dict(case=label, run_id=run.run_id, workstation_kind=run.workstation_kind, target_brand=run.target_brand,
                status=run.status.value, summary=run.summary, parallel=parallel,
                steps={k: dict(status=s.status.value, timing=s.timing.to_dict(), summary=s.summary,
                               warnings=s.warnings, error=s.error) for k, s in steps.items()},
                part_analysis=steps["01"].metrics, welds=steps["02"].metrics, icp=steps["03"].metrics,
                assignments=prep[0], processes=prep[1], plan=plan, exports=[f.to_dict() for f in files],
                lineage=[w.to_dict() for w in run.lineage], safety_disclaimers=run.safety_disclaimers)


def main():
    out = Path(__file__).resolve().parents[1]/"outputs"
    base = out/"agent_runs"
    cases = [
        check_case(base, "t_nominal", demo(), expected_kind="positioner", expected_programs=1),
        check_case(base, "t_icp", demo(scan=True), expected_kind="positioner", expected_programs=1),
        check_case(base, "kr70_standard", zhongke(False), expected_kind="zhongke_v1", expected_programs=2),
        check_case(base, "kr70_large", zhongke(True), expected_kind="zhongke_v1_large", expected_programs=2),
        check_case(base, "dual_clear", dual(), expected_kind="dual_gantry_inverted",
                   brand="kuka_krl", expected_programs=4),
        check_case(base, "obstacle", demo(obstacle=True), expected_kind="positioner", expected_programs=0,
                   reject_code="PE_COLLISION"),
        check_case(base, "saddle_violation", dual(350.), expected_kind="dual_gantry_inverted",
                   brand="kuka_krl", expected_programs=0, reject_code="PE_SADDLE_GAP"),
    ]
    gui = [k for k in sys.modules if k.startswith(("PySide", "PyQt", "Qt", "vtk", "pyvista"))]
    assert not gui, gui
    doc = dict(cases=cases, run_root=str(base), gui_modules=gui,
               notes=["全部使用内置示例或合成工件，中科两档加载本机 KR70 工作站。点云为合成平移对照。",
                      "工作线程重叠含会合等待，另列会合后执行时段重叠。此项不代表加速倍率。",
                      "双臂站数是分臂站数之和，联合采样数另列。净距是采样包围盒下界，滑鞍距是中心距。",
                      "碰撞数为逐站接触对和双臂互碰次数，滑鞍违规单列，两者均可否决导出。",
                      "仅供离线验证，未进行控制器或现场工艺评定，禁止直接上机。"])
    dest = out/"mvp3_verification"/"verify_m12a_agent_engine.json"
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
