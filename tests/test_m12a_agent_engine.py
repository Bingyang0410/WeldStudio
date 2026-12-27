"""Headless M12a integration and fail-closed workflow regression tests."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from threading import Barrier, Event, get_ident

import numpy as np
import pytest
import trimesh

from scripts.verify_m12a_agent_engine import demo as t_joint, dual, zhongke
from weldstudio.agents import (
    SPECS, WorkflowControl, WorkflowOptions, WorkflowPlan, WorkflowRun, list_runs, load_run,
    plan_workflow, run_workflow, topological_order,
)
from weldstudio.agents import nodes, store
from weldstudio.cad.importer import read_geometry
from weldstudio.core.models import Project, WeldPoint, WeldSeam, WeldError, Workpiece, uid
from weldstudio.robot import load_robot
from weldstudio.robot.layout import place_gantry_inverted_workcell
from weldstudio.core.standard_scenes import has_zhongke_urdf, standard_scenes_root


def test_import_and_execution_without_gui():
    subprocess.run([sys.executable, "-c", """
import sys
from weldstudio.agents import models, engine, nodes, store
assert not any(k.startswith(('Qt', 'PyQt', 'PySide', 'vtk', 'pyvista')) for k in sys.modules)
"""], check=True)


def test_dag_and_plan_contract():
    p, _, _ = t_joint()
    plan = plan_workflow(p)
    assert plan.workstation_kind == "positioner" and plan.target_brand == "fanuc_ls"
    assert WorkflowPlan.from_dict(json.loads(json.dumps(plan.to_dict()))) == plan
    assert topological_order(reversed(SPECS)) == tuple(f"{i:02}" for i in range(9))
    assert SPECS[5].parallel_group == SPECS[6].parallel_group == "plan_prep"
    assert SPECS[7].deps == ("05", "06")
    with pytest.raises(ValueError, match="成环"):
        topological_order((replace(SPECS[0], deps=("08",)), *SPECS[1:]))
    with pytest.raises(ValueError, match="依赖"):
        topological_order(SPECS[1:])
    with pytest.raises(ValueError):
        topological_order((*SPECS, SPECS[0]))
    with pytest.raises(ValueError):
        plan_workflow(p, {"target_brand": "unknown"})
    p.positioners.clear()
    assert plan_workflow(p).workstation_kind == "fixed"
    p.robots.append(replace(p.robots[0], id=uid()))
    assert plan_workflow(p).workstation_kind == "dual_floor_opposed"


def check_archive(run, base):
    path = base/run.run_id
    assert re.fullmatch(r"RUN-\d{8}-\d{6}-[a-f0-9]+", run.run_id)
    assert path in list_runs(base)
    assert load_run(path, base) == load_run(run.run_id, base) == run
    manifest = json.loads((path/"manifest.json").read_text(encoding="utf-8"))
    assert WorkflowRun.from_dict(manifest) == run
    assert json.loads((path/"lineage.json").read_text(encoding="utf-8")) == manifest["lineage"]
    assert len(list((path/"steps").glob("*.json"))) == 9
    for s in run.steps.values():
        assert s.timing.total_ms >= s.timing.archive_ms > 0
        if s.status not in ("blocked", "cancelled"):
            assert s.timing.exec_ms > 0 and s.timing.read_ms >= 0 and s.started_at and s.finished_at
            assert s.reasoning_trace
            if s.status != "skipped":
                assert s.tool_calls
        for ref in s.outputs:
            data = (path/ref.path).read_bytes()
            assert sha256(data).hexdigest() == ref.sha256 and len(data) == ref.size_bytes
    assert all((path/v).exists() for row in run.lineage for v in row.step_refs.values())
    return path


def test_parallel_snapshots_merge_and_events(monkeypatch, tmp_path):
    p, g, _ = t_joint()
    original = deepcopy(p)
    barrier = Barrier(2, timeout=10)
    seen, events = {}, []
    main = get_ident()

    def wrap(key, func):
        def call(t):
            seen[key] = (get_ident(), id(t.project), id(t.project.welds[0]))
            barrier.wait()  # sequential dispatch would fail
            t.project.name = key
            return func(t)
        return call

    for key in ("05", "06"):
        monkeypatch.setitem(nodes.HANDLERS, key, wrap(key, nodes.HANDLERS[key]))
    run = run_workflow(p, g, on_event=events.append, base_dir=tmp_path)
    assert p == original and all(a != b for a, b in zip(seen["05"], seen["06"]))
    assert run.summary["parallel_overlap_ms"] > 0
    assert all(run.steps[key].metrics["merge_thread"] == main != seen[key][0] for key in seen)
    assert run.status == "completed" and run.steps["07"].metrics["plan_status"] == "CLEAR"
    assert run.steps["03"].status == "skipped" and run.steps["03"].metrics == {"translation_mm": [0.]*3}
    assert events[0]["type"] == "run_started" and events[-1]["type"] == "run_finished"
    for name in ("step_started", "step_finished"):
        assert tuple(e["agent_id"] for e in events if e["type"] == name) == run.step_order
    assert any(e["type"] == "step_progress" and e["agent_id"] == "07" and e["current"] for e in events)
    assert run.steps["01"].metrics["solid_count"] == len(next(iter(g.values())).solids)
    assert run.steps["02"].metrics["positions"]["PB/2F"] == 1
    row, = run.lineage
    assert row.pass_count == 2 and row.thickness_source == "估算板厚"
    assert row.verdict == "复检" and row.collision_count == 0 and "点云" in row.verdict_reasons[0]
    assert row.heat_input_kj_mm == pytest.approx(.8*row.voltage_v*row.current_a/(1000*row.travel_speed_mm_s))
    root = check_archive(run, tmp_path)
    assert (root/row.exported_files[0]).suffix == ".ls"
    assert len([a for a in run.steps["08"].outputs if a.kind == "report"]) == 3


@pytest.mark.parametrize("brand,ext", [("abb_rapid", ".mod"), ("yaskawa_inform", ".jbi")])
def test_real_icp_and_release(tmp_path, brand, ext):
    p, g, cloud = t_joint(scan=True)
    before = deepcopy(p)
    run = run_workflow(p, g, options=WorkflowOptions(scan_points=cloud, target_brand=brand), base_dir=tmp_path)
    check_archive(run, tmp_path)
    assert p == before
    m = run.steps["03"].metrics
    assert m["converged"] and m["rmse_mm"] < .001 and m["fitness"] > .99
    np.testing.assert_allclose(m["translation_mm"], [.3, 0., 0.], atol=.001)
    assert run.lineage[0].verdict == "放行" and run.lineage[0].exported_files[0].endswith(ext)


def test_icp_failure_cannot_fall_through(tmp_path):
    p, g, _ = t_joint()
    run = run_workflow(p, g, base_dir=tmp_path, options={"scan_points": np.zeros((5, 3))})
    assert run.steps["03"].status == "failed" and run.steps["08"].status == "blocked"
    assert not run.lineage[0].exported_files and run.lineage[0].verdict == "异常"
    check_archive(run, tmp_path)


def test_pause_resume_and_safe_cancel(tmp_path):
    p, g, _ = t_joint()
    control, paused = WorkflowControl(), Event()
    events = []

    def signal(e):
        events.append(e["type"])
        if e["type"] == "step_started" and e["agent_id"] == "02":
            control.pause()
        if e["type"] == "run_paused":
            paused.set()
        if e["type"] == "step_progress" and e["agent_id"] == "07" and e["current"]:
            control.cancel()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run_workflow, p, g, control=control, base_dir=tmp_path, on_event=signal)
        try:
            assert paused.wait(15) and not future.done()
            assert not list_runs(tmp_path)
        finally:
            control.resume()
        run = future.result(timeout=60)
    assert events.index("run_paused") < events.index("run_resumed") < events.index("run_cancelled")
    assert run.status == run.steps["07"].status == run.steps["08"].status == "cancelled"
    assert run.summary["program_count"] == 0 and events[-1] == "run_finished"
    check_archive(run, tmp_path)


def test_unsafe_obstacle(tmp_path):
    p, g, _ = t_joint(obstacle=True)
    run = run_workflow(p, g, base_dir=tmp_path)
    assert run.status == run.steps["07"].status == "failed" and run.steps["08"].status == "blocked"
    assert run.steps["07"].metrics["code_counts"]["PE_COLLISION"] > 0
    row, = run.lineage
    assert row.collision_count > 0 and row.plan_status == "COLLISION" and row.verdict == "异常"
    root = check_archive(run, tmp_path)
    assert not row.exported_files and not run.steps["08"].outputs
    assert all(f.suffix == ".json" for f in (root/"artifacts").iterdir())


def test_export_gate_snapshot_drift(monkeypatch, tmp_path):
    p, g, _ = t_joint()

    def drift(t):
        t.project.welds[0].work_angle_deg -= 1.
        return nodes.publish(t)

    monkeypatch.setitem(nodes.HANDLERS, "08", drift)
    run = run_workflow(p, g, base_dir=tmp_path)
    assert run.steps["07"].status == "completed"
    assert run.steps["08"].status == "blocked" and "ERR_EXPORT_UNSAFE" in run.steps["08"].error
    assert not run.steps["08"].outputs and run.lineage[0].verdict == "异常"
    check_archive(run, tmp_path)


@pytest.mark.parametrize("large", [False, True])
def test_cached_zhongke(tmp_path, large):
    if not (standard_scenes_root()/"zhongke_v1"/"manifest.json").is_file() or not has_zhongke_urdf():
        pytest.skip("本机没有中科 1.0 工作站及 KR70 离线库")
    p, g, _ = zhongke(large)
    run = run_workflow(p, g, base_dir=tmp_path)
    check_archive(run, tmp_path)
    assert run.workstation_kind == ("zhongke_v1_large" if large else "zhongke_v1")
    assert run.status == "completed" and run.target_brand == "kuka_krl"
    row, = run.lineage
    assert row.plan_status == "CLEAR" and row.verdict == "复检"
    assert {Path(f).suffix for f in row.exported_files} == {".src", ".dat"}
    if large:
        assert row.external_axis_summary["zhongke_floor_rail"][0]["start"] == pytest.approx(360.)
        assert run.steps["05"].metrics["stations_mm"][row.weld_id]["zhongke_floor_rail"] == pytest.approx([360.])


@pytest.mark.parametrize("pitch", [810., 700.])
def test_dual_gantry_real_gate(tmp_path, pitch):
    p, g, _ = dual(pitch/2)
    run = run_workflow(p, g, base_dir=tmp_path, options={"target_brand": "kuka_krl"})
    check_archive(run, tmp_path)
    assert run.workstation_kind == "dual_gantry_inverted"
    routing = run.steps["05"].metrics
    assert list(routing["arm_counts"].values()) == [1, 1] and routing["balance_ratio"] == 1.
    m = run.steps["07"].metrics
    assert {w.robot_id for w in run.lineage} == {r.id for r in p.robots}
    assert m["joint_samples"] > 0 and m["min_saddle_gap_mm"] == pytest.approx(pitch)
    assert m["required_gap_mm"] == 750.
    if pitch < m["required_gap_mm"]:
        assert m["code_counts"]["PE_SADDLE_GAP"] > 0
        assert run.steps["07"].status == "failed" and run.steps["08"].status == "blocked"
        assert run.summary["program_count"] == 0
        assert all(not w.exported_files and w.verdict == "异常" for w in run.lineage)
    else:
        assert run.status == "completed" and run.summary["plan_status"] == "CLEAR"
        assert run.summary["program_count"] == 4 and m["collision_count"] == 0
        assert m["min_dual_clearance_mm"] > 0
        for i, arm in enumerate(p.robots, 1):
            row, = [w for w in run.lineage if w.robot_id == arm.id]
            assert row.min_dual_clearance_mm == m["min_dual_clearance_mm"]
            assert {f.split("_R")[-1] for f in row.exported_files} == {f"{i}.src", f"{i}.dat"}


def test_archive_integrity_and_confinement(tmp_path):
    p, _, _ = t_joint()
    run = run_workflow(p, base_dir=tmp_path)
    root = check_archive(run, tmp_path)
    for path in (tmp_path/".."/run.run_id, tmp_path/"other"/run.run_id, "../", "X:bad"):
        with pytest.raises(ValueError):
            load_run(path, tmp_path)
    for name in ("../escape", "hidden\\file", "/bad", "E:secret", "x:stream", "."):
        with pytest.raises(ValueError):
            store._child(tmp_path, name)
    with pytest.raises(ValueError):
        list_runs(tmp_path/"..")
    file = root/run.lineage[0].exported_files[0]
    data = file.read_bytes()
    file.write_bytes(bytes([data[0] ^ 1])+data[1:])
    with pytest.raises(ValueError, match="SHA-256"):
        load_run(root, tmp_path)


def test_atomic_archive_on_secondary_write_failure(tmp_path, monkeypatch):
    p, g, _ = t_joint()
    real = store.Archive.artifact

    def write(self, name, *args):
        if name.endswith(".dat"):
            raise OSError("模拟次文件写盘失败")
        return real(self, name, *args)

    monkeypatch.setattr(store.Archive, "artifact", write)
    with pytest.raises(OSError, match="次文件"):
        run_workflow(p, g, base_dir=tmp_path, options={"target_brand": "kuka_krl"})
    assert not list_runs(tmp_path) and not list(tmp_path.iterdir())


def test_report_gate_rolls_back_all_programs(tmp_path, monkeypatch):
    p, g, _ = t_joint()

    def reject(*args, **kwargs):
        raise WeldError("ERR_EXPORT_UNSAFE", "报表未通过复验")

    monkeypatch.setattr(nodes, "export_report", reject)
    run = run_workflow(p, g, base_dir=tmp_path)
    root = check_archive(run, tmp_path)
    assert "ERR_EXPORT_UNSAFE" in run.steps["08"].error and run.steps["08"].status == "blocked"
    assert run.summary["verdicts"] == {"异常": 1} and not list(root.rglob("*.ls"))


def test_redetect_and_shortest_travel(tmp_path):
    p, g, _ = t_joint()
    p.welds.clear()
    p.programs.clear()
    run = run_workflow(p, g, base_dir=tmp_path, options={"order_strategy": "shortest_travel"})
    m = run.steps["02"].metrics
    assert m["detected"] and m["positions"]["PB/2F"] == 2 and m["total_length_mm"] == pytest.approx(600.)
    assert run.steps["04"].metrics["strategy"] == "shortest_travel"
    assert not p.welds and run.steps["07"].metrics["station_count"] > 0
    check_archive(run, tmp_path)


def test_overhead_split_preserves_scope(tmp_path):
    p, g, _ = t_joint()
    back = replace(p.welds[0], id=uid(), name="背面", approach_dir=(0., -2**-.5, -2**-.5))
    p.welds.append(back)
    run = run_workflow(p, g, base_dir=tmp_path)
    check_archive(run, tmp_path)
    assert run.steps["04"].metrics["active_setup_id"] == "SETUP1"
    assert run.steps["04"].metrics["order"] == [p.welds[0].id]
    front, rear = run.lineage
    assert front.plan_status == "CLEAR" and front.exported_files
    assert rear.setup_id == "SETUP2" and rear.position == "PD/4F"
    assert rear.verdict == "复检" and not rear.exported_files and rear.collision_count is None


def test_gantry_auto_seating_yaw_and_thick_default(tmp_path):
    arm_project, _, _ = t_joint()
    part = Workpiece("宽板", "stl", trimesh.creation.box((1400., 1020., 12.)).apply_translation(
        (0., 0., 6.)).export(file_type="stl"))
    p = Project(parts=[part], robots=arm_project.robots, assets=arm_project.assets)
    g = {part.id: read_geometry(part)}
    for sign in (1., -1.):
        points = [WeldPoint((sign*x, -sign*420., 12.), (sign, 0., 0.)) for x in (-30., 30.)]
        normal = tuple(np.array((0., -sign, 1.))/np.sqrt(2.))
        p.welds.append(WeldSeam(str(sign), points, normal, work_angle_deg=70., part_id=part.id))
    place_gantry_inverted_workcell(p, g, load_robot(p.robots[0], p.assets), gantry_lateral_mm=-680.)
    control = WorkflowControl()

    def stop_at_merge(event):
        if event["type"] == "step_finished" and event["agent_id"] == "06":
            control.cancel()

    run = run_workflow(p, g, control=control, base_dir=tmp_path, on_event=stop_at_merge,
                       options={"auto_lay_flat": True, "default_thickness_mm": 16.})
    check_archive(run, tmp_path)
    assert run.workstation_kind == "gantry_inverted" and run.steps["01"].metrics["holds_verified"]
    assert run.steps["04"].metrics["seating_errors_mm"] == pytest.approx([0., 0.])
    assert [r.setup_id for r in run.lineage] == ["YAW1", "YAW2"]
    assert run.steps["05"].metrics["covered_welds"] == 1
    match, = run.steps["06"].metrics["by_weld"].values()
    assert match["thickness_source"] == "默认回退" and match["thickness_mm"] == 16.
    assert [r["name"] for r in match["passes"]] == ["Root", "Fill", "Cap"]
    assert run.status == "cancelled" and run.summary["program_count"] == 0


def test_failed_parallel_proposal_discards_both(tmp_path, monkeypatch):
    p, g, _ = t_joint()
    original = deepcopy(p)

    def reject(*args, **kwargs):
        raise ValueError("工艺提案已失效")

    monkeypatch.setattr(nodes, "apply_process_matches", reject)
    run = run_workflow(p, g, base_dir=tmp_path)
    assert run.steps["06"].status == "failed" and run.steps["05"].status == "warning"
    assert run.steps["07"].status == run.steps["08"].status == "blocked"
    assert all(not run.steps[k].metrics.get("merged") for k in ("05", "06"))
    assert p == original and run.summary["program_count"] == 0
    assert run.lineage[0].verdict == "异常" and run.lineage[0].process_name is None
    check_archive(run, tmp_path)


def test_cancel_while_paused_and_before_publish(tmp_path):
    p, g, _ = t_joint()
    for where in ("01", "08"):
        control = WorkflowControl()
        events = []

        def halt(event):
            events.append(event["type"])
            if event["type"] == "step_started" and event["agent_id"] == where:
                control.pause()
            if event["type"] == "run_paused":
                control.cancel()

        run = run_workflow(p, g, control=control, on_event=halt, base_dir=tmp_path)
        assert run.status == "cancelled" and events.count("run_cancelled") == 1
        assert not run.steps["08"].outputs and run.summary["program_count"] == 0
        check_archive(run, tmp_path)
    assert len(list_runs(tmp_path)) == 2
