"""Full offline workflow, real kernel veto and profile-aware console regression."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication

from scripts.verify_m12a_agent_engine import demo, dual
from weldstudio.agents import FULL_SPECS, WorkflowOptions, WorkflowRun, load_run, plan_workflow, run_workflow
from weldstudio.agents import nodes
from weldstudio.agents.llm import LLMConfig, OfflineDeterministicDriver, build_context
from weldstudio.agents.sim_tools import (
    simulate_coarse_3d_scan, simulate_laser_groove_ransac, simulate_thermal_penetration, world_triangles,
)
from weldstudio.app.agent_workspace import RunDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.core.models import PassSpec, WeldPoint, WeldProcess, WeldSeam


def test_headless_package():
    subprocess.run([sys.executable, "-c", """
import sys
from weldstudio.agents import models, nodes, sim_tools, engine, store, llm
assert not any(k.lower().startswith(('qt','pyside','shiboken','pyqt','vtk','pyvista')) for k in sys.modules)
"""], check=True)


def test_coarse_occlusion_noise_and_seed():
    p, g, _ = demo()
    tri = world_triangles(p, g)
    a = simulate_coarse_3d_scan(tri)
    assert a == simulate_coarse_3d_scan(tri)
    assert "离线仿真" in a["disclaimer"] and len(a["views"]) == 5
    assert a["total_points"] == sum(v["count"] for v in a["views"]) > a["unique_visible"]
    assert 30 < a["coverage_pct"] < 95 and abs(a["noise_std_mm"]-.25) < .01
    assert np.array(a["bounds_mm"]).shape == (2, 3) and a["bbox_error_mm"] > 0
    # An identical plate below a plate occludes exactly half the top-view probes.
    top = np.array([[[0, 0, 1], [100, 0, 1], [0, 100, 1]]])
    layers = np.vstack((top, top-[0, 0, 1]))
    r = simulate_coarse_3d_scan(layers, sigma_mm=0, samples=1024)
    assert r["views"][0]["count"] == 512 and r["noise_std_mm"] == 0


def groove(angle):
    origin = np.array([80., -12., 314.])
    weld = WeldSeam("截面", [WeldPoint(tuple(origin+[x, 0, 0]), (1., 0., 0.)) for x in (-15., 15.)])
    tri = []
    for sign in (1, -1):
        a, b = origin+[-22, 0, 0], origin+[22, 0, 0]
        half = np.deg2rad(angle/2)
        d = np.array([0, sign*np.sin(half), np.cos(half)])*22
        tri.extend([(a, b, b+d), (a, b+d, a+d)])
    return weld, np.array(tri)


@pytest.mark.parametrize("angle", [90., 75.])
@pytest.mark.parametrize("seed", [0, 37, 1205])
def test_recover_tilted_wings_with_outliers(angle, seed):
    w, mesh = groove(angle)
    r = simulate_laser_groove_ransac(w, mesh, seed=seed, outlier_ratio=.15)
    assert r == simulate_laser_groove_ransac(w, mesh, seed=seed)
    assert r["injected_outliers"] == 30 and r["sample_count"] == 200
    assert abs(r["groove_angle_deg"]-angle) < 1.5 and r["root_error_mm"] < .5
    assert r["length_mm"] == 30 and 80 < r["inlier_ratio_pct"] < 93
    assert len(r["outliers"])+sum(len(v["inliers"]) for v in r["lines"]) == 200
    assert "离线仿真" in r["disclaimer"]
    np.testing.assert_allclose(r["root_xyz_mm"], [80., -12., 314.], atol=.5)
    for line in r["lines"]:
        assert abs(np.dot(line["abc"], [*r["root_uv_mm"], 1])) < 1e-8


def test_no_invented_wing():
    w, mesh = groove(75)
    with pytest.raises(ValueError, match="翼板"):
        simulate_laser_groove_ransac(w, mesh[:2])


def test_heat_per_pass_and_risks():
    base = WeldProcess(current_a=200, voltage_v=25, speed_mm_s=8)
    nominal = simulate_thermal_penetration(base, 8, "PB/2F")
    assert nominal["heat_input_kj_mm"] == .5 and nominal["status"] == "合格"
    assert "经验估算" in nominal["disclaimer"] and nominal["eta"] == .8
    assert nominal["penetration_mm"]/8 == nominal["penetration_ratio"]
    for speed, status in [(50, "偏低需复核"), (2, "偏高需复核")]:
        row = simulate_thermal_penetration(replace(base, speed_mm_s=speed), 8, "PB")
        assert row["status"] == status and row["risks"]
    multi = replace(base, passes=(PassSpec("根道"), PassSpec("盖面", speed_mm_s=6, current_a=240, voltage_v=26)))
    out = simulate_thermal_penetration(multi, 12, "PF/3F", process_type="FCAW", thickness_source="估算板厚")
    assert [a["heat_input_kj_mm"] for a in out["passes"]] == pytest.approx([.5, .8*240*26/6000])
    assert out["pass_count"] == 2 and out["thickness_source"] == "估算板厚"
    assert out["reference_kj_mm"] != nominal["reference_kj_mm"]
    with pytest.raises(ValueError):
        simulate_thermal_penetration(replace(base, speed_mm_s=0), 8, "PB")


def test_profiles_and_old_lineage(tmp_path):
    p, g, _ = demo()
    assert len(plan_workflow(p).steps) == 9
    assert plan_workflow(p, profile="full_12").steps == FULL_SPECS
    assert FULL_SPECS[7].parallel_group == FULL_SPECS[8].parallel_group == "plan_prep"
    assert [s.deps for s in FULL_SPECS[9:]] == [("08",), ("07", "09"), ("10",)]
    with pytest.raises(ValueError):
        plan_workflow(p, profile="unknown")
    run = run_workflow(p, g, base_dir=tmp_path)
    raw = run.to_dict()
    raw["lineage"][0].pop("simulation")
    assert WorkflowRun.from_dict(raw) == run


@pytest.mark.parametrize("collision", [False, True])
def test_real_gate_with_all_simulations_complete(tmp_path, collision):
    p, g, _ = demo(obstacle=collision)
    run = run_workflow(p, g, options=WorkflowOptions(profile="full_12", target_brand="kuka_krl"), base_dir=tmp_path)
    assert run == load_run(run.run_id, tmp_path) == WorkflowRun.from_dict(json.loads(json.dumps(run.to_dict())))
    assert run.step_order == tuple(f"{i:02}" for i in range(12))
    for code in ("02", "05", "09"):
        step = run.steps[code]
        assert step.status == "completed" and "离线" in step.metrics["disclaimer"]
    assert run.steps["03"].status == "skipped"
    row, = run.lineage
    assert row.groove_angle_deg == pytest.approx(90, abs=1.5) and row.root_error_mm < .5
    assert row.penetration_mm > 0 and row.simulation["thermal_status"] == "合格"
    assert len(row.step_refs) == 12 and row.pass_count == len(row.simulation["passes"])
    if collision:
        assert run.steps["10"].status == "failed" and run.steps["10"].metrics["code_counts"]["PE_COLLISION"] > 0
        assert run.steps["11"].status == "blocked" and not run.steps["11"].outputs
        assert row.verdict == "异常" and not row.exported_files and run.summary["program_count"] == 0
        assert not any(p.suffix.lower() in (".src", ".dat", ".mod", ".ls", ".jbi") for p in tmp_path.rglob("*"))
    else:
        assert run.status == "completed" and row.plan_status == "CLEAR" and row.verdict == "复检"
        assert {Path(s).suffix for s in row.exported_files} == {".src", ".dat"}
        assert run.summary["post_barrier_overlap_ms"] > 0
    ctx = build_context(p, run)
    assert ctx["finished_steps"] == 12 and ctx["ransac_count"] == 1
    result = OfflineDeterministicDriver().chat("热输入与坡口", ctx)
    assert "RANSAC" in result.content and "热输入告警" in result.content and row.plan_status in result.content


def test_full_export_revalidates_snapshot(tmp_path, monkeypatch):
    def drift(task):
        task.project.cell.tcp_matrix = tuple(np.eye(4).flat)
        return nodes.publish(task)

    monkeypatch.setitem(nodes.FULL_HANDLERS, "11", drift)
    p, g, _ = demo()
    run = run_workflow(p, g, profile="full_12", base_dir=tmp_path)
    assert run.steps["10"].status == "completed"
    assert run.steps["11"].status == "blocked" and "ERR_EXPORT_UNSAFE" in run.steps["11"].error
    assert run.summary["program_count"] == 0 and run.lineage[0].verdict == "异常"


def test_desktop_full_profile_and_history(qtbot, tmp_path):
    w = MainWindow(llm_config_path=tmp_path/"config.json")
    qtbot.addWidget(w)
    w.confirm = lambda: True
    ui = w.agent_workspace
    ui.base_dir = tmp_path
    p, g, _ = demo()
    core = run_workflow(p, g, base_dir=tmp_path)
    p, g, _ = dual()
    w.set_project(p, prepared_geometry=g)
    w.resize(1860, 1220)
    w.show()
    w.set_agent_mode(True)
    assert len(ui.topology.cards) == 12

    def confirm():
        d = QApplication.activeModalWidget()
        assert isinstance(d, RunDialog) and d.profile.currentData() == "full_12"
        d.brand.setCurrentIndex(d.brand.findData("kuka_krl"))
        d.accept()

    with qtbot.waitSignal(ui.run_finished, timeout=150000):
        QTimer.singleShot(80, confirm)
        ui.full_new.click()
    run = ui.run
    assert ui.linked and run.profile == "full_12" and run.status == "completed"
    assert ui.progress.value() == 12 and "12/12" in ui.progress_label.text()
    assert run.summary["program_count"] == 4 and run.summary["post_barrier_overlap_ms"] > 0
    a, b = (run.steps[k].metrics for k in ("07", "08"))
    assert a["worker_thread"] != b["worker_thread"] and a["merge_thread"] == b["merge_thread"]
    assert list(a["arm_counts"].values()) == [1, 1]
    assert run.node("solve").metrics["collision_count"] == 0 and run == load_run(run.run_id, tmp_path)
    chart = ui.charts
    for code, card in ui.topology.cards.items():
        qtbot.mouseClick(card, Qt.LeftButton)
        assert ui.code == chart.canvas.code == code
        assert not chart.canvas.grab().isNull()
        if code in ("02", "05", "09"):
            assert "离线" in card.text() and "离线" in ui.left.detail.toPlainText()
        if code == "05":
            assert chart.weld_combo.isVisible() and chart.weld_combo.count() == 2
            before = chart.canvas.selected_id
            chart.weld_combo.setCurrentIndex(1)
            assert chart.canvas.selected_id != before and w.active().id == chart.canvas.selected_id
        if code == "08":
            chart.group.button(2).click()
            assert chart.canvas.measure == 2 and chart.canvas.code == "08"
    key = run.lineage[0].weld_id
    qtbot.mouseClick(chart.canvas, Qt.LeftButton, pos=chart.canvas.tiles[key].center())
    assert chart.canvas.selected_id == key and "RANSAC" in chart.canvas.simulation_text
    assert chart.canvas.run.lineage[0].penetration_mm > 0
    ui.left.group.button(2).click()
    assert [i for i, row in enumerate(ui.left.rows) if not row[0].isHidden()] == [7, 8]
    ui.select_step("09")
    panel = w.copilot
    panel.configure(LLMConfig())
    panel.entry.click()
    with qtbot.waitSignal(panel.replied, timeout=5000):
        panel.quick["status"].click()
    assert "12/12" in panel.summary.text() and "RANSAC" in panel.last.content.text()
    assert "热输入告警" in panel.last.content.text()
    panel.last.buttons["open_lineage_matrix"].click()
    assert ui.code == "11"
    ui.show_history(core.run_id)
    assert ui.code == "08" and len(ui.topology.cards) == 9 and panel.context()["history"]
    ui.return_current()
    assert ui.code == "11" and len(ui.topology.cards) == 12 and panel.context()["finished_steps"] == 12
