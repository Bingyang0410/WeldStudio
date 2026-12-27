"""Real CAD, real planning and Qt gates. No scene cache or external file required."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import json
from queue import Queue
import subprocess
import sys

import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog

from scripts.verify_m12a_agent_engine import demo
from weldstudio.agents import WorkflowControl, WorkflowOptions, load_run, run_workflow
from weldstudio.agents.store import encode, run_title, step_path
from weldstudio.app.agent_workspace import RunDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.core.models import WeldPoint, WeldSeam, uid


def candidates():
    p, g, _ = demo()
    seam = p.welds[0]
    back = replace(deepcopy(seam), name="W002", id=uid())
    back.points = [replace(point, xyz=(point.xyz[0], 5., 0.)) for point in seam.points]
    wrap = WeldSeam("W003", [WeldPoint((150., y, 0.), (0., 1., 0.)) for y in (-5., 5.)],
                    (2**-.5, 0., 2**-.5), part_id=p.parts[0].id)
    p.welds.extend([back, wrap])
    return p, g


def test_isolation():
    subprocess.run([sys.executable, "-c", """
import importlib, pkgutil, sys
import weldstudio.agents as a
for mod in pkgutil.walk_packages(a.__path__, a.__name__+'.'):
    importlib.import_module(mod.name)
bad = [k for k in sys.modules if k.lower().startswith(('pyside','qt','pyqt','shiboken','vtk','pyvista'))]
assert not bad, bad
"""], check=True)
    assert WorkflowOptions().execution_mode == "auto"


@pytest.mark.parametrize("brand", ["fanuc_ls", "abb_rapid", "yaskawa_inform", "kuka_krl"])
def test_review_scope_flip_process_and_exports(tmp_path, brand):
    p, g = candidates()
    before = deepcopy(p)
    wid = p.welds[0].id
    control, events, completed = WorkflowControl(), [], []
    edits = dict(current_a=201., voltage_v=25., travel_speed_mm_s=7.5)

    def receive(e):
        events.append(e)
        if e["type"] != "review_required":
            return
        assert e["step_detail"]["status"] == "awaiting_review"
        if e["gate"] == "weld_review":
            assert e["agent_id"] == "04" and e["payload"]["welds"][-1]["end_wrap"]
            for ids in ([], ["invalid"], [wid, wid], [True]):
                with pytest.raises(ValueError):
                    control.submit_review(dict(enabled_weld_ids=ids))
            with pytest.raises(ValueError):
                control.submit_review(dict(enabled_weld_ids=[wid], flipped_weld_ids=[p.welds[1].id]))
            control.submit_review(dict(enabled_weld_ids=[wid], flipped_weld_ids=[wid]))
        else:
            assert e["agent_id"] == "08" and len(e["payload"]["welds"]) == 1
            for invalid in (0., 601., float("nan"), float("inf"), True, "1"):
                with pytest.raises(ValueError):
                    control.submit_review(dict(updates={wid: dict(current_a=invalid)}))
            with pytest.raises(ValueError):
                control.submit_review(dict(updates={p.welds[1].id: edits}))
            control.submit_review(dict(updates={wid: edits}))

    options = dict(profile="full_12", execution_mode="gates", review_process=True, title="人工双关卡", target_brand=brand)
    run = run_workflow(p, g, options=options, control=control, base_dir=tmp_path, on_event=receive,
                       on_workspace=lambda project, solved: completed.append((project, solved)))
    assert run.status == "completed" and run.summary["plan_status"] == "CLEAR"
    assert run == load_run(run.run_id, tmp_path) and run_title(run.run_id, tmp_path) == options["title"]
    assert p == before and run.reviews[0]["before_count"] == 3 and run.reviews[0]["after_count"] == 1
    assert run.reviews[1]["changes"][wid]["after"] == edits
    assert [e["stage"] for e in events if e["type"] == "stage_preview"] == [
        "analyze", "identify", "weld_review", "sequence", "solve"]
    project, solved = completed[0]
    enabled, = [w for w in project.welds if w.enabled]
    assert enabled.id == wid and enabled.points[0].xyz == p.welds[0].points[-1].xyz
    assert {f.weld_id for f in solved.frames if f.phase == "weld"} == {wid}
    assert run.node("sequence").metrics["order"] == run.node("solve").metrics["enabled_ids"] == [wid]
    assert set(run.node("assign").metrics["assignments"]) == {wid}
    for k in ("laser", "recommend", "thermal"):
        assert set(run.node(k).metrics["by_weld"]) == {wid}
    for s in run.node("thermal").metrics["by_weld"][wid]["passes"]:
        assert s["heat_input_kj_mm"] == pytest.approx(.8*201*25/7500)
    assert {w.weld_id for w in run.lineage if w.exported_files} == {wid}
    row = next(w for w in run.lineage if w.weld_id == wid)
    assert row.reviews[0]["flipped"] and row.current_a == 201 and row.travel_speed_mm_s == 7.5
    data = b"".join((tmp_path/run.run_id/f).read_bytes() for f in row.exported_files).replace(b" ", b"")
    assert b"201A" in data and b"25V" in data and b"7.5" in data
    stats = [e for e in events if e["type"] == "step_subprogress"]
    for step in run.steps.values():
        for i, sub in enumerate(step.substeps):
            pair = [e["substep"] for e in stats if e["agent_id"] == step.agent_id and e["index"] == i]
            assert [x["status"] for x in pair] == ["running", "completed"]
            assert pair[-1] == sub.to_dict() and sub.duration_ms > 0
    assert {"apply_weld_review", "apply_process_review", "plan_program", "export_program"} <= {
        e["substep"]["tool_name"] for e in stats}


@pytest.mark.parametrize("wait", ["step_waiting", "weld_review", "process_review"])
def test_cancel_waiting_core(tmp_path, wait):
    p, g, _ = demo()
    control = WorkflowControl()
    events = Queue()

    def receive(e):
        if e["type"] in ("review_required", "step_waiting"):
            events.put(e)

    with ThreadPoolExecutor(1) as pool:
        opts = dict(execution_mode="step" if wait == "step_waiting" else "gates", review_process=True)
        future = pool.submit(run_workflow, p, g, options=opts, control=control, on_event=receive, base_dir=tmp_path)
        try:
            e = events.get(timeout=30)
            if wait == "process_review":
                control.submit_review(dict(enabled_weld_ids=[p.welds[0].id]))
                e = events.get(timeout=30)
            assert e.get("gate", e["type"]) == wait and not future.done()
            assert e["agent_id"] == {"step_waiting": "00", "weld_review": "02", "process_review": "06"}[wait]
        finally:
            control.cancel()
        run = future.result(timeout=5)
    assert run.status == "cancelled" and run.summary["program_count"] == 0
    assert all(f.suffix == ".json" for f in (tmp_path/run.run_id/"artifacts").iterdir())
    assert load_run(run.run_id, tmp_path) == run


def test_steps_one_wave_at_a_time_and_old_archive(tmp_path):
    p, g, _ = demo()
    control, waves = WorkflowControl(), []

    def receive(e):
        if e["type"] == "step_waiting":
            waves.append(e["wave"])
            if len(e["wave"]) == 2:
                control.switch_to_auto()
            else:
                control.step_next()

    run = run_workflow(p, g, options=dict(execution_mode="step"), base_dir=tmp_path, control=control, on_event=receive)
    assert waves == [["00"], ["01"], ["02"], ["03"], ["04"], ["05", "06"]]
    assert run.status == "completed"
    folder = tmp_path/run.run_id
    doc = json.loads((folder/"manifest.json").read_bytes())
    for key in ("reviews", "title", "execution_mode"):
        doc.pop(key)
    for key, step in doc["steps"].items():
        step.pop("substeps")
        (folder/step_path(run.steps[key])).write_bytes(encode(step))
    for row in doc["lineage"]:
        row.pop("reviews")
    (folder/"lineage.json").write_bytes(encode(doc["lineage"]))
    (folder/"manifest.json").write_bytes(encode(doc))
    old = load_run(folder, tmp_path)
    assert not old.title and not old.reviews and not old.steps["07"].substeps and old.execution_mode == "auto"


@pytest.fixture
def window(qtbot, tmp_path):
    w = MainWindow(llm_config_path=tmp_path/"settings.json")
    w.confirm = lambda: True
    qtbot.addWidget(w)
    w.agent_workspace.base_dir = tmp_path
    p, g = candidates()
    w.set_project(p, prepared_geometry=g)
    w.resize(1650, 1050)
    w.show()
    w.set_agent_mode(True)
    return w


def test_dialog_and_new_cad_cancel_rollback(qtbot, window, tmp_path, monkeypatch):
    w, ui = window, window.agent_workspace
    original, geometry = w.project, w.geometry
    before = deepcopy(original)
    file = tmp_path/"local.stp"
    file.write_bytes(original.parts[0].data)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(file), ""))
    w.modified()
    events = []
    ui.event_received.connect(lambda e: events.append(e["type"]))

    def configure():
        d = QApplication.activeModalWidget()
        assert isinstance(d, RunDialog) and d.options().execution_mode == "gates"
        index = d.station.findData("dual_gantry_inverted")
        assert index > 0
        d.station.setCurrentIndex(index)
        d.set_cad(tmp_path/"missing.step")
        d.start.click()
        assert "导入" in d.error.text() and not ui.worker and w.project is original
        d.browse.click()
        d.title.setText("新件装夹测试")
        assert d.options().redetect and d.options().auto_lay_flat
        d.start.click()
        assert d.submitted, d.error.text()

    QTimer.singleShot(80, configure)
    ui.full_new.click()
    qtbot.waitUntil(lambda: ui.review.gate == "weld_review" or ui.worker is None, timeout=90000)
    assert ui.review.gate and ui.run.title in ui.caption.text() and w.station.is_dual
    assert w.project is not original and w.project.welds == [] and w.viewport.weld_actors
    assert "stage_preview" in events and "detect_fillets" in ui.left.detail.toPlainText()
    with qtbot.waitSignal(ui.run_finished, timeout=30000):
        ui.review.abort.click()
    assert ui.run.status == "cancelled" and w.project is original and w.geometry is geometry
    assert w.project == before and w.dirty and not w.station.is_dual
    assert set(w.viewport.weld_actors) == {x.id for x in original.welds}


def test_ui_gates_preview_picking_process_and_history(qtbot, window):
    w, ui = window, window.agent_workspace
    p = w.project
    before = deepcopy(p)
    panel, v = ui.review, w.viewport
    ui.start_run(dict(profile="full_12", title="试焊 A", execution_mode="gates", review_process=True))
    qtbot.waitUntil(lambda: panel.gate == "weld_review", timeout=45000)
    assert panel.isVisible() and panel.table.item(2, 3).text() == "端面包角"
    assert "待人工确认" in ui.banner.text() and ui.topology.cards["04"].state == "awaiting_review"
    panel.select_none.click()
    assert not panel.confirm.isEnabled()
    panel.select_all.click()
    panel.table.setCurrentCell(0, 1)
    panel.remove_similar.click()
    assert panel.decision["enabled_weld_ids"] == [p.welds[-1].id]
    panel.select_all.click()
    panel.remove_wraps.click()
    assert len(panel.decision["enabled_weld_ids"]) == 2
    second = p.welds[1].id
    v.renderer.SetWorldPoint(*v.weld_pick_points[second].mean(axis=0), 1.)
    v.renderer.WorldToDisplay()
    v.pick_at(*v.renderer.GetDisplayPoint()[:2])
    assert panel.table.currentRow() == 1 and w.station.view.active_weld_id == second
    panel.table.item(1, 0).setCheckState(Qt.Unchecked)
    panel.table.setCurrentCell(0, 1)
    assert w.station.view.active_weld_id == p.welds[0].id
    panel.flip.click()
    assert panel.table.item(0, 6).text() == "翻转" and p == before
    panel.confirm.click()
    qtbot.waitUntil(lambda: panel.gate == "process_review", timeout=45000)
    assert panel.table.rowCount() == 1 and p == before
    for value in ("-1", "nan", "", "1000"):
        panel.table.item(0, 1).setText(value)
        assert not panel.confirm.isEnabled()
    panel.table.item(0, 1).setText("218")
    assert panel.confirm.isEnabled()
    with qtbot.waitSignal(ui.run_finished, timeout=90000):
        panel.confirm.click()
    assert ui.linked and w.project is p and w.station.solved.status == "CLEAR"
    assert ui.code == "11" and not panel.isVisible() and "人工审批记录" in ui.left.detail.toPlainText()
    assert ui.run.lineage[0].current_a == 218 and ui.run.reviews[0]["flipped_weld_ids"]
    ui.show_history(ui.run.run_id)
    ui.select_step("04")
    assert "apply_weld_review" in ui.left.detail.toPlainText() and "试焊 A" in ui.caption.text()


def test_ui_step_next_and_continue(qtbot, window):
    ui = window.agent_workspace
    p, g, _ = demo()
    window.set_project(p, prepared_geometry=g)
    ui.start_run(dict(execution_mode="step"))
    qtbot.waitUntil(ui.next_step.isVisible, timeout=30000)
    assert ui.progress.value() == 1 and not ui.pause.isEnabled()
    ui.next_step.click()
    qtbot.waitUntil(lambda: ui.next_step.isEnabled() and ui.progress.value() == 2, timeout=30000)
    with qtbot.waitSignal(ui.run_finished, timeout=90000):
        ui.continuous.click()
    assert ui.linked and not ui.next_step.isVisible()
    solved = window.station.solved
    time = window.station.timeline.frame.t_s
    ui.start_run(dict(execution_mode="gates"))
    qtbot.waitUntil(lambda: ui.review.isVisible(), timeout=30000)
    with qtbot.waitSignal(ui.run_finished, timeout=30000):
        ui.stop.click()
    assert window.station.timeline.solved is solved and window.station.timeline.frame.t_s == pytest.approx(time)


def test_collision_cannot_be_approved(qtbot, window, tmp_path):
    ui = window.agent_workspace
    p, g, _ = demo(obstacle=True)
    window.set_project(p, prepared_geometry=g)
    ui.start_run(dict(profile="full_12", execution_mode="gates"))
    qtbot.waitUntil(lambda: ui.review.gate == "weld_review", timeout=45000)
    with qtbot.waitSignal(ui.run_finished, timeout=120000):
        ui.review.confirm.click()
    run = ui.run
    assert run.reviews and run.status == "failed" and run.summary["plan_status"] == "COLLISION"
    assert run.steps["10"].status == "failed" and run.steps["11"].status == "blocked"
    assert not run.steps["11"].outputs and run.lineage[0].verdict == "异常"
    assert all(f.suffix == ".json" for f in (tmp_path/run.run_id/"artifacts").iterdir())
