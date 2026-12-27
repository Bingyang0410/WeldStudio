"""Pure-source, real-kernel integration tests for the embedded workflow console."""
import subprocess
import sys
from copy import deepcopy

import pytest
from PySide6.QtCore import Qt, QThread, QTimer
from PySide6.QtWidgets import QApplication, QListWidget, QTextBrowser

from scripts.verify_m12a_agent_engine import demo as t_joint, dual
from weldstudio.agents import list_runs, load_run
from weldstudio.app.agent_charts import VERDICTS
from weldstudio.app.agent_workspace import RunDialog
from weldstudio.app.main_window import MainWindow


@pytest.fixture
def window(qtbot, tmp_path):
    win = MainWindow()
    win.confirm = lambda: True  # pytest-qt also closes managed windows before fixture teardown
    qtbot.addWidget(win)
    win.agent_workspace.base_dir = tmp_path
    win.resize(1560, 990)
    win.show()
    return win


def install(win, factory=t_joint):
    project, geo, _ = factory()
    win.set_project(project, prepared_geometry=geo)
    win.set_agent_mode()
    return win.agent_workspace


def execute(qtbot, ui, options=None, trigger=None):
    events, threads = [], []

    def record(event):
        events.append(event)
        threads.append(QThread.currentThread())

    ui.event_received.connect(record)
    with qtbot.waitSignal(ui.run_finished, timeout=120000):
        if trigger:
            trigger()
        else:
            ui.start_run(options)
    ui.event_received.disconnect(record)
    assert ui.worker is None and ui.run
    assert events[0]["type"] == "run_started" and events[-1]["type"] == "run_finished"
    assert all(t == QApplication.instance().thread() for t in threads)
    assert [e["agent_id"] for e in events if e["type"] == "step_finished"] == list(ui.run.step_order)
    assert load_run(ui.run.run_id, ui.base_dir) == ui.run
    return ui.run


def test_mode_preserves_station_camera_and_project(window, qtbot):
    w = window
    p, g, _ = t_joint()
    w.set_project(p, prepared_geometry=g)
    ui = w.agent_workspace
    assert not ui.active and ui.mode_group.checkedId() == 0
    station, view, v, timeline = w.station, w.station.view, w.viewport, w.station.timeline
    camera = tuple(v.camera.position), v.camera.parallel_scale
    for _ in range(3):
        qtbot.mouseClick(ui.mode_group.button(1), Qt.LeftButton)
        assert ui.active and ui.topology.isVisible() and w.left.isHidden()
        assert w.timeline_panel.parent() == w.scene and w.timeline_panel.isVisible()
        assert w.project is p and w.station is station and w.viewport is v and w.station.view is view
        qtbot.mouseClick(ui.mode_group.button(0), Qt.LeftButton)
        assert not ui.active and w.left.isVisible() and w.bottom.isVisible()
        assert w.timeline_panel.parent() == w.bottom.widget()
        assert w.station.timeline is timeline and (tuple(v.camera.position), v.camera.parallel_scale) == camera
    w.project.name = "管控台同步样件"
    w.modified()
    w.set_agent_mode()
    assert w.project.name in ui.caption.text()


def test_real_single_run_inspector_all_charts_and_filters(window, qtbot):
    ui = install(window)
    p = window.project
    progress = []
    ui.progress.valueChanged.connect(progress.append)

    def confirm():
        d = QApplication.activeModalWidget()
        assert isinstance(d, RunDialog)
        d.brand.setCurrentIndex(d.brand.findData("kuka_krl"))
        d.accept()

    def start():
        QTimer.singleShot(50, confirm)
        ui.new.click()

    run = execute(qtbot, ui, trigger=start)
    assert ui.linked and run.status == "completed" and run.target_brand == "kuka_krl"
    assert ui.progress.value() == 9 and "9/9" in ui.progress_label.text() and all(i in progress for i in range(1, 10))
    assert run.steps["03"].status == "skipped"
    for key, card in ui.topology.cards.items():
        qtbot.mouseClick(card, Qt.LeftButton)
        assert ui.code == key == ui.charts.canvas.code
        assert ui.left.steps.currentRow() == int(key)
        assert card.state == run.steps[key].status and card.ms == run.steps[key].timing.total_ms > 0
        assert "耗时构成" in ui.left.detail.toPlainText()
        assert not ui.charts.canvas.grab().isNull()
        if key == "06":
            for i in range(3):
                ui.charts.group.button(i).click()
                assert ui.charts.canvas.measure == i and not ui.charts.canvas.grab().isNull()
    assert "export_program" in ui.left.detail.toPlainText() and "SHA-256" in ui.left.detail.toPlainText()
    ui.left.group.button(1).click()
    assert ui.left.rows[1][0].isHidden() and not ui.left.rows[7][0].isHidden()
    ui.left.group.button(2).click()
    assert [i for i, r in enumerate(ui.left.rows) if not r[0].isHidden()] == [5, 6]
    ui.left.steps.setCurrentRow(6)
    assert ui.topology.cards["06"].isChecked() and ui.charts.canvas.code == "06"
    ui.left.group.button(0).click()
    window.set_agent_mode(False)
    assert window.project is p and window.dirty and window.station.solved.status == "CLEAR"
    assert window.station.timeline.solved is window.station.solved and window.station.diagnosis.status == "CLEAR"
    assert window.station.program == window.station.solved.program
    assert p.welds[0].settings["weld_process"] == run.lineage[0].process_name
    assert window.station.solved.matches_source(p, p.robots[0])
    window.set_agent_mode(True)
    assert ui.run is run and ui.linked
    window.set_agent_mode(False)
    window.set_weld_enabled(p.welds[0], False)
    window.set_agent_mode(True)
    assert ui.run is None and not ui.linked


def test_dual_gantry_timeline_and_lineage(window, qtbot):
    ui = install(window, dual)
    run = execute(qtbot, ui, {"target_brand": "kuka_krl"})
    assert ui.linked and run.status == "completed" and run.summary["program_count"] == 4
    st = window.station
    assert st.dual_solved.status == "CLEAR" and st.timeline.solved is st.dual_solved
    assert st.dual_solved.matches_source(window.project)
    for key in ("05", "06", "07", "08"):
        ui.topology.cards[key].click()
        assert not ui.charts.canvas.grab().isNull()
    canvas = ui.charts.canvas
    assert len(canvas.tiles) == 2
    for row in reversed(run.lineage):
        qtbot.mouseClick(canvas, Qt.LeftButton, pos=canvas.tiles[row.weld_id].center())
        assert row.weld_id == canvas.selected_id == window.active().id
        assert st.timeline.frame.arm_frames[row.robot_id].phase == "weld"
        assert len(row.exported_files) == 2 and row.verdict == "复检"
    window.set_agent_mode(False)
    assert st.dual_solved is st.timeline.solved and window.timeline_panel.strip.isVisible()


def test_obstacle_blocks_export_and_shows_diagnostic(window, qtbot):
    ui = install(window, lambda: t_joint(obstacle=True))
    run = execute(qtbot, ui)
    assert ui.linked and ui.topology.cards["07"].state == "failed" and ui.topology.cards["08"].state == "blocked"
    assert window.station.solved.status == "COLLISION" and window.station.rows
    assert run.summary["program_count"] == 0 and not run.steps["08"].outputs
    row, = run.lineage
    canvas = ui.charts.canvas
    assert row.verdict == "异常" and row.collision_count > 0
    r = canvas.tiles[row.weld_id]
    assert canvas.grab().toImage().pixelColor(r.left()+10, r.top()+10).name() == VERDICTS["异常"][1]
    assert not row.exported_files and "阻断" in ui.left.detail.toPlainText()


def test_history_plan_and_wrong_source_rejection(window, qtbot):
    ui = install(window)
    first = execute(qtbot, ui, {"target_brand": "fanuc_ls"})
    second = execute(qtbot, ui, {"target_brand": "abb_rapid"})
    p, solved = deepcopy(window.project), window.station.solved
    assert len(list_runs(ui.base_dir)) == 2
    ui.show_history(second.run_id)
    assert ui.history and ui.run.target_brand == "abb_rapid"

    def choose():
        d = QApplication.activeModalWidget()
        entries = d.findChild(QListWidget)
        entries.setCurrentItem(entries.findItems(first.run_id, Qt.MatchExactly)[0])
        d.accept()

    QTimer.singleShot(25, choose)
    ui.records.click()
    assert ui.history and ui.run == first and ui.charts.canvas.run == first
    assert "fanuc_ls" in ui.left.detail.toPlainText() and "历史" in ui.caption.text()
    ui.highlight(first.lineage[0].weld_id)
    assert window.project == p and window.station.solved is solved
    content = []

    def read_plan():
        d = QApplication.activeModalWidget()
        content.append(d.findChild(QTextBrowser).toPlainText())
        d.accept()

    QTimer.singleShot(25, read_plan)
    ui.brief.click()
    assert "05 + 06" in content[0] and "安全红线" in content[0] and "FANUC" in content[0]
    ui.return_current()
    assert ui.run is second and not ui.history and ui.linked

    def change(e):
        if e["type"] == "run_started":
            window.project.name = "并发修改禁止覆盖"

    ui.event_received.connect(change)
    execute(qtbot, ui)
    assert window.project.name == "并发修改禁止覆盖" and not ui.linked
    assert "保留当前工程" in window.log_box.toPlainText()


def test_pause_resume_cancel_and_fast_restart(window, qtbot):
    ui = install(window)
    original = deepcopy(window.project)
    events = []

    def steer(e):
        events.append(e["type"])
        if e["type"] == "run_paused":
            ui.pause.click()
        if e["type"] == "run_resumed":
            ui.stop.click()

    ui.event_received.connect(steer)
    with qtbot.waitSignal(ui.run_finished, timeout=30000):
        ui.start_run()
        ui.pause.click()
    ui.event_received.disconnect(steer)
    assert events.index("run_paused") < events.index("run_resumed") < events.index("run_cancelled")
    assert ui.run.status == "cancelled" and not ui.linked
    for _ in range(5):
        with qtbot.waitSignal(ui.run_finished, timeout=30000):
            ui.start_run()
            ui.stop.click()
        assert ui.worker is None and ui.run.status == "cancelled" and ui.run.summary["program_count"] == 0
    assert window.project == original and window.station.timeline.solved is None and not window.dirty


def test_close_while_paused_stops_worker(qtbot, tmp_path):
    for i in range(3):
        w = MainWindow()
        qtbot.addWidget(w)
        w.show()
        ui = install(w)
        ui.base_dir = tmp_path
        worker = ui.start_run()
        worker.pause()
        if i == 1:
            with qtbot.waitSignal(ui.event_received, check_params_cb=lambda e: e["type"] == "run_paused",
                                  timeout=15000):
                pass
        w.close()
        assert not worker.isRunning() and ui.worker is None
    assert len(list_runs(tmp_path)) == 3
    assert all(load_run(path, tmp_path).status == "cancelled" for path in list_runs(tmp_path))


def test_import_agents_stays_gui_free():
    subprocess.run([sys.executable, "-c", """
import sys
from weldstudio.agents import models, engine, nodes, store
assert not any(k.startswith(('Qt','PyQt','PySide','vtk','pyvista')) for k in sys.modules)
"""], check=True)


def test_icp_and_setup_binding_roundtrip(window, qtbot, tmp_path):
    from dataclasses import replace
    from weldstudio.core.models import uid
    from weldstudio.core.project_io import load_project

    p, geo, cloud = t_joint(scan=True)
    p.welds.append(replace(p.welds[0], name="背面", id=uid(), approach_dir=(0., -2**-.5, -2**-.5)))
    ui = install(window, lambda: (p, geo, cloud))
    run = execute(qtbot, ui, {"scan_points": cloud})
    assert ui.linked and run.steps["03"].metrics["fitness"] > .99
    assert run.steps["03"].metrics["translation_mm"][0] == pytest.approx(.3)
    assert p.active_setup_id == "SETUP1" and len(p.setups) == 2
    assert window.setup_combo.currentData() == p.active_setup_id
    ui.select_step("03")
    assert not ui.charts.canvas.grab().isNull()
    ui.select_step("04")
    assert not ui.charts.canvas.grab().isNull()
    window.set_agent_mode(False)
    window.path = tmp_path/"agent.weldproj"
    assert window.save()
    saved = load_project(window.path)
    assert saved.active_setup_id == "SETUP1" and saved.welds[0].settings == p.welds[0].settings
    window.set_agent_mode(True)
    assert ui.run is run and ui.linked
