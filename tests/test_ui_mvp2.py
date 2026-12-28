"""Native Qt / VTK acceptance with the six-axis example and real worker threads."""
from threading import Event
from time import monotonic, sleep

import numpy as np
import pytest
from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import QApplication, QFileDialog, QAbstractItemView

from weldstudio.app import scan_worker
from weldstudio.app.main_window import MainWindow
from weldstudio.app.viewport import RED
from weldstudio.core.models import PE_COLLISION, PE_JOINT_LIMIT, PE_NOT_CHECKED
from weldstudio.core.project_io import load_project


def pump(test, timeout=12.):
    deadline = monotonic()+timeout
    while not test():
        QApplication.processEvents()
        sleep(.01)  # let Python workers run between event dispatches
        assert monotonic() < deadline, "timed out waiting for workstation event"


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    w.setAttribute(Qt.WA_DontShowOnScreen, True)
    qtbot.addWidget(w, before_close_func=lambda widget: widget.modified(False))
    w.resize(1580, 1060)
    w.show()
    w.demo_robot()
    assert w.station.kin is not None and len(w.station.program.segments) == 5
    return w


def scan(w):
    w.actions_by_key["scan"].trigger()
    assert w.station.busy
    pump(lambda: not w.station.busy)
    assert w.station.solved is not None, w.log_box.toPlainText()
    return w.station.solved


def test_controls_lookup_save_and_reopen(window, tmp_path, monkeypatch):
    w = window
    assert w.viewport.robot_mode
    assert len(w.station.view.actors) == 15
    w.actions_by_key["generate"].trigger()
    s = scan(w)
    assert s.status == "CLEAR" and w.table.rowCount() == 5
    w.station.timeline.seek(4.2)
    dest = tmp_path/"robot.weldproj"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(dest), ""))
    w.actions_by_key["save"].trigger()
    assert load_project(dest) == w.project
    w.demo()
    assert not w.viewport.robot_mode and not w.station.kin and w.station.timeline.frame is None
    assert w.timeline_panel.isHidden()
    w.set_project(load_project(dest))
    assert w.station.timeline.solved is None
    assert scan(w).status == "CLEAR"


def test_scan_axis_and_table_driven_pose(window, qtbot):
    w, station = window, window.station
    fields = w.properties.fields
    assert scan(w).status == "CLEAR"
    for angle, expected in [(90., "COLLISION"), (0., "CLEAR")]:
        fields["axis_A1_0"].setValue(angle)
        assert station.solved is None and station.timeline.frame is None
        pump(lambda: station.solved is not None)
        assert station.solved.status == expected
        station.timeline.seek(station.solved.duration_s)
        matrix = station.view.actors["positioner:A1"][0].user_matrix
        assert matrix[1, 0] == pytest.approx(angle/90.)
    fields["work_angle_deg"].setValue(45.)
    fields["j2_lower"].setValue(-45.)
    pump(lambda: station.solved is not None)
    assert station.solved.report.code_counts == {PE_COLLISION: 45, PE_JOINT_LIMIT: 51}
    assert w.table.rowCount() == 96
    rows = [i for i, j in enumerate(station.rows) if j == 30]
    assert len(rows) == 6 and w.table.item(rows[0], 0).text().strip() == PE_JOINT_LIMIT
    item = w.table.item(rows[1], 0)
    assert item.text().strip() == PE_COLLISION
    w.table.scrollToItem(item, QAbstractItemView.PositionAtCenter)
    QApplication.processEvents()
    qtbot.mouseClick(w.table.viewport(), Qt.LeftButton, pos=w.table.visualItemRect(item).center())
    frame = station.timeline.frame
    assert frame.index == 30 and frame.status == "COLLISION" and not station.timeline.timer.isActive()
    for name, mat in frame.link_matrices.items():
        assert np.allclose(station.view.actors["link:"+name][0].user_matrix, mat)
    for key in ("link:wrist_roll", "torch:枪体", "torch:鹅颈"):
        assert station.view.actors[key][0].prop.color.hex_rgb.lower() == RED
    assert np.allclose(station.view.actors["torch:枪体"][0].user_matrix, frame.tcp_matrix)
    assert len(station.view.paths) and any(color == RED for _, _, color in station.view.paths)


def test_play_pause_scrub_step_loop_incremental(window, qtbot):
    w, panel = window, window.timeline_panel
    t = panel.timeline
    s = scan(w)
    actors = {k: v[0] for k, v in w.station.view.actors.items()}
    panel.play.click()
    pump(lambda: t.frame.t_s > .08)
    panel.pause.click()
    paused = t.frame.t_s
    qtbot.wait(90)
    assert not t.timer.isActive() and t.frame.t_s == paused
    panel.slider.setValue(panel.slider.maximum()//2)
    assert t.frame.t_s == pytest.approx(s.duration_s*.5) and t.frame.phase == "weld"
    spans = {seg.phase: (end_s - start_s, x1 - x0) for _, seg, start_s, end_s, x0, x1 in panel.strip.segment_spans()}
    assert spans["weld"][0] > spans["approach"][0] and spans["weld"][1] > spans["approach"][1]
    assert abs(panel.strip._x_for_time(t.frame.t_s) - panel.strip.width() / 2) <= 2
    assert not panel.strip.grab().isNull()
    previous = t.frame.t_s
    panel.step.click()
    assert t.frame.t_s == next(f.t_s for f in s.frames if f.t_s > previous)
    panel.stop.click()
    assert t.frame.t_s == 0 and t.frame.phase == "home"
    panel.loop.setChecked(True)
    t.seek(s.duration_s-.01)
    panel.play.click()
    pump(lambda: t.frame.t_s < 1.)
    panel.pause.click()
    w.actions_by_key["show_robot"].trigger()
    assert not actors["link:waist"].visibility and actors["torch:喷嘴"].visibility
    w.actions_by_key["show_robot"].trigger()
    assert all(w.station.view.actors[k][0] is actor for k, actor in actors.items())
    assert actors["link:waist"].visibility


def test_cancel_during_real_worker_no_old_frames(window, monkeypatch):
    w, station = window, window.station
    scan(w)
    station.timeline.play()
    entered, release = Event(), Event()
    original = scan_worker.plan_program

    def planning(*args, **kwargs):
        notify = kwargs["progress_cb"]

        def after_segment(n, total):
            notify(n, total)
            if n == 2:
                entered.set()
                release.wait(4.)
        kwargs["progress_cb"] = after_segment
        return original(*args, **kwargs)

    monkeypatch.setattr(scan_worker, "plan_program", planning)
    w.actions_by_key["scan"].trigger()
    try:
        pump(entered.is_set)
        assert station.timeline.frame is None and not station.timeline.timer.isActive()
        assert not station.view.paths and w.table.rowCount() == 0
        w.actions_by_key["cancel_scan"].trigger()
    finally:
        release.set()
    pump(lambda: not station.busy)
    assert station.solved.cancelled and station.solved.report.code_counts == {PE_NOT_CHECKED: 37}
    assert station.timeline.solved is None and not w.timeline_panel.play.isEnabled()
    assert w.table.rowCount() == 37
    pump(lambda: not station.jobs.jobs)


def test_inflight_edit_rejects_late_result_and_uses_private_snapshot(window, monkeypatch):
    w, station = window, window.station
    pending, release = Event(), Event()
    original = scan_worker.plan_program
    calls = []
    old = []

    def planning(*args, **kwargs):
        calls.append((args[0], args[2], QThread.currentThread() == QApplication.instance().thread()))
        result = original(*args, **kwargs)
        if not pending.is_set():
            old.append(result)
            pending.set()
            release.wait(8.)
        return result

    monkeypatch.setattr(scan_worker, "plan_program", planning)
    w.actions_by_key["scan"].trigger()
    stale = station.jobs.current_version
    try:
        pump(pending.is_set)
        assert old[0].status == "CLEAR"
        w.properties.fields["work_angle_deg"].setValue(45.)
        assert station.jobs.current_version > stale
        assert not station.timeline.solved and not station.view.paths
        assert calls[0][0] is not w.project and calls[0][1] is not station.kin
        assert calls[0][0].welds[0].work_angle_deg == 68. and not calls[0][2]
        pump(lambda: station.solved is not None)
        current = station.solved
        assert current.status == "COLLISION" and w.table.rowCount() == 45
    finally:
        release.set()
    pump(lambda: not station.jobs.jobs)
    station.finished(stale, old[0])
    assert station.timeline.solved is current and station.solved is current
    assert w.table.rowCount() == 45 and not calls[1][2]


def test_empty_project_to_one_seam_program(window):
    w = window
    from weldstudio import EXAMPLES
    w.new()
    w.add_part(EXAMPLES/"t_joint_assembly.step")
    w.detect()
    assert len(w.project.welds) == 2
    w.actions_by_key["add_arm"].trigger()
    w.properties.fields["work_angle_deg"].setValue(68.)
    w.actions_by_key["generate_one"].trigger()
    assert len(w.station.program.segments) == 5 and len(w.project.welds) == 2
    assert scan(w).status == "CLEAR"
    w.remove_weld()
    assert not w.project.programs and not w.station.timeline.solved


def test_process_speed_invalidates_time_and_unreachable_hides_arm(window):
    w = window
    s = scan(w)
    process = next(p for p in w.project.settings if p.kind == "weld_process")
    w.select("setting", process)
    w.properties.fields["speed_mm_s"].setValue(24.)
    assert w.station.solved is None
    pump(lambda: w.station.solved is not None)
    assert w.station.solved.duration_s == pytest.approx(s.duration_s-12.5)
    for point in w.project.welds[0].points:
        point.xyz = (point.xyz[0]+2500., *point.xyz[1:])
    w.geometry_changed()
    pump(lambda: w.station.solved is not None)
    assert w.station.solved.status == "NOT_CHECKED"
    w.station.locate(0)
    assert w.station.timeline.frame.joints_deg is None
    actors = w.station.view.actors
    assert not actors["link:waist"][0].visibility and not actors["torch:喷嘴"][0].visibility
