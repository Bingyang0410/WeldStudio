"""Real offscreen Qt, worker isolation and export gating for 3d."""
from copy import deepcopy
import json
from time import monotonic, sleep

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QFileDialog

from weldstudio import EXAMPLES
from weldstudio.app.correction_dialog import CorrectionDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.core.models import Fixture, PassSpec, WeldError
from weldstudio.correction import manual_correction, save_offsets_csv, load_offsets_csv
from weldstudio.correction.common import matrix
from weldstudio.trajectory.program import make_program


def pump(condition, timeout=35.):
    end = monotonic()+timeout
    while not condition():
        QApplication.processEvents()
        sleep(.012)
        assert monotonic() < end, "Qt worker timed out"


@pytest.fixture
def window(qtbot):
    win = MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen)
    win.resize(1860, 1220)
    qtbot.addWidget(win, before_close_func=lambda w: w.modified(False))
    win.show()
    return win


def test_xcaf_actions_circle_no_duplicates(window, monkeypatch):
    win = window
    path = EXAMPLES/"pipe_plate_assembly.step"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), "STEP"))
    win.actions_by_key["xcaf"].trigger()
    assert [p.name for p in win.project.parts] == ["base_plate", "vertical_pipe"]
    assert len(win.viewport.parts) == win.tree.topLevelItem(1).childCount() == 2
    win.actions_by_key["advanced"].trigger()
    weld = win.active()
    assert weld.part_ids == tuple(p.id for p in win.project.parts)
    assert len(weld.points) == 52 and weld.points[0] == weld.points[-1]
    assert win.viewport.overlay.GetActors().GetNumberOfItems() >= 5
    assert win.detect_advanced_seams() == []
    assert len(win.project.welds) == 1


def test_background_angle_search_and_clean_export(window, tmp_path):
    w = window
    w.demo_robot()
    w.properties.fields["work_angle_deg"].setValue(45.)
    pump(lambda: w.station.solved is not None)
    assert w.station.solved.status == "COLLISION"
    w.actions_by_key["optimize"].trigger()
    assert w.station.busy and w.station.solved is None
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        w.export_robot_program(tmp_path/"premature.ls")
    pump(lambda: not w.station.busy)
    result = w.station.last_optimization
    assert result.feasible and w.station.solved.status == "CLEAR"
    assert w.active().work_angle_deg == result.work_angle_deg != 45.
    assert w.active().travel_angle_deg == result.travel_angle_deg
    assert "12 → 0" in w.operation_note.text() and "寻优通过" in w.log_box.toPlainText()
    assert w.export_robot_program(tmp_path/"accepted.ls").is_complete


def test_cancel_optimization_does_not_change_inputs(window):
    w = window
    w.demo_robot()
    original = deepcopy(w.active())
    w.optimize_selected_weld_angles()
    w.station.cancel()
    pump(lambda: not w.station.busy)
    assert w.active() == original and w.station.solved is None
    assert not w.station.view.paths and w.table.rowCount() == 0


@pytest.mark.parametrize("mode", ["manual", "touch", "icp"])
def test_actual_dialog_apply_clear_and_export(window, tmp_path, mode):
    w = window
    w.demo_robot()
    original = deepcopy(w.project)
    part = w.project.parts[0]
    dialog = CorrectionDialog(w)
    dialog.setAttribute(Qt.WA_DontShowOnScreen)
    dialog.show()
    dialog.mode.setCurrentIndex(dialog.mode.findData(mode))
    for box, value in zip(dialog.inputs, [5., -3.5, 2., 1.5, -2., 3.]):
        box.setValue(value)
    assert not dialog.apply_button.isEnabled()
    dialog.preview_button.click()
    pump(lambda: not dialog.busy)
    assert dialog.preview_result is not None, dialog.metrics.text()
    assert "置信度" in dialog.metrics.text() and "RMS" in dialog.metrics.text()
    assert len(dialog.matrix.text().splitlines()) == 4
    dialog.apply_button.click()
    assert w.station.busy and w.correction.method == mode
    pump(lambda: not w.station.busy)
    assert w.station.solved.status == "CLEAR", w.log_box.toPlainText()
    assert w.project == original and w.station.solved.correction == w.correction
    assert mode.upper() in w.operation_note.text()
    moved = w.station.view.actors["part:"+part.id][0].user_matrix
    assert np.allclose(moved, matrix(w.correction.offset_matrix) @ matrix(part.matrix))
    assert w.export_robot_program(tmp_path/"corrected.ls").is_complete
    report = json.loads(w.export_process_report(tmp_path/"corrected.json").text)
    assert report["correction"]["method"] == mode
    w.clear_sensor_correction()
    assert w.station.solved is None and w.correction is None
    pump(lambda: not w.station.busy)
    assert w.station.solved.status == "CLEAR" and len(w.station.solved.frames) == 42
    assert np.allclose(w.station.view.actors["part:"+part.id][0].user_matrix, matrix(part.matrix))


def test_named_offset_csv_and_versions(window, tmp_path, monkeypatch):
    w = window
    w.demo_robot()
    csv = tmp_path/"offsets.csv"
    save_offsets_csv({"*": manual_correction(1), "W001": manual_correction(2)}, csv)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(csv), "CSV"))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path/"again.csv"), "CSV"))
    d = CorrectionDialog(w)
    d.read_csv()
    d.target.setCurrentIndex(d.target.findData("W001"))
    assert d.inputs[0].value() == 2
    d.write_csv()
    assert load_offsets_csv(tmp_path/"again.csv") == load_offsets_csv(csv)
    first = w.apply_sensor_correction(manual_correction(4.))
    d.preview()
    d.apply()
    assert w.station.jobs.current_version > first
    pump(lambda: not w.station.busy)
    assert w.station.solved.correction.offset_matrix[3] == 2
    assert w.station.solved.correction_weld_ids == (w.active().id,)
    with pytest.raises(WeldError, match="ERR_REFERENCE"):
        w.apply_sensor_correction(manual_correction(), target="missing")
    assert w.station.solved.correction == w.correction


def test_multipass_worker_expands_once_and_reports_rrt(window):
    w = window
    w.demo_robot()
    p = w.project
    mat = np.eye(4)
    mat[:3, 3] = [-84., 26., 180.]
    p.fixtures.append(Fixture("高挡板", (), dict(kind="box", size_mm=[52., 32., 340.]),
                              tuple(mat.ravel().tolist()), id="barrier"))
    p.settings[0].passes = (PassSpec("root"), PassSpec("fill", 1.5, 2., 1., 1., 10.))
    p.programs = [make_program(p, p.robots[0], p.welds)]
    w.set_project(p)
    w.station.start()
    pump(lambda: not w.station.busy)
    assert w.station.solved.status == "CLEAR" and len(w.station.solved.program.segments) == 9
    assert w.station.solved.transitions_rrt == (1,)
    assert "RRT-Connect 已绕障" in w.log_box.toPlainText()
