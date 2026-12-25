"""Native Qt/VTK integration without a visible desktop window."""
import pytest
from PySide6.QtCore import Qt, QPoint
from PySide6.QtWidgets import QFileDialog

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.core.project_io import load_project


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w, before_close_func=lambda widget: widget.modified(False))
    w.setAttribute(Qt.WA_DontShowOnScreen, True)
    w.resize(1520, 960)
    w.show()
    qtbot.wait(150)
    return w


def test_demo_and_controls(window, qtbot):
    w = window
    assert "demo" not in w.actions_by_key and "demo_robot" not in w.actions_by_key
    menu_texts = [a.text() for m in w.menuBar().actions() if m.menu() for a in m.menu().actions()]
    assert "内置示例" not in menu_texts and "载入机器人工作站示例" not in menu_texts
    w.demo()
    assert w.active().name == "W001"
    w.actions_by_key["check"].trigger()
    assert w.table.rowCount() == 12 and w.tabs.currentIndex() == 1
    assert len(w.viewport.tools) == 3
    assert w.viewport.grab().width() >= 600
    qtbot.mouseClick(w.table.viewport(), Qt.LeftButton, pos=w.table.visualItemRect(w.table.item(0, 0)).center())
    assert w.sample == 7
    w.properties.fields["work_angle_deg"].setValue(68)
    assert not w.reports and not w.table.rowCount()
    qtbot.mouseClick(w.steps[3], Qt.LeftButton)
    assert w.reports and all(r.status == "CLEAR" for r in w.reports.values())
    w.actions_by_key["show_torch"].trigger()
    assert not w.viewport.tools
    w.actions_by_key["flip"].trigger()
    assert w.active().points[0].xyz == (150, -5, 0)
    assert not w.reports
    w.actions_by_key["delete"].trigger()
    assert len(w.project.welds) == 1


def test_controls_and_package(window, tmp_path, monkeypatch):
    w = window
    w.add_part(EXAMPLES/"t_joint_assembly.step")
    w.actions_by_key["detect"].trigger()
    w.actions_by_key["detect"].trigger()
    assert len(w.project.welds) == 2
    w.new_setting("weld_process", name="MIG")
    settings = w.properties.fields
    settings["voltage_v"].setValue(26)
    settings["weave"].setChecked(True)
    assert w.project.settings[-1].weave and w.project.settings[-1].voltage_v == 26
    w.first_weld()
    w.properties.fields["weld_process"].setCurrentText("MIG")
    assert w.active().settings["weld_process"] == "MIG"
    w.new_setting("weld_process", w.project.settings[-1], "MIG-2")
    assert w.project.welds[0].settings["weld_process"] == "MIG-2"
    w.drop_setting(w.project.settings[-1])
    assert w.project.welds[0].settings["weld_process"] == "默认"
    w.tree.topLevelItem(1).child(0).setCheckState(0, Qt.Unchecked)
    assert not w.project.parts[0].visible and not w.viewport.parts
    w.tree.topLevelItem(1).child(0).setCheckState(0, Qt.Checked)
    assert w.viewport.parts
    file = tmp_path/"saved.weldproj"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(file), ""))
    w.actions_by_key["save"].trigger()
    assert load_project(file) == w.project


def test_pick_edge_and_face(window, qtbot):
    w = window
    w.add_part(EXAMPLES/"t_joint_assembly.step")
    v = w.viewport
    v.orient("top")
    qtbot.wait(100)
    pid = w.project.parts[0].id
    _, data, edges = v.parts[pid]
    assert len(data["face_id"]) == 36
    assert len(edges["edge_id"]) == 36

    def click(x, y):
        v.renderer.SetWorldPoint(x, y, 0, 1)
        v.renderer.WorldToDisplay()
        dx, dy, _ = v.renderer.GetDisplayPoint()
        scale = v.devicePixelRatioF()
        point = QPoint(round(dx/scale), v.height()-1-round(dy/scale))
        qtbot.mouseClick(v, Qt.LeftButton, pos=point)
        qtbot.wait(30)

    w.pick_mode.setCurrentIndex(1)
    click(0, 50)
    assert v.selection and v.selection[:2] == (pid, "face")
    assert v.overlay.GetActors().GetNumberOfItems() == 1
    w.pick_mode.setCurrentIndex(0)
    click(0, 94)
    assert v.selection and v.selection[:2] == (pid, "edge")
    qtbot.mouseClick(w.create_button, Qt.LeftButton)
    assert w.active().length == pytest.approx(300)
    assert w.active().part_id == pid


def test_cell_and_csv(window, monkeypatch, tmp_path):
    w = window
    w.properties.fields["length_mm"].setValue(188)
    assert w.project.cell.length_mm == 188
    file = tmp_path/"out.csv"
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(EXAMPLES/"sample_welds.csv"), ""))
    w.actions_by_key["csv"].trigger()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(file), ""))
    w.actions_by_key["export"].trigger()
    assert file.read_bytes() == (EXAMPLES/"sample_welds.csv").read_bytes()
