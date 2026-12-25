"""Regression tests for weld deletion UX and initial torch status visibility."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.app.workcell_wizard import WorkcellWizardDialog


def test_weld_single_multi_group_and_clear_deletion(qtbot):
    w = MainWindow()
    w.setAttribute(Qt.WA_DontShowOnScreen, True)
    qtbot.addWidget(w, before_close_func=lambda widget: widget.modified(False))

    assert w.tree.selectionMode() == QAbstractItemView.ExtendedSelection
    assert w.actions_by_key["delete"].shortcut().toString() == "Del"

    w.add_part(EXAMPLES / "t_joint_assembly.step")
    w.actions_by_key["detect"].trigger()
    assert len(w.project.welds) == 2

    # Delete via toolbar / Delete shortcut
    w.actions_by_key["delete"].trigger()
    assert len(w.project.welds) == 1

    # Re-detect to restore 2 welds, then test multi-select batch deletion
    w.actions_by_key["detect"].trigger()
    assert len(w.project.welds) == 2

    weld_items = []
    def collect(item):
        ref = getattr(item, "model_ref", None)
        if ref and ref[0] == "weld":
            weld_items.append(item)
        for i in range(item.childCount()):
            collect(item.child(i))

    for i in range(w.tree.topLevelItemCount()):
        collect(w.tree.topLevelItem(i))
    assert len(weld_items) == 2
    w.tree.clearSelection()
    for it in weld_items:
        it.setSelected(True)
    assert len(w._selected_welds()) == 2
    assert w.remove_weld() == 2
    assert len(w.project.welds) == 0

    # Re-detect in robot mode and verify clear_welds cleanly clears program & welds
    w.actions_by_key["detect"].trigger()
    w.add_arm()
    w.station.generate()
    assert len(w.project.welds) == 2 and w.station.program is not None
    assert w.clear_welds() == 2
    assert len(w.project.welds) == 0
    assert w.station.program is None


def test_initial_workcell_wizard_and_3d_torch_visibility(qtbot):
    w = MainWindow()
    w.setAttribute(Qt.WA_DontShowOnScreen, True)
    qtbot.addWidget(w, before_close_func=lambda widget: widget.modified(False))

    dlg = WorkcellWizardDialog(w, component_root=EXAMPLES / "_empty_")
    dlg.setAttribute(Qt.WA_DontShowOnScreen, True)
    qtbot.addWidget(dlg)

    assert dlg.draft is not None
    p, _, _, layout = dlg.draft
    assert "home_torch" in layout
    ht = layout["home_torch"]
    assert ht["status"] == "CLEAR"
    assert len(ht["tcp_xyz"]) == 3
    assert "CLEAR" in dlg.values[7].text()

    # Customize torch dimensions live in wizard
    dlg.torch_custom.setChecked(True)
    dlg.torch_length.setValue(185.0)
    dlg.torch_stickout.setValue(32.0)
    p2, _, _, layout2 = dlg.draft
    assert p2.cell.length_mm == 185.0
    assert p2.cell.stickout_clearance_mm == 32.0
    assert "185" in dlg.values[9].text() and "32" in dlg.values[9].text()

    # Install workcell and verify initial Home 3D torch marker & TCP triad are visible
    dlg.create()
    assert w.station.kin is not None and w.station.view is not None
    view = w.station.view
    assert view.marker.GetVisibility() == 1
    assert all(a.GetVisibility() == 1 for a in view.tcp_actors)
    assert view.tcp_label.GetVisibility() == 1

    # Toggling show_frames hides TCP triad; toggling back restores it
    w.actions_by_key["show_frames"].trigger()
    assert all(a.GetVisibility() == 0 for a in view.tcp_actors)
    assert view.tcp_label.GetVisibility() == 0
    w.actions_by_key["show_frames"].trigger()
    assert all(a.GetVisibility() == 1 for a in view.tcp_actors)
    assert view.tcp_label.GetVisibility() == 1
