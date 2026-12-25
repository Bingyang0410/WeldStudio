"""Tests for 3D weld-click <-> tree/properties sync and one-click similar-weld filtering."""
import numpy as np
import pytest
from PySide6.QtCore import Qt

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.core.models import WeldPoint, WeldSeam
from weldstudio.welds.classify import classify_weld, find_similar_welds


def _seam(name, p0, p1, approach=(0., 0., 1.), groove=90.):
    d = np.asarray(p1, float) - np.asarray(p0, float)
    d = tuple((d / max(float(np.linalg.norm(d)), 1e-12)).tolist())
    pts = [
        WeldPoint(xyz=tuple(p0), direction=d, groove_angle_deg=groove, approach_dir=approach),
        WeldPoint(xyz=tuple(p1), direction=d, groove_angle_deg=groove, approach_dir=approach),
    ]
    return WeldSeam(name=name, points=pts, approach_dir=approach, group="默认", part_id="p1")


def _display_point(viewport, xyz):
    r = viewport.renderer
    r.SetWorldPoint(float(xyz[0]), float(xyz[1]), float(xyz[2]), 1.)
    r.WorldToDisplay()
    x, y, _ = r.GetDisplayPoint()
    return x, y


@pytest.fixture
def window(qtbot):
    w = MainWindow()
    qtbot.addWidget(w, before_close_func=lambda widget: widget.modified(False))
    w.setAttribute(Qt.WA_DontShowOnScreen, True)
    w.resize(1520, 960)
    w.show()
    qtbot.wait(120)
    return w


def test_find_similar_welds_pure_algorithm():
    # 4 short 10 mm 135-deg chamfer false seams (mixed PB/PC),
    # 2 short 10 mm 90-deg seams, 2 long 600 mm PB seams, 2 long 600 mm PD seams.
    false_seams = [
        _seam("F1", (0, 0, 0), (10, 0, 0), (0, 0, 1), 135.),
        _seam("F2", (100, 0, 0), (110.2, 0, 0), (0, 0, 1), 134.),
        _seam("F3", (200, 0, 0), (210, 0, 0), (0, 1, 0), 135.),
        _seam("F4", (300, 0, 0), (309.8, 0, 0), (1, 0, 0), 136.),
    ]
    short_90 = [
        _seam("S1", (0, 50, 0), (10, 50, 0), (0, 0, 1), 90.),
        _seam("S2", (50, 50, 0), (60, 50, 0), (0, 0, 1), 90.),
    ]
    real_pb = [
        _seam("R1", (0, 100, 0), (600, 100, 0), (0, 0, 1), 90.),
        _seam("R2", (0, 200, 0), (605, 200, 0), (0, 0, 1), 90.),
    ]
    real_pd = [
        _seam("D1", (0, 300, 0), (600, 300, 0), (0, 0, -1), 90.),
        _seam("D2", (0, 400, 0), (600, 400, 0), (0, 0, -1), 90.),
    ]
    all_welds = false_seams + short_90 + real_pb + real_pd
    cls = {w.id: classify_weld(w, all_welds=all_welds) for w in all_welds}

    same_type = find_similar_welds(false_seams[0], all_welds, cls, mode="same_size_and_type")
    assert [w.name for w in same_type] == ["F1", "F2", "F3", "F4"]

    same_len = find_similar_welds(false_seams[0], all_welds, cls, mode="same_length")
    assert [w.name for w in same_len] == ["F1", "F2", "F3", "F4", "S1", "S2"]

    same_pos_size = find_similar_welds(false_seams[0], all_welds, cls, mode="same_position_and_size")
    assert [w.name for w in same_pos_size] == ["F1", "F2"]

    same_pos = find_similar_welds(real_pd[0], all_welds, cls, mode="same_position")
    assert [w.name for w in same_pos] == ["D1", "D2"]


def test_3d_click_weld_syncs_tree_and_properties_in_cad_mode(window):
    w = window
    w.add_part(EXAMPLES / "t_joint_assembly.step")
    w.actions_by_key["detect"].trigger()
    assert len(w.project.welds) == 2
    first, second = w.project.welds

    # Switch away from welds, then click the second weld directly in 3D.
    w.select("cell", None)
    assert w.active() is None

    mid = np.mean([p.xyz for p in second.points], axis=0)
    dx, dy = _display_point(w.viewport, mid)
    w.viewport.pick_at(dx, dy)

    assert w.active() is second
    assert w.tree.currentItem() is w.weld_items[second.id]
    assert w.weld_items[second.id].isSelected()
    assert w.properties.fields["name"].text() == second.name

    # Disabled welds remain clickable in 3D so users can inspect or re-enable them.
    w.set_weld_enabled(first, False)
    w.select("cell", None)
    mid_first = np.mean([p.xyz for p in first.points], axis=0)
    dx1, dy1 = _display_point(w.viewport, mid_first)
    w.viewport.pick_at(dx1, dy1)
    assert w.active() is first
    assert w.tree.currentItem() is w.weld_items[first.id]


def test_3d_click_weld_syncs_in_robot_workstation_mode(window):
    w = window
    w.demo_robot()
    extra = _seam("W002", (-100, 120, 0), (100, 120, 0), (0, 0, 1), 90.)
    w.append_welds([extra])
    w.select("cell", None)
    assert w.active() is None

    mid = np.mean([p.xyz for p in extra.points], axis=0)
    dx, dy = _display_point(w.viewport, mid)
    w.viewport.pick_at(dx, dy)

    assert w.active() is extra
    assert w.tree.currentItem() is w.weld_items[extra.id]
    assert w.station.view.active_weld_id == extra.id


def test_one_click_batch_cancel_restore_select_and_delete_similar_welds(window):
    w = window
    w.add_part(EXAMPLES / "t_joint_assembly.step")
    false_seams = [
        _seam("N1", (0, 0, 0), (10, 0, 0), (0, 0, 1), 135.),
        _seam("N2", (40, 0, 0), (50, 0, 0), (0, 0, 1), 135.),
        _seam("N3", (80, 0, 0), (90, 0, 0), (0, 1, 0), 135.),
    ]
    short_90 = [_seam("S1", (0, 30, 0), (10, 30, 0), (0, 0, 1), 90.)]
    real_seams = [_seam("M1", (0, 80, 0), (300, 80, 0), (0, 0, 1), 90.)]
    w.append_welds(false_seams + short_90 + real_seams)

    # Select one 10 mm 135° false seam and one-click disable all same-size-same-type candidates.
    w.select("weld", false_seams[0])
    assert "3 条" in w.properties.fields["toggle_similar_welds"].text()
    w.properties.fields["toggle_similar_welds"].click()
    assert all(not s.enabled for s in false_seams)
    assert short_90[0].enabled and real_seams[0].enabled

    # One-click restore via the toggled button.
    assert "恢复启用" in w.properties.fields["toggle_similar_welds"].text()
    w.properties.fields["toggle_similar_welds"].click()
    assert all(s.enabled for s in false_seams)

    # Select all similar welds in the tree.
    w.properties.fields["select_similar_welds"].click()
    selected_refs = {it.model_ref[1].name for it in w.tree.selectedItems() if getattr(it, "model_ref", None)}
    assert selected_refs == {"N1", "N2", "N3"}

    # Disable all same-length candidates (3 false + 1 short_90 = 4), leaving 300 mm real seam enabled.
    w.properties.fields["disable_same_length"].click()
    assert all(not s.enabled for s in false_seams + short_90)
    assert real_seams[0].enabled

    # Permanently delete all same-size-same-type false seams in one click.
    w.select("weld", false_seams[0])
    w.properties.fields["delete_similar_welds"].click()
    assert [s.name for s in w.project.welds] == ["S1", "M1"]
