"""M7 uses only shipped CAD/URDF and an empty component library."""
from copy import deepcopy
from dataclasses import replace
from time import sleep

import numpy as np
import pytest
from PySide6.QtCore import Qt

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.app.workcell_wizard import WorkcellWizardDialog
from weldstudio.cad.importer import import_part
from weldstudio.collision.scene import _fixture_mesh, build_world, check_world
from weldstudio.core.models import Project, WeldError, uid
from weldstudio.core.project_io import load_project, save_project, validate_project
from weldstudio.robot import load_robot
from weldstudio.robot.layout import (SIDES, assess_table_and_parts_reach, bearing_surface,
                                    center_on_table, compute_reach_envelope, place_robot_relative_to_table,
                                    recompute_recommended_station, rotate_part_90, snap_to_table)
from weldstudio.robot.platforms import ENV_TABLE, ENV_RISERS, ENV_PEDESTAL, build_stable_workcell
from weldstudio.welds.creator import from_polyline

TEE = EXAMPLES/"t_joint_assembly.step"


def station():
    sample = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    p = Project(robots=sample.robots, assets=sample.assets, cell=sample.cell)
    return p, load_robot(p.robots[0], p.assets)


def mesh(p, key):
    f = next(f for f in p.fixtures if f.id == key)
    return _fixture_mesh(f, p.assets).apply_transform(np.reshape(f.placement, (4, 4)))


def pose(x, y, z):
    matrix = np.eye(4)
    matrix[:3, 3] = (x, y, z)
    return tuple(matrix.ravel().tolist())


@pytest.mark.parametrize("preset,dims", [
    ("table_compact", (900, 700, 750)), ("table_standard", (1500, 1200, 750)),
    ("table_heavy", (2400, 1600, 650)), ("table_adaptive", (900, 700, 750)),
    ("table_custom", (1310, 1020, 712.25)),
])
@pytest.mark.parametrize("risers", [False, True])
def test_empty_template(preset, dims, risers, tmp_path):
    p, k = station()
    assert bearing_surface(p) == ((0., 0.), 0., None, None)
    r = place_robot_relative_to_table(p, {}, k, table_preset=preset, custom_table_mm=dims, add_risers=risers)
    assert not p.parts and not p.welds and not p.programs
    table = mesh(p, ENV_TABLE)
    assert tuple(table.extents) == dims
    assert table.bounds[1, 2] == (-60 if risers else 0)
    assert table.bounds[0, 2] == r["floor_z"] == mesh(p, ENV_PEDESTAL).bounds[0, 2]
    center, top, _, holder = bearing_surface(p)
    assert center == (0., 0.) and top == 0. and not holder.holds
    assert holder.id == (ENV_RISERS if risers else ENV_TABLE)
    if risers:
        assert mesh(p, ENV_RISERS).bounds[0, 2] == table.bounds[1, 2]
    path = tmp_path/"空站.weldproj"
    save_project(p, path)
    restored = load_project(path)
    assert restored == p and bearing_surface(restored) == bearing_surface(p)
    assert not check_world(build_world(p, k.model, k, k.model.joint_zeros))


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("lateral", [0., -170.])
def test_face_center_and_floor(side, lateral):
    p, k = station()
    place_robot_relative_to_table(p, {}, k, side=side, clearance_mm=245., lateral_offset_mm=lateral,
                                  auto_base_z=False, base_z_mm=42.125)
    base = np.reshape(k.model.base_matrix, (4, 4))
    np.testing.assert_allclose(base[:3, :3].T @ base[:3, :3], np.eye(3), atol=1e-12, rtol=0)
    assert np.linalg.det(base[:3, :3]) == pytest.approx(1.)
    xy = base[:2, 3]
    np.testing.assert_allclose(base[:2, 0], -xy/np.linalg.norm(xy), atol=1e-12, rtol=0)
    assert base[2, 3] == 42.125
    assert xy @ SIDES[side] == 245.+(350 if side in ("front", "back") else 450)
    table, pedestal = mesh(p, ENV_TABLE).bounds, mesh(p, ENV_PEDESTAL).bounds
    assert table[0, 2] == pedestal[0, 2]
    assert np.maximum(table[0]-pedestal[1], pedestal[0]-table[1])[:2].max() > 0


@pytest.mark.parametrize("options", [
    dict(side="diagonal"), dict(clearance_mm=50.), dict(lateral_offset_mm=float("inf")),
    dict(auto_base_z=False, base_z_mm=-800.), dict(table_preset="table_custom", custom_table_mm=(0, 10, 20)),
    dict(table_preset="table_custom", custom_table_mm=(1500, float("nan"), 750)),
])
def test_reject_invalid_layout_before_editing(options):
    p, k = station()
    before = deepcopy(p)
    with pytest.raises(WeldError):
        place_robot_relative_to_table(p, {}, k, **options)
    assert before == p


@pytest.mark.parametrize("axis", "xyz")
def test_assembly_snap_and_individual_turn(axis):
    p = Project()
    table = build_stable_workcell(p, {}, add_risers=True, anchor=(106., -54., 217.))
    part, g = import_part(TEE)
    a = replace(part, matrix=pose(25600., -3300., 38900.))
    b = replace(a, id=uid(), matrix=pose(25910., -3300., 38900.))
    p.parts = [a, b]
    geo = {a.id: g, b.id: g}
    holder = table["risers"]
    holder.holds = ("stale",)
    coords = [(25600., -3300., 38900.), (25625., -3300., 38900.)]
    one = from_polyline("one", coords, part_id=a.id)
    pair = replace(deepcopy(one), id=uid(), part_ids=(a.id, b.id))
    csv = from_polyline("csv", coords)
    p.welds = [one, pair, csv]
    slide = snap_to_table(p, geo)
    assert slide.shift_mm[:2] == (0., 0.) and slide.after_bounds[0][2] == 217.
    result = center_on_table(p, geo)
    assert holder.holds == (a.id, b.id) and not table["table"].holds
    assert result.after_bounds[0][2] == 217.
    np.testing.assert_allclose(np.mean(result.after_bounds, axis=0)[:2], (106., -54.))
    assert one.points == pair.points and not pair.needs_recompute and csv.points[0].xyz == coords[0]
    old = np.reshape(a.matrix, (4, 4))
    xyz = one.points[0].xyz
    before = g.world_mesh(a).bounds.mean(0)
    rotate_part_90(p, geo, a, axis)
    after = g.world_mesh(a).bounds
    np.testing.assert_allclose(before[:2], after.mean(0)[:2], atol=1e-6, rtol=0)
    assert abs(after[0, 2]-217.) <= 1e-6
    delta = np.reshape(a.matrix, (4, 4)) @ np.linalg.inv(old)
    np.testing.assert_allclose(delta @ np.r_[xyz, 1.], np.r_[one.points[0].xyz, 1.], atol=1e-9)
    assert not one.needs_recompute and pair.needs_recompute
    assert csv.points[0].xyz == coords[0] and set(holder.holds) == {a.id, b.id}


def test_reference_circles_and_station_recalculation():
    p, k = station()
    m = np.eye(4)
    m[:3, 3] = (30., -200., -5.)
    e = compute_reach_envelope(k, 0., base_matrix=m)
    assert e.shoulder_world_mm == (30., -200., 225.)
    assert e.dz_mm == -225. and e.max_radius_mm == pytest.approx(np.sqrt(k.reach_mm**2-225**2))
    assert 0 < e.dead_radius_mm < e.sweet_inner_mm < e.sweet_outer_mm < e.max_radius_mm
    outside = compute_reach_envelope(k, 225.+k.reach_mm+1., base_matrix=m)
    assert outside.max_radius_mm == outside.sweet_inner_mm == outside.sweet_outer_mm == 0.
    place_robot_relative_to_table(p, {}, k, table_preset="custom", custom_table_mm=(1000, 850, 700))
    part, g = import_part(TEE)
    p.parts = [part]
    part.matrix = pose(125., -165., 12.)
    geo = {part.id: g}
    result = recompute_recommended_station(p, geo, k)
    assert result["table_dims_mm"] == (1000, 850, 700)
    assert result["side"] == "front" and result["lateral_offset_mm"] == 125.
    assert result["assessment"]["parts"][part.id]["on_table"]
    part.matrix = pose(5000., 200., 12.)
    assessment = assess_table_and_parts_reach(p, geo, k)
    assert not assessment["parts"][part.id]["center_in_reach"]
    assert "超出台面" in assessment["status"] and "F8" in assessment["disclaimer"]


@pytest.fixture
def win(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("WELDSTUDIO_COMPONENT_DIR", str(tmp_path/"empty"))
    w = MainWindow()
    qtbot.addWidget(w, before_close_func=lambda obj: obj.modified(False))
    w.setAttribute(Qt.WA_DontShowOnScreen)
    w.resize(1650, 1050)
    w.show()
    return w


def wizard(win):
    dlg = WorkcellWizardDialog(win)
    dlg.setAttribute(Qt.WA_DontShowOnScreen)
    dlg.show()
    assert dlg.robot_combo.count() == 1 and dlg.robot_combo.currentData() == "weld6_demo"
    return dlg


def test_wizard_cad_file_custom_supports_and_atomic_errors(win):
    assert win.actions_by_key["workcell_wizard"].shortcut().toString() == "Ctrl+Shift+W"
    dlg = wizard(win)
    dlg.robot_search.setText("absent")
    assert not dlg.create_button.isEnabled()
    dlg.robot_search.clear()
    dlg.table_combo.setCurrentIndex(dlg.table_combo.findData("table_custom"))
    for box, value in zip(dlg.dimensions, (1080, 910, 800)):
        box.setValue(value)
    dlg.risers.setChecked(True)
    dlg.side.setCurrentIndex(dlg.side.findData("right"))
    dlg.auto.setChecked(False)
    dlg.clearance.setValue(50)
    assert not dlg.create_button.isEnabled() and not win.project.robots
    dlg.clearance.setValue(250)
    dlg.part_mode.setCurrentIndex(dlg.part_mode.findData("file"))
    assert not dlg.create_button.isEnabled()
    dlg.part_path.setText(str(TEE))
    assert "台面内" in dlg.summary.text()
    dlg.create_button.click()
    assert win.viewport.floor_z == -860 and win.station.kin
    part, = win.project.parts
    assert bearing_surface(win.project).holder_fixture.holds == (part.id,)
    assert win.properties.fields["Z"].value() == 12
    for name in ("rotate_x", "rotate_y", "rotate_z", "snap_to_table", "center_on_table"):
        win.properties.fields[name].click()
        bounds = win.geometry[part.id].world_mesh(part).bounds
        assert abs(bounds[0, 2]) <= 1e-6
        for key, value in zip("XYZ", part.matrix[3:12:4]):
            assert win.properties.fields[key].value() == pytest.approx(value, abs=1e-4)
    assert "底面高差" in win.log_box.toPlainText()
    original = deepcopy(win.project)
    with pytest.raises(WeldError):
        win.build_workcell_from_spec(clearance_mm=1.)
    assert win.project == original


def test_current_parts_and_cad_guides(win):
    win.add_part(TEE)
    win.setup_stable_workcell()
    win.detect()
    p = win.project
    assert win.viewport.frame_actors and not win.viewport.reach_actors
    win.actions_by_key["show_frames"].trigger()
    assert not any(a.GetVisibility() for a in win.viewport.frame_actors)
    win.actions_by_key["show_frames"].trigger()
    win.build_workcell_from_spec(part_mode="current")
    assert win.project is not p and len(win.project.parts) == 1 and len(win.project.welds) == 2
    assert not win.project.programs and not win.correction and win.station.solved is None
    win.build_workcell_from_spec()
    assert not win.project.parts and not win.project.welds and not win.project.programs


@pytest.mark.parametrize("turn", [False, True])
def test_template_reopen_center_turn_f6_f8(win, qtbot, tmp_path, turn):
    dlg = wizard(win)
    dlg.create_button.click()
    assert not win.project.parts and not win.project.welds and len(win.project.fixtures) == 2
    validate_project(win.project)
    win.path = tmp_path/"template.weldproj"
    assert win.save()
    saved = win.project
    win.set_project(load_project(win.path), win.path)
    assert win.project == saved
    v = win.viewport
    assert len(v.reach_actors) == 4 and v.frame_actors
    assert [a.GetInput() for a in v.frame_actors if hasattr(a, "GetInput") and "Table" in str(a.GetInput())]
    for key, group in (("show_frames", v.frame_actors), ("show_reach", v.reach_actors)):
        assert win.actions_by_key[key].isChecked()
        assert all(not actor.GetPickable() and actor.GetVisibility() for actor in group)
        for state in (False, True):
            if turn:
                win.actions_by_key[key].trigger()
            else:
                win.actions_by_key[key].setChecked(state)
            assert all(bool(actor.GetVisibility()) is state for actor in group)
    win.add_part(TEE)
    win.properties.fields["center_on_table"].click()
    if turn:
        win.properties.fields["rotate_z"].click()
        assert win.properties.fields["Rz"].value() == 90.
    assert bearing_surface(win.project).holder_fixture.holds == (win.project.parts[0].id,)
    win.actions_by_key["detect"].trigger()
    assert len(win.project.welds) == 2
    win.actions_by_key["scan"].trigger()

    def finished():
        sleep(.01)
        return not win.station.busy

    qtbot.waitUntil(finished, timeout=60000)
    assert win.station.solved, win.log_box.toPlainText()
    assert win.station.solved.status == "CLEAR" and all(f.status == "CLEAR" for f in win.station.solved.frames)
    assert win.table.rowCount() == 9
    win.select("part", win.project.parts[0])
    win.properties.fields["rotate_z"].click()
    assert win.station.solved is None
    win.station.timer.stop()
