"""Grounding uses only repository CAD, even for full Qt workstation tests."""
from copy import deepcopy

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import trimesh

from weldstudio import EXAMPLES
from weldstudio.cad.importer import import_assembly, import_part
from weldstudio.core.models import Project, WeldError
from weldstudio.core.project_io import load_project, save_project
from weldstudio.correction import manual_correction
from weldstudio.welds.creator import center_and_ground_parts, from_polyline, move_part
from weldstudio.welds.detector import detect_assembly_seams, detect_fillets

LAP = EXAMPLES/"two_part_lap_assembly.step"
TEE = EXAMPLES/"t_joint_assembly.step"


def remote(part, x=151000.):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", [17., 21., -42.], degrees=True).as_matrix()
    pose[:3, 3] = x, -3300., 38900.
    return tuple((pose @ np.reshape(part.matrix, (4, 4))).ravel().tolist())


def bounds(parts, geometry):
    boxes = np.array([geometry[p.id].world_mesh(p).bounds for p in parts])
    return np.array([boxes[:, 0].min(0), boxes[:, 1].max(0)])


def check_grounded(box):
    lo, hi = box
    np.testing.assert_allclose([*(lo[:2]+hi[:2])/2, lo[2]], 0, rtol=0, atol=1e-6)


def relative(parts):
    a, b = [np.reshape(p.matrix, (4, 4)) for p in parts]
    return np.linalg.inv(a) @ b


def coords(weld):
    return np.array([p.xyz for p in weld.points])


def test_ground_single_keeps_original_cad_and_world_csv():
    p, geo = import_part(TEE)
    p.matrix = remote(p, 25600.)
    geometry = {p.id: geo}
    roots = detect_fillets(geo, p)
    assert len(roots) == 2
    csv = from_polyline("world", [(1, 2, 3), (7, 8, 9)])
    project = Project(parts=[p], welds=[*roots, csv])
    original = deepcopy(project)
    before = bounds([p], geometry)
    result = center_and_ground_parts(project, geometry)
    after = bounds([p], geometry)
    check_grounded(after)
    assert result.part_ids == (p.id,) and not result.affected_weld_ids
    np.testing.assert_allclose(before, result.before_bounds, rtol=0, atol=1e-9)
    np.testing.assert_allclose(after, result.after_bounds, rtol=0, atol=1e-9)
    assert p.data == TEE.read_bytes() and csv == original.welds[-1]
    for root, old in zip(roots, original.welds):
        np.testing.assert_allclose(coords(root), coords(old)+result.shift_mm, atol=1e-9, rtol=0)
        assert not root.needs_recompute
    again = center_and_ground_parts(project, geometry)
    np.testing.assert_allclose(again.shift_mm, 0, rtol=0, atol=1e-9)


@pytest.mark.parametrize("path", [LAP, EXAMPLES/"pipe_plate_assembly.step"])
def test_ground_assembly_moves_cross_part_and_single_weld_once(path):
    parts, geometry, _ = import_assembly(path)
    for p in parts:
        p.matrix = remote(p)
    roots = detect_assembly_seams(parts, geometry)
    assert roots and all(len(w.part_ids) == 2 for w in roots)
    local = from_polyline("single", coords(roots[0]), part_id=parts[0].id)
    project = Project(parts=parts, welds=[*roots, local])
    before = deepcopy(project)
    result = center_and_ground_parts(project, geometry)
    check_grounded(bounds(parts, geometry))
    assert result.part_ids == tuple(p.id for p in parts)
    assert not result.affected_weld_ids
    np.testing.assert_allclose(relative(parts), relative(before.parts), atol=1e-9, rtol=0)
    for w, old in zip(project.welds, before.welds, strict=True):
        assert not w.needs_recompute
        np.testing.assert_allclose(coords(w), coords(old)+result.shift_mm, atol=1e-9, rtol=0)
        for point, original in zip(w.points, old.points, strict=True):
            np.testing.assert_allclose(point.direction, original.direction, atol=1e-9, rtol=0)
            if original.approach_dir is not None:
                np.testing.assert_allclose(point.approach_dir, original.approach_dir, atol=1e-9, rtol=0)


@pytest.mark.parametrize("hide", [True, False])
def test_partial_translation_invalidates_cross_part_welds(hide):
    parts, geometry, _ = import_assembly(LAP)
    for p in parts:
        p.matrix = remote(p)
    plate, rib = parts
    roots = detect_assembly_seams(parts, geometry)
    assert len(roots) == 4
    project = Project(parts=parts, welds=roots)
    rib.visible = not hide
    before = deepcopy(project)
    result = center_and_ground_parts(project, geometry, None if hide else [plate])
    check_grounded(bounds([plate], geometry))
    assert rib == before.parts[1] and result.part_ids == (plate.id,)
    assert result.affected_weld_ids == tuple(w.id for w in roots)
    assert all(w.needs_recompute and w.points == old.points for w, old in zip(roots, before.welds))
    center_and_ground_parts(project, geometry, parts=parts)
    assert all(w.needs_recompute for w in roots)


@pytest.mark.parametrize("case", ["invisible", "empty", "foreign", "duplicate", "missing", "empty_mesh", "nan"])
def test_invalid_inputs_do_not_move_any_part(case):
    parts, geometry, _ = import_assembly(LAP)
    project = Project(parts=parts, welds=detect_assembly_seams(parts, geometry))
    targets = None
    if case == "invisible":
        for p in parts:
            p.visible = False
    elif case == "empty":
        targets = []
    elif case == "foreign":
        targets = [parts[0], deepcopy(parts[1])]
    elif case == "duplicate":
        targets = [parts[0]]*2
    elif case == "missing":
        del geometry[parts[1].id]
    elif case == "empty_mesh":
        geometry[parts[1].id].mesh = trimesh.Trimesh()
    else:
        geometry[parts[1].id].mesh.vertices[0, 0] = np.nan
    before = deepcopy(project)
    with pytest.raises(WeldError, match="ERR_GEOMETRY" if case in ("empty_mesh", "nan") else "ERR_REFERENCE"):
        center_and_ground_parts(project, geometry, targets)
    assert project == before


@pytest.fixture
def win(qtbot):
    from PySide6.QtCore import Qt
    from weldstudio.app.main_window import MainWindow

    window = MainWindow()
    qtbot.addWidget(window, before_close_func=lambda w: w.modified(False))
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.show()
    return window


def test_part_panel_coordinates_menu_correction_and_roundtrip(win, tmp_path):
    win.add_part(TEE)
    part, = win.project.parts
    part.matrix = remote(part, 25600.)
    win.detect()
    win.select("part", part)
    win.apply_sensor_correction(manual_correction(3, -2, 4))
    win.modified(False)
    win.viewport.selection = (part.id, "edge", 1)
    win.create_button.setEnabled(True)
    assert win.properties.fields["X"].value() == 25600.
    win.properties.fields["ground_part"].click()
    assert win.dirty and win.viewport.selection is None and not win.create_button.isEnabled()
    assert win.correction is None and win.display_project() is win.project
    check_grounded(bounds([part], win.geometry))
    xyz = [win.properties.fields[key].value() for key in "XYZ"]
    np.testing.assert_allclose(xyz, part.matrix[3:12:4], atol=5e-5, rtol=0)
    log = win.log_box.toPlainText()
    assert "归零落台 · 共 1 件 · 位移" in log and "原包围盒" in log and "→ 归零后" in log
    action = win.actions_by_key["center_and_ground"]
    assert {a.text() for a in win.menuBar().actions() if a.menu() and action in a.menu().actions()} == {
        "文件", "工作站"}
    move_part(win.project, part, remote(part))
    action.trigger()
    check_grounded(bounds([part], win.geometry))
    path = tmp_path/"grounded.weldproj"
    save_project(win.project, path)
    restored = load_project(path)
    assert restored == win.project
    win.set_project(restored)
    check_grounded(bounds(restored.parts, win.geometry))
    win.detect()
    assert len(restored.welds) == 2


def test_assembly_buttons_distinguish_group_from_current(win):
    win.import_xcaf_assembly(LAP)
    for part in win.project.parts:
        part.matrix = remote(part)
    win.detect_advanced_seams()
    plate, rib = win.project.parts
    win.select("part", rib)
    original = relative(win.project.parts)
    win.properties.fields["ground_visible"].click()
    check_grounded(bounds(win.project.parts, win.geometry))
    np.testing.assert_allclose(relative(win.project.parts), original, rtol=0, atol=1e-9)
    assert len(win.project.welds) == 4 and not any(w.needs_recompute for w in win.project.welds)
    saved = plate.matrix
    win.properties.fields["ground_part"].click()
    check_grounded(bounds([rib], win.geometry))
    assert plate.matrix == saved and all(w.needs_recompute for w in win.project.welds)
    assert "4 条跨件焊缝须重新识别" in win.log_box.toPlainText()


def test_workstation_grounding_discards_clear_and_blocks_stale_export(win, qtbot, tmp_path):
    win.demo_robot()
    win.station.start()
    qtbot.waitUntil(lambda: win.station.solved is not None, timeout=30000)
    assert win.station.solved.status == "CLEAR"
    before = deepcopy(win.project)
    result = win.center_and_ground_parts()
    assert result.part_ids and win.station.solved is None and not win.table.rowCount()
    assert win.project.robots == before.robots and win.project.fixtures == before.fixtures
    check_grounded(bounds(win.project.parts, win.geometry))
    for p in win.project.parts:
        np.testing.assert_allclose(win.station.view.home[p.id], np.reshape(p.matrix, (4, 4)))
    path = tmp_path/"old.ls"
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        win.export_robot_program(path)
    assert not path.exists()
