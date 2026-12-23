"""M3 acceptance uses only source-controlled examples, no component library."""
from copy import deepcopy
from dataclasses import replace
import json
import struct

import numpy as np
import pytest
from PySide6.QtCore import Qt

from weldstudio import EXAMPLES
from weldstudio.app.cell_builder import CellBuilderDialog
from weldstudio.app.correction_dialog import CorrectionDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.cad.importer import import_assembly
from weldstudio.collision.scene import StaticScene
from weldstudio.core.models import PE_JOINT_LIMIT, PassSpec, Project, WeldError, WeldPoint, WeldSeam
from weldstudio.core.project_io import load_project, save_project
from weldstudio.correction import load_point_cloud, manual_correction, sample_cad_point_cloud
from weldstudio.correction.common import matrix
from weldstudio.robot.kinematics import residuals
from weldstudio.robot.mount import torch_mount
from weldstudio.welds.detector import detect_assembly_seams
from weldstudio.welds.editor import join_welds, split_weld, trim_weld


@pytest.fixture
def win(qtbot):
    window = MainWindow()
    window.setAttribute(Qt.WA_DontShowOnScreen)
    qtbot.addWidget(window, before_close_func=lambda w: w.modified(False))
    window.demo_robot()
    window.show()
    return window


def scan(win, qtbot, status="CLEAR"):
    win.actions_by_key["scan"].trigger()
    qtbot.waitUntil(lambda: not win.station.busy, timeout=60000)
    solved = win.station.solved
    assert solved and solved.status == status, win.log_box.toPlainText()
    return solved


def stale(win, tmp_path):
    assert win.dirty and win.station.solved is None
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        win.export_robot_program(tmp_path/"OLD.ls")
    assert not (tmp_path/"OLD.ls").exists()


def roundtrip(win, tmp_path):
    dest = tmp_path/"test.weldproj"
    save_project(win.project, dest)
    restored = load_project(dest)
    assert restored == win.project
    return restored


def test_pass_table_edit_move_remove_validation_and_program_safety(win, qtbot, tmp_path):
    scan(win, qtbot)
    setting = win.project.settings[0]
    win.select("setting", setting)
    editor = win.properties.pass_editor
    editor.add.click()
    stale(win, tmp_path)
    table = editor.table
    for j, text in enumerate(("hot", "2", "-1", "3", "-4", "5", "24", "155", "", "2.5")):
        if j != 8:
            table.item(0, j).setText(text)
    table.cellWidget(0, 8).setCurrentIndex(1)
    spec = PassSpec("hot", 2., -1., 3., -4., 5., 24., 155., True, 2.5)
    assert setting.passes == (spec,)
    for j, bad in ((0, ""), (1, "NaN"), (3, "23"), (5, "-1"), (6, "x"), (9, "-1")):
        table.item(0, j).setText(bad)
        assert setting.passes == (spec,) and "保留" in editor.message.text()
    table.item(0, 5).setText("")
    assert setting.passes[0].speed_mm_s is None
    assert win.station.program.segments[3].speed_mm_s == setting.speed_mm_s
    editor.add.click()
    assert len(win.station.program.segments) == 9
    editor.up.click()
    assert setting.passes[1].name == "hot"
    editor.down.click()
    assert setting.passes[0].name == "hot"
    editor.delete.click()
    editor.delete.click()
    assert setting.passes == () and len(win.station.program.segments) == 5
    assert all(s.pass_index is None for s in win.station.program.segments)
    with pytest.raises(WeldError, match="ERR_SCHEMA"):
        win.set_process_passes(setting, [PassSpec("bad", work_angle_delta_deg=25.)])
    assert setting.passes == ()
    roundtrip(win, tmp_path)


def test_pass_example_roundtrip_scan_and_all_exports(win, qtbot, tmp_path):
    win.select("setting", win.project.settings[0])
    editor = win.properties.pass_editor
    editor.example.click()
    assert editor.table.rowCount() == 3
    program = win.station.program
    assert [s.pass_index for s in program.segments] == [None]+[0]*4+[1]*4+[2]*4
    restored = roundtrip(win, tmp_path)
    win.set_project(restored)
    solved = scan(win, qtbot)
    assert len(solved.frames) == 146 and len(solved.program.segments) == 13
    ls = win.export_robot_program(tmp_path/"TRIPLE.ls").text
    assert ls.count("Arc Start") == ls.count("Arc End") == 3
    for ext in ("md", "json", "csv"):
        report = win.export_process_report(tmp_path/("passes."+ext)).text
        assert all(key in report for key in ("Root", "Fill", "Cap"))
        if ext == "json":
            assert [row["speed_mm_s"] for row in json.loads(report)["welds"]] == [12, 10, 8]
    win.select("setting", restored.settings[0])
    win.properties.pass_editor.table.item(2, 6).setText("25")
    stale(win, tmp_path)


def test_rebind_rebuilds_exact_pass_count_and_rejects_invalid_tilt(win, tmp_path):
    weld = win.active()
    win.new_setting("weld_process", name="三道")
    setting = win.selected[1]
    win.set_process_passes(setting, [PassSpec("Root"), PassSpec("Fill"), PassSpec("Cap", work_angle_delta_deg=4)])
    assert win.properties.fields["passes"].rowCount() == 3
    win.select("weld", weld)
    win.properties.fields["weld_process"].setCurrentText("三道")
    assert len(win.station.program.segments) == 13
    win.properties.fields["work_angle_deg"].setValue(89.)
    assert weld.work_angle_deg == win.properties.fields["work_angle_deg"].value() == 68.
    win.set_process_passes(setting, setting.passes[:2])
    assert len(win.station.program.segments) == 9
    win.drop_setting(setting)
    assert len(win.station.program.segments) == 5
    roundtrip(win, tmp_path)


@pytest.mark.parametrize("encoding,endian", [("ascii", ""), ("binary_little_endian", "<"),
                                            ("binary_big_endian", ">")])
def test_ply_coordinates_with_mesh_face_and_color(tmp_path, encoding, endian):
    path = tmp_path/"cloud.PLY"
    header = (f"ply\nformat {encoding} 1.0\ncomment vertices first\nelement vertex 12\n"
              "property uchar red\nproperty double z\nproperty float x\nproperty float y\n"
              "element face 1\nproperty list uchar int vertex_indices\nend_header\n")
    if endian:
        data = b"".join(struct.pack(endian+"Bdff", 255, 4., i, 2.) for i in range(12))
        data += struct.pack(endian+"Biii", 3, 0, 1, 2)
    else:
        data = ("".join(f"255 4 {i} 2\n" for i in range(12))+"3 0 1 2\n").encode()
    path.write_bytes(header.encode()+data)
    np.testing.assert_array_equal(load_point_cloud(path), [(i, 2, 4) for i in range(12)])


@pytest.mark.parametrize("mode", ["ascii", "binary"])
@pytest.mark.parametrize("size", [4, 8])
def test_pcd_drop_invalid_returns_and_skip_vector_fields(tmp_path, mode, size):
    dest = tmp_path/"sensor.pcd"
    header = (f"# scan\nVERSION .7\nFIELDS z normal x y\nSIZE {size} 4 {size} {size}\n"
              f"TYPE F F F F\nCOUNT 1 3 1 1\nWIDTH 7\nHEIGHT 2\nPOINTS 14\nDATA {mode}\n")
    fmt = "f" if size == 4 else "d"
    rows = [(3., 1., 0., 0., x, -2.) for x in [*range(12), np.nan, np.inf]]
    if mode == "binary":
        data = b"".join(struct.pack("<"+fmt+"fff"+fmt*2, *r) for r in rows)
    else:
        data = "".join(" ".join(map(str, r))+"\n" for r in rows).encode()
    dest.write_bytes(header.encode()+data)
    np.testing.assert_array_equal(load_point_cloud(dest, unit="m"), [(i*1000, -2000, 3000) for i in range(12)])


def test_xyz_mixed_delimiters_and_unit(tmp_path):
    path = tmp_path/"world.xyz"
    path.write_text("# metres\n\n"+".001, .002;\t-.003 100 30 # RGB\n"*12)
    np.testing.assert_allclose(load_point_cloud(path, unit="m"), [[1., 2., -3.]]*12)
    with pytest.raises(WeldError, match="ERR_ICP"):
        load_point_cloud(path, unit="inch")
    with pytest.raises(WeldError, match="ERR_ICP"):
        load_point_cloud(tmp_path/"missing.xyz")


@pytest.mark.parametrize("suffix,payload", [
    ("xyz", b"0 0 1\n"*11), ("xyz", b"NaN 2 3\n"*12), ("xyz", b"1 2\n"*15),
    ("txt", b"1 2 3\n"*15), ("ply", b"not-ply"), ("pcd", b"DATA binary_compressed\n"),
    ("ply", b"ply\nformat ascii 1.0\nelement vertex 12\nproperty float y\nend_header\n"),
    ("pcd", b"FIELDS x y z\nTYPE F F F\nSIZE 4 4 4\nPOINTS 12\nDATA binary\n123"),
    ("pcd", b"FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nPOINTS 12\nDATA ascii\n"+b"0 inf 1\n"*12),
])
def test_bad_clouds_fail_closed(tmp_path, suffix, payload):
    path = tmp_path/("bad."+suffix)
    path.write_bytes(payload)
    with pytest.raises(WeldError, match="ERR_ICP"):
        load_point_cloud(path)


def test_external_cloud_preview_apply_and_invalidate(win, qtbot, tmp_path):
    scan(win, qtbot)
    part = win.project.parts[0]
    truth = manual_correction(6, -4, 3, 1.5, -1, 2)
    points = sample_cad_point_cloud(part, win.geometry[part.id], true_offset_matrix=truth.offset_matrix,
                                    noise_mm=.02, seed=24001)
    path = tmp_path/"scan.xyz"
    np.savetxt(path, points/1000., delimiter=";")
    dialog = CorrectionDialog(win)
    dialog.setAttribute(Qt.WA_DontShowOnScreen)
    qtbot.addWidget(dialog)
    dialog.show()
    dialog.load_cloud_file(path, "m")
    assert "scan.xyz" in dialog.cloud_info.text()
    assert not any(box.isEnabled() for box in [*dialog.inputs, dialog.noise, dialog.outliers])
    dialog.preview_button.click()
    assert dialog.busy
    qtbot.waitUntil(lambda: not dialog.busy, timeout=30000)
    assert dialog.detail.converged and dialog.detail.inlier_ratio > .95
    assert dialog.detail.result.method == "icp" and "内点率" in dialog.metrics.text()
    mm, rad = residuals(matrix(dialog.preview_result.offset_matrix), matrix(truth.offset_matrix))
    assert mm < .1 and np.degrees(rad) < .1
    dialog.apply_button.click()
    stale(win, tmp_path)
    qtbot.waitUntil(lambda: not win.station.busy, timeout=30000)
    assert win.station.solved.status == "CLEAR" and win.station.solved.correction == dialog.detail.result
    dialog.cloud_unit.setCurrentText("mm")
    assert dialog.preview_result is None and not dialog.apply_button.isEnabled()
    np.testing.assert_allclose(dialog.cloud, points/1000.)
    with pytest.raises(WeldError, match="ERR_ICP"):
        dialog.load_cloud_file(tmp_path/"bad.pcd")
    assert dialog.cloud is None
    with pytest.raises(WeldError, match="ERR_ICP"):
        dialog.preview()


def test_cell_builder_draft_limits_holds_and_pose_roundtrip(win, tmp_path):
    original = deepcopy(win.project)
    d = CellBuilderDialog(win)
    cylinder = d.add_fixture("cylinder", name="定位柱", radius_mm=14., height_mm=40.,
                             placement=(215., 150., 0., 13., 4., 8.))
    part = original.parts[0]
    d.holds[part.id].click()
    assert cylinder.holds == (part.id,)
    d.holds[part.id].click()
    assert not cylinder.holds
    d.fixture_boxes[4].setValue(-21.)
    d.fixtures.remove.click()
    assert cylinder not in d.draft.fixtures
    d.add_fixture("cylinder", name="测试", holds=(part.id,), placement=(500, 0, 0, 0, 0, 0))
    table = d.add_positioner("positioner_2axis", identifier="B2", name="倾转台", placement=(0, 700, 0, 0, 0, 30))
    assert len(table.axes) == 2 and table.axes[0].axis_matrix != table.axes[1].axis_matrix
    rail = d.add_positioner("linear_track", identifier="L1", placement=(-500, 0, 0, 0, 0, 0))
    for box, v in zip(d.axis_rows[0], [-400, 450, -230, 240, 25]):
        box.setValue(v)
    assert rail.axes[0].operating_limit == (-230, 240) and rail.axes[0].home == 25
    d.set_tcp((11, 22, 33, -45, 90, 12))
    d.reset.click()
    assert d.draft.cell.tcp_matrix == torch_mount(original.cell)
    d.set_base((1, -520, 1, 0, 0, 90))
    d.set_tcp((-13., 0., 164., 180., 0., 1.))
    assert original == win.project
    d.apply()
    stale(win, tmp_path)
    assert win.station.kin.model is win.project.robots[0]
    assert "positioner:L1" in win.station.view.actors
    scene = StaticScene(win.project, win.project.robots[0], win.station.kin)
    assert scene.placement({"L1": (250,)})[2][0].code == PE_JOINT_LIMIT
    assert not scene.placement({"L1": (125,)})[2]
    roundtrip(win, tmp_path)


def test_cell_invalid_and_cancel_are_atomic(win, qtbot, tmp_path):
    clear = scan(win, qtbot)
    before = deepcopy(win.project)
    d = CellBuilderDialog(win)
    d.axis_rows[0][4].setValue(181.)
    d.apply_button.click()
    assert "ERR_SCHEMA" in d.error.text()
    d.axis_rows[0][4].setValue(0.)
    d.add_fixture(holds=("nonexistent",))
    with pytest.raises(WeldError, match="ERR_REFERENCE"):
        d.apply()
    d.fixtures.remove.click()
    d.draft.cell.tcp_matrix = (0.,)*16
    with pytest.raises(WeldError, match="ERR_INVALID_MATRIX"):
        d.apply()
    d.reject()
    assert win.project == before and win.station.solved is clear
    assert win.export_robot_program(tmp_path/"BEFORE.ls").is_complete


def test_new_obstacle_hits_and_clear_after_move(win, qtbot, tmp_path):
    scan(win, qtbot)
    d = CellBuilderDialog(win)
    d.positioners.remove.click()
    d.add_positioner("turntable", identifier="B1", placement=(0, 0, -40, 0, 0, 0))
    block = d.add_fixture("box", size_mm=(30.,)*3, placement=(0, -43, 46, 0, 0, 0))
    d.apply()
    stale(win, tmp_path)
    blocked = scan(win, qtbot, "COLLISION")
    assert any("fixture:"+block.id in event.detail["pair"] for f in blocked.frames
               for event in f.diagnostics if event.code == "PE_COLLISION")
    d = CellBuilderDialog(win)
    d.fixtures.list.setCurrentRow(2)
    d.fixture_boxes[0].setValue(240.)
    d.apply()
    assert scan(win, qtbot).status == "CLEAR"
    roundtrip(win, tmp_path)


def _line(a, b, part="P"):
    v = np.subtract(b, a)
    t = tuple(v/np.linalg.norm(v))
    return WeldSeam("A", [WeldPoint(a, t), WeldPoint(b, t)], part_id=part)


def test_polyline_cut_interpolates_local_frames_and_preserves_metadata():
    weld = WeldSeam("curve", [WeldPoint((0, 0, 0), (1, 0, 0), 60, (0, 0, 1)),
                              WeldPoint((10, 0, 0), (0, 1, 0), 80, (0, 1, 0)),
                              WeldPoint((10, 15, 0), (0, 1, 0), 90, (0, 0, 1))],
                    part_id="A", part_ids=("A", "B"), group="G9", work_angle_deg=33, travel_angle_deg=4)
    saved = deepcopy(weld)
    a, b = split_weld(weld, fraction=.2, names=("first", "next"))
    assert a.length == 5 and b.length == 20 and a.points[-1] == b.points[0]
    assert a.points[-1] is not b.points[0] and a.points[-1].groove_angle_deg == 70.
    np.testing.assert_allclose(a.points[-1].direction, np.array([1, 1, 0])/np.sqrt(2))
    np.testing.assert_allclose(a.points[-1].approach_dir, np.array([0, 1, 1])/np.sqrt(2))
    assert a.part_ids == b.part_ids == ("A", "B") and len({a.id, b.id, weld.id}) == 3
    assert a.group == b.group == "G9" and a.work_angle_deg == 33 and b.travel_angle_deg == 4
    a.settings.clear()
    assert b.settings == weld.settings and saved == weld
    a, b = split_weld(weld, 10.)
    assert len(a.points) == len(b.points) == 2
    trimmed = trim_weld(weld, 3., 4.)
    assert trimmed.length == 18 and trimmed.points[1] == weld.points[1] and weld == saved


def test_real_closed_curve_split_trim_join_roundtrip(tmp_path):
    parts, geometry, _ = import_assembly(EXAMPLES/"pipe_plate_assembly.step")
    circle, = detect_assembly_seams(parts, geometry)
    a, b = split_weld(circle, fraction=.347)
    assert abs(a.length+b.length-circle.length) <= 1e-6
    assert a.part_ids == b.part_ids == circle.part_ids and len(a.part_ids) == 2
    assert np.linalg.norm(a.points[-1].approach_dir) == pytest.approx(1.)
    cropped = trim_weld(b, 2., 3.5)
    assert abs(cropped.length-b.length+5.5) <= 1e-6
    joined = join_welds(a, b)
    assert joined.length == pytest.approx(circle.length, abs=1e-6)
    assert joined.points[0].xyz == joined.points[-1].xyz
    project = Project(parts=parts, welds=[joined])
    save_project(project, tmp_path/"curve.weldproj")
    assert load_project(tmp_path/"curve.weldproj") == project


def test_no_op_cell_edit_preserves_precise_parent_transform_and_tcp(win, tmp_path):
    platform = win.project.positioners[0]
    platform.parent = win.project.robots[0].id
    platform.placement = manual_correction(1., 1., 4.3219876, 21.12345678, 37.8, 17.).offset_matrix
    snapshot = deepcopy(win.project)
    dialog = CellBuilderDialog(win)
    dialog.tabs.setCurrentIndex(2)
    dialog.tabs.setCurrentIndex(1)
    dialog.apply()
    assert win.project == snapshot
    roundtrip(win, tmp_path)


@pytest.mark.parametrize("first_flip,second_flip", [(False, False), (False, True), (True, False), (True, True)])
def test_join_both_directions_and_part_references(first_flip, second_flip):
    a = _line((0, 0, 0), (20, 0, 0))
    b = _line((20, 0, 0), (40, 0, 0), "Q")
    b.part_ids = ("Q", "P", "R")
    if first_flip:
        a.flip()
    if second_flip:
        b.flip()
    combined = join_welds(a, b, name="combined")
    assert combined.part_id == "P" and combined.part_ids == ("P", "Q", "R")
    assert combined.length == 40 and len(combined.points) == 3
    assert combined.points[0].xyz == (0, 0, 0) and combined.points[-1].xyz == (40, 0, 0)
    assert all(p.direction == (1, 0, 0) for p in combined.points)


def test_reject_bad_edit_requests():
    a = _line((0, 0, 0), (30, 0, 0))
    for args in (dict(distance_mm=0), dict(fraction=1), dict(fraction=.1, distance_mm=1),
                 dict(distance_mm=-1), dict(distance_mm=np.nan), dict(names=("dup", "dup"))):
        with pytest.raises(WeldError, match="ERR_WELD_EDIT"):
            split_weld(a, **args)
    for args in ((-1., 0.), (15., 15.), (30., 0.), (0, np.inf)):
        with pytest.raises(WeldError, match="ERR_WELD_EDIT"):
            trim_weld(a, *args)
    for b in (a, _line((36, 0, 0), (70, 0, 0)), _line((30, 0, 0), (30, 20, 0)),
              replace(a, needs_recompute=True)):
        with pytest.raises(WeldError, match="ERR_WELD_EDIT"):
            join_welds(a, b)


def test_split_trim_join_ui_invalidates_program_and_replans(win, qtbot, tmp_path):
    scan(win, qtbot)
    original = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    assert win.actions_by_key["split"].isEnabled()
    a, b = win.split_selected_weld(120.)
    assert (a.length, b.length) == (120., 180.) and not win.project.programs
    stale(win, tmp_path)
    assert win.trim_selected_weld(10., 10.).length == 100.
    plan = scan(win, qtbot)
    assert len(plan.program.segments) == 9
    with pytest.raises(WeldError, match="ERR_WELD_EDIT"):
        win.join_selected_welds(b)
    assert win.station.solved is plan
    joined = win.join_selected_welds(b, max_gap_mm=10., name="W001")
    assert joined.length == 290. and joined.id != original.welds[0].id
    assert joined.points[0].xyz == (-140., -5., 0.) and joined.points[-1].xyz == (150., -5., 0.)
    stale(win, tmp_path)
    assert len(scan(win, qtbot).program.segments) == 5
    roundtrip(win, tmp_path)
