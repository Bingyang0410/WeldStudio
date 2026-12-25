"""Double-sided clamping with a generated panel and the bundled six-axis demo arm."""
from copy import deepcopy
import csv
from dataclasses import replace
from hashlib import sha256
from io import BytesIO, StringIO
import json
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMenu
import trimesh

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.app.workcell_wizard import WorkcellSpec, prepare_workcell
from weldstudio.cad.importer import read_geometry
from weldstudio.core.models import IDENTITY, Project, WeldError, WeldPoint, WeldSeam, Workpiece
from weldstudio.core.project_io import load_project, save_project, validate_project
from weldstudio.export import export_program
from weldstudio.robot import load_robot
from weldstudio.robot.layout import bearing_surface
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.program import make_program
from weldstudio.welds.classify import classify_project_welds
from weldstudio.welds.setups import (WeldSetup, activate_setup, assign_welds_to_setup,
                                    auto_split_double_sided_setups, create_custom_setup, delete_setup)


def panel(mode=None):
    p, kin = Project(), None
    bodies = [trimesh.creation.box((1200., 190., 12.)).apply_translation((0., 0., 70.))]
    for x in (-480., 480.):
        for z in (32., 108.):
            bodies.append(trimesh.creation.box((200., 10., 64.)).apply_translation((x, 0., z)))
    part = Workpiece("加筋板", "stl", trimesh.util.concatenate(bodies).export(file_type="stl"))
    p.parts.append(part)
    for sign in (1, -1):
        normal = tuple(np.array((0., -sign, sign))/np.sqrt(2.))
        for x in (-480., 480.):
            pts = [WeldPoint((x+i, -5.*sign, 70.+6.*sign), (1., 0., 0.))
                   for i in (-30., 30.)]
            # torch.pose measures tilt toward the part's positive side. Mirror the
            # 25° local tilt on the underside to get the same clamped TCP attitude.
            p.welds.append(WeldSeam(f"焊缝{len(p.welds)+1}", pts, normal,
                                    work_angle_deg=45.+sign*25., travel_angle_deg=0., part_id=part.id))
    geometry = {part.id: read_geometry(part)}
    if mode:
        src = SimpleNamespace(project=p, geometry=geometry)
        p, geometry, kin, _ = prepare_workcell(src, WorkcellSpec(layout_mode=mode, part_mode="current",
                                                                gantry_lateral_mm=-260.))
        # The two demo arms use the same local park posture, 65 mm back from approach.
        home = (-97.1355572, -124.8113221, 110.9422645, -2.926876, -56.308219, 98.333867)
        if "gantry" in mode:
            for r, w in zip(p.robots, p.welds):
                p.programs.append(make_program(p, r, [w], home_joints=home))
    return p, geometry, kin


def test_pure_import():
    subprocess.run([sys.executable, "-c", "import sys, weldstudio.welds.setups\n"
                    "assert not any(m.startswith(('PySide6','vtk','pyvista')) for m in sys.modules)"], check=True)


def test_face_partition_and_repeated_flip():
    p, g, _ = panel()
    part = p.parts[0]
    # Include an unbound manual seam, a cross-part seam and local curved-root normals.
    copy = replace(part, id="duplicate", visible=False)
    p.parts.append(copy)
    p.welds[0].part_id, p.welds[0].part_ids = None, ()
    p.welds[1].part_ids = (part.id, copy.id)
    for pt in p.welds[-1].points:
        pt.approach_dir = p.welds[-1].approach_dir
    source = deepcopy(p)
    proposals = auto_split_double_sided_setups(p, g)
    assert p == source and proposals == auto_split_double_sided_setups(p)
    p.setups = proposals
    first, second = proposals
    assert first.weld_ids == [w.id for w in p.welds[:2]]
    assert second.weld_ids == [w.id for w in p.welds[2:]]
    assert "X 轴" in second.flip_note and "180°" in second.flip_note
    assert {o.position_code for o in classify_project_welds(p).values()} == {"PB/2F", "PD/4F"}
    for _ in range(20):
        for item in proposals:
            activate_setup(p, item.id)
            assert all(x.matrix == item.part_matrices[x.id] for x in p.parts)
            assert abs(g[part.id].world_mesh(part).bounds[0, 2]) < 1e-9
            classes = classify_project_welds(p)
            assert all(w.enabled == (w.id in item.weld_ids) == (classes[w.id].position_code == "PB/2F")
                       for w in p.welds)
            m = np.reshape(item.part_matrices[part.id], (4, 4))
            for w, orig in zip(p.welds, source.welds):
                np.testing.assert_allclose(w.approach_dir, m[:3, :3] @ orig.approach_dir, atol=1e-10, rtol=0)
                for a, b in zip(w.points, orig.points):
                    np.testing.assert_allclose(a.xyz, (m @ (*b.xyz, 1.))[:3], atol=1e-9, rtol=0)
                    np.testing.assert_allclose(a.direction, m[:3, :3] @ b.direction, atol=1e-10, rtol=0)
                    if b.approach_dir:
                        np.testing.assert_allclose(a.approach_dir, m[:3, :3] @ b.approach_dir, atol=1e-10, rtol=0)


@pytest.mark.parametrize("angle", (0., 31., 90.))
def test_long_axis_and_nonzero_bearing(angle):
    from weldstudio.welds.creator import move_part
    p, g, _ = panel()
    part = p.parts[0]
    t = np.radians(angle)
    x, y = np.cos(t), np.sin(t)
    move_part(p, part, (x, -y, 0., 610., y, x, 0., -105., 0., 0., 1., 37.123, 0., 0., 0., 1.))
    p.setups = auto_split_double_sided_setups(p, g)
    activate_setup(p, "SETUP2")
    lo, hi = g[part.id].world_mesh(part).bounds
    np.testing.assert_allclose((lo+hi)[:2]/2, (610., -105.), atol=1e-9)
    assert abs(lo[2]-37.123) < 1e-9
    np.testing.assert_allclose(np.reshape(part.matrix, (4, 4))[:3, 0], (x, y, 0.), atol=1e-10)
    activate_setup(p, "SETUP1")
    p.setups = auto_split_double_sided_setups(p, g, bearing_top_z=123.456)
    activate_setup(p, "SETUP2")
    assert abs(g[part.id].world_mesh(part).bounds[0, 2]-123.456) < 1e-9


def test_single_face_and_custom_management():
    p, g, _ = panel()
    p.welds = p.welds[:2]
    p.setups = auto_split_double_sided_setups(p, g)
    first, = p.setups
    assert "无需翻身" in first.flip_note
    assert auto_split_double_sided_setups(p, {}) == [first]
    activate_setup(p, first.id)
    new = create_custom_setup(p, "手动装夹", setup_id="SIDE3", flip_note="检查压板")
    assert new.source == "manual" and new.part_matrices == first.part_matrices
    ids = [w.id for w in p.welds]
    assign_welds_to_setup(p, [*ids, *ids], new.id)
    assert new.weld_ids == ids and not first.weld_ids and not any(w.enabled for w in p.welds)
    activate_setup(p, new.id)
    assign_welds_to_setup(p, ids[0], first.id)
    assert [w.enabled for w in p.welds] == [False, True]
    before = deepcopy(p)
    for fn, args in ((create_custom_setup, ("",)), (activate_setup, ("bad",)),
                     (assign_welds_to_setup, ([ids[0], "missing"], new.id)), (delete_setup, ("bad",))):
        with pytest.raises(WeldError):
            fn(p, *args)
        assert p == before
    delete_setup(p, new.id)
    assert p.active_setup_id == first.id and first.weld_ids == ids
    delete_setup(p, first.id)
    assert not p.setups and p.active_setup_id is None and all(w.enabled for w in p.welds)
    assert create_custom_setup(p, "首工步").weld_ids == ids


def test_roundtrip_and_legacy(tmp_path):
    p, g, _ = panel()
    p.setups = auto_split_double_sided_setups(p, g, bearing_top_z=12.345678901234)
    activate_setup(p, "SETUP2")
    create_custom_setup(p, "补焊", flip_note="装夹后再完成余缝")
    dest = tmp_path/"with.weldproj"
    save_project(p, dest)
    restored = load_project(dest)
    assert restored == p
    with ZipFile(dest) as z:
        info = json.loads(z.read("project.json"))
        assert info["active_setup_id"] == "SETUP2" and info["schema"] == "weldstudio/1"
    activate_setup(restored, "SETUP1")
    legacy = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    assert legacy.active_setup_id is None and legacy.setups == []
    blob = BytesIO()
    save_project(legacy, blob)
    with ZipFile(blob) as z:
        assert not {"setups", "active_setup_id"} & json.loads(z.read("project.json")).keys()
    assert load_project(blob) == legacy


@pytest.mark.parametrize("case", ("duplicate", "ref", "bad_part", "missing_part", "active", "handedness",
                                  "nonfinite", "duplicate_weld", "ownership", "foreign_enabled", "source"))
def test_reject_bad_setups(case):
    p, g, _ = panel()
    p.setups = auto_split_double_sided_setups(p, g)
    activate_setup(p, "SETUP1")
    a, b = p.setups
    pid = p.parts[0].id
    if case == "duplicate":
        b.id = a.id.lower()
    elif case == "ref":
        b.weld_ids.append("no_such_weld")
    elif case == "bad_part":
        b.part_matrices["absent"] = IDENTITY
    elif case == "missing_part":
        b.part_matrices.clear()
    elif case == "active":
        p.active_setup_id = "absent"
    elif case == "handedness":
        b.part_matrices[pid] = (-1., *IDENTITY[1:])
    elif case == "nonfinite":
        b.part_matrices[pid] = (float("nan"), *IDENTITY[1:])
    elif case == "duplicate_weld":
        b.weld_ids.append(b.weld_ids[0])
    elif case == "ownership":
        b.weld_ids.append(a.weld_ids[0])
    elif case == "foreign_enabled":
        p.welds[-1].enabled = True
    else:
        b.source = "invalid"
    with pytest.raises(WeldError):
        validate_project(p)
    with pytest.raises(WeldError):
        WeldSetup("../invalid", "A", {}, [])


BRANDS = {"fanuc_ls": ("ls", "ARM"), "abb_rapid": ("mod", "ROB"), "yaskawa_inform": ("jbi", "R")}


def test_original_single_program_bytes():
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    r = p.robots[0]
    s = plan_program(p, r, load_robot(r, p.assets), p.welds, program=p.programs[0])
    expected = [
        "4044d68cf8948f094272ac746980e5199640ec058c2bb88df740dba635890d7a",
        "8da2060ecaa923437a9ce9ef39aa60cb4a1b45340419acfa3734e14d6c98b1b2",
        "591bb0b06ce8f5648c28e115a00187216b74259363d4d5141a28be87b73e5ba4",
        "809c9406c26d86a9c8fa161ebdeac52952be468f05bb49decabb24f279c21e73",
        "ed3c7e0639dca8e7e9918bdb9da6f2990db7d81d24844421752abea5bf9103c7",
        "50ddf252825f9ca0f985e96e0abf5331edd1fddad490e2c42ba52d7f6ee262c1",
    ]
    actual = []
    for brand, (ext, _) in BRANDS.items():
        for mode in ("cartesian", "pulse" if ext == "jbi" else "joint"):
            result = export_program(brand, p, s, pose_mode=mode)
            assert result.filename == "T."+ext and result.encoding == "ascii"
            actual.append(sha256(result.content).hexdigest())
    assert actual == expected


@pytest.fixture
def win(qtbot):
    window = MainWindow()
    window.setAttribute(Qt.WA_DontShowOnScreen)
    qtbot.addWidget(window, before_close_func=lambda obj: obj.modified(False))
    window.resize(1860, 1220)
    window.show()
    return window


def verify_files(win, folder, item):
    dual = win.station.is_dual
    expected = dict(setup_id=item.id, setup_name=item.name, flip_note=item.flip_note)
    for plugin, (ext, slot) in BRANDS.items():
        result = win.export_robot_program(folder/f"JOB.{ext}", plugin)
        for i, f in enumerate(result.files if dual else (result,), 1):
            suffix = f"_{slot}{i}" if dual else ""
            name = f"JOB_{item.id}{suffix}.{ext}"
            assert name == f.filename and f.content == (folder/name).read_bytes()
            assert f.text == f.content.decode("utf8") and item.id in f.metadata["program_name"]
            assert all(f"{k} = {v}" in f.text[:1600] for k, v in expected.items())
    for fmt in ("json", "md", "csv"):
        report = win.export_process_report(folder/f"RUN.{fmt}")
        assert report.content == (folder/f"RUN_{item.id}.{fmt}").read_bytes()
        assert report.filename == f"RUN_{item.id}.{fmt}" and all(v in report.text for v in expected.values())
        if fmt == "json":
            data = json.loads(report.content)
            assert expected.items() <= data.items()
            assert {w["weld_id"] for w in data["welds"]} == set(item.weld_ids)
        if fmt == "csv":
            rows = list(csv.DictReader(StringIO(report.text)))
            assert rows and all(expected.items() <= row.items() for row in rows)


@pytest.mark.parametrize("mode", ("gantry_inverted", "dual_gantry_inverted"))
def test_desktop_f8_switch_and_exports(win, qtbot, tmp_path, mode):
    p, g, kin = panel(mode)
    win.set_project(p, prepared_geometry=g, prepared_kin=kin)
    win.select("welds_root", None)
    qtbot.mouseClick(win.properties.fields["auto_split_setups"], Qt.LeftButton)
    assert len(p.setups) == win.setup_combo.count() == 2
    assert p.active_setup_id == "SETUP1" and not win.setup_combo.isHidden()
    st = win.station
    win.activateWindow()
    qtbot.wait(100)
    for index, item in enumerate(p.setups):
        win.setup_combo.setCurrentIndex(index)
        assert not st.solved and not st.dual_solved and not st.timeline.solved and not st.view.paths
        assert p.active_setup_id == item.id
        assert abs(g[p.parts[0].id].world_mesh(p.parts[0]).bounds[0, 2]-bearing_surface(p).top_z) < 1e-8
        for w in p.welds:
            assert w.enabled == (w.id in item.weld_ids)
            assert (win.classifications[w.id].position_code == "PB/2F") == w.enabled
            assert (item.id in win.weld_items[w.id].text(0)) == w.enabled
            np.testing.assert_allclose(win.viewport.weld_pick_points[w.id], [pt.xyz for pt in w.points])
        if st.is_dual:
            assert set(st.dual_assignment.assignments) == set(item.weld_ids)
        with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
            win.export_robot_program(tmp_path/"unsafe.ls")
        qtbot.keyClick(win, Qt.Key_F8)
        assert st.busy and st.jobs.jobs
        qtbot.waitUntil(lambda: not st.busy, timeout=90000)
        solved = st.dual_solved if st.is_dual else st.solved
        assert solved and solved.status == "CLEAR", win.log_box.toPlainText()
        paths = solved.arm_trajectories.values() if st.is_dual else (solved,)
        assert {f.weld_id for a in paths for f in a.frames if f.phase == "weld"} == set(item.weld_ids)
        verify_files(win, tmp_path, item)
    assert len(list(tmp_path.iterdir())) == (18 if st.is_dual else 12)
    win.activate_setup("SETUP1")
    assert not st.solved and not st.dual_solved and not st.timeline.solved
    assert not st.rows and win.table.rowCount() == 0
    if not st.is_dual:
        win.delete_setup("SETUP2")
        win.delete_setup("SETUP1")
        assert not win.project.setups and not st._enabled_program()
        st.generate()
        assert {s.weld_id for s in st.program.segments if s.phase == "weld"} == {w.id for w in p.welds}


def test_qt_move_multiple_and_edit(win, monkeypatch):
    from weldstudio.app import main_window
    p, g, _ = panel()
    win.set_project(p, prepared_geometry=g)
    win.actions_by_key["auto_split_setups"].trigger()
    win.tree.clearSelection()
    first, other = p.setups
    first_id = first.weld_ids[0]
    for uid in first.weld_ids:
        win.weld_items[uid].setSelected(True)
    assert len(win._selected_welds()) == 2

    class PickMenu(QMenu):
        def exec(self, *args):
            actions = self.actions()
            move = next(a.menu() for a in actions if a.text() == "移至工步")
            next(a for a in move.actions() if a.text() == other.name).trigger()

    monkeypatch.setattr(main_window, "QMenu", PickMenu)
    pos = win.tree.visualItemRect(win.weld_items[first_id]).center()
    win._tree_menu(pos)
    assert not first.weld_ids and len(other.weld_ids) == 4 and not any(w.enabled for w in p.welds)
    assert win.set_weld_enabled(p.welds, True) == 0
    win.setup_combo.setCurrentIndex(1)
    assert all(w.enabled for w in p.welds)
    win.select("weld", p.welds[0])
    win.split_selected_weld(fraction=.5)
    assert len(other.weld_ids) == 5
    win.remove_weld(p.welds[:2])
    validate_project(p)
    assert len(other.weld_ids) == 3
    new = win.create_custom_setup("手动", flip_note="检查定位销")
    win.activate_setup(new.id)
    assert not any(w.enabled for w in p.welds)
    win.delete_setup(new.id)
    validate_project(p)
