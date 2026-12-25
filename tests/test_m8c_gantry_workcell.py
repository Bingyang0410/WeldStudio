"""A closed, in-memory stiffened panel. No external data or robot library needed."""
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
import json
import re
from zipfile import ZipFile

import numpy as np
from OCP.BRep import BRep_Builder
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.TopoDS import TopoDS_Compound
from PySide6.QtCore import Qt
import pytest

from weldstudio import EXAMPLES
from weldstudio.app.cell_builder import CellBuilderDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.app.workcell_wizard import WorkcellWizardDialog, _robot_source
from weldstudio.cad.importer import read_geometry
from weldstudio.collision.scene import (StaticScene, Station, build_world, check_world, declared_contacts,
                                        scan_stations)
from weldstudio.core.models import Fixture, PE_COLLISION, PE_IK_UNREACHABLE, WeldError, Workpiece
from weldstudio.core.project_io import load_project, save_project, validate_project
from weldstudio.export.base import export_program
from weldstudio.robot.layout import (center_on_table, compute_gantry_stationing, place_gantry_inverted_workcell,
                                     place_robot_relative_to_table)
from weldstudio.robot.platforms import (ENV_GANTRY, ENV_TABLE, GANTRY_TRACK, is_platform, mount_platform_preset)
from weldstudio.trajectory.diagnostics import auto_heal_plan, fully_clear
from weldstudio.trajectory.interpolation import motion
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.playback import evaluate_timeline
from weldstudio.trajectory.program import cell_mounts, make_program
from weldstudio.welds.detector import detect_fillets


def long_panel():
    builder = BRep_Builder()
    shape = TopoDS_Compound()
    builder.MakeCompound(shape)
    pieces = [((-1400, -95, -12), (2800, 190, 12))]
    pieces.extend(((x-100, -5, 0), (200, 10, 64)) for x in (-1100, 0, 1100))
    for xyz, dims in pieces:
        builder.Add(shape, BRepPrimAPI_MakeBox(gp_Pnt(*xyz), *dims).Shape())
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    data = BytesIO()
    writer.WriteStream(data)
    p, k = _robot_source("weld6_demo")
    part = Workpiece("分区板.step", "step", data.getvalue())
    p.parts = [part]
    g = read_geometry(part)
    p.cell.work_angle_deg = 70.
    seams = detect_fillets(g, part, cell=p.cell)
    p.welds = sorted((w for w in seams if w.length > 100 and w.points[0].xyz[1] < 0),
                     key=lambda w: w.points[0].xyz[0])
    assert len(p.welds) == 3 and g.mesh.extents[0] > 2.2*k.reach_mm
    geometry = {part.id: g}
    center_on_table(p, geometry)
    return p, k, geometry


def gantry():
    p, k, g = long_panel()
    place_gantry_inverted_workcell(p, g, k, gantry_lateral_mm=-260.)
    p.programs = [make_program(p, k.model, p.welds)]
    return p, k, g


def axes(x):
    return {GANTRY_TRACK: (x,)}


@pytest.mark.parametrize("risers", [True, False])
def test_closed_frame_floor_contact_and_cleanup(risers):
    p, k = _robot_source("weld6_demo")
    r = place_gantry_inverted_workcell(p, {}, k, add_risers=risers)
    f = r["gantry"]
    assert f.id == ENV_GANTRY and is_platform(f)
    world = build_world(p, k.model, k, k.model.joint_zeros)
    meshes = {b.key: b.mesh for b in world.fixtures}
    frame, table = (meshes["fixture:"+uid] for uid in (ENV_GANTRY, ENV_TABLE))
    assert frame.is_volume and frame.volume > 0 and world.positioners[0].mesh.is_volume
    assert frame.bounds[0, 2] == table.bounds[0, 2] == r["floor_z"]
    assert world.robot_links[0].mesh.bounds[1, 2] == pytest.approx(world.positioners[0].mesh.bounds[0, 2])
    assert not check_world(world)
    track = "positioner:"+GANTRY_TRACK
    pairs = {frozenset(pair) for pair in declared_contacts(p, k) if track in pair or "fixture:"+ENV_GANTRY in pair}
    assert pairs == {frozenset((track, "link:"+k.links[0])), frozenset((track, "fixture:"+ENV_GANTRY))}
    assert mount_platform_preset(p, {}, "table_standard", kin=k)["track"].carries_robot == k.model.id
    place_robot_relative_to_table(p, {}, k)
    assert not p.positioners and f.envelope["path"] not in p.assets


def test_carrier_json_legacy_and_roundtrip(tmp_path):
    old = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    path = tmp_path/"test.weldproj"
    save_project(old, path)
    with ZipFile(path) as z:
        assert old.positioners and b"carries_robot" not in z.read("robot.json")
    assert all(pos.carries_robot is None for pos in old.positioners)
    p, k, _ = gantry()
    save_project(p, path)
    with ZipFile(path) as z:
        assert json.loads(z.read("robot.json"))["positioners"][0]["carries_robot"] == k.model.id
    assert load_project(path) == p


@pytest.mark.parametrize("error", ["duplicate", "cycle", "missing"])
def test_invalid_carrier_rejected(error):
    p, k = _robot_source("weld6_demo")
    t = place_gantry_inverted_workcell(p, {}, k)["track"]
    if error == "cycle":
        t.parent = k.model.id
    elif error == "duplicate":
        p.positioners.append(replace(t, id="second"))
    else:
        t.carries_robot = "missing"
    with pytest.raises(WeldError, match="ERR_REFERENCE"):
        validate_project(p)


def test_slide_moves_whole_robot_and_detects_real_collision():
    p, k, g = gantry()
    q = k.model.joint_zeros
    assert not cell_mounts(p)
    scene = StaticScene(p, k.model, k, geometry=g)
    assert scene.carrier is p.positioners[0]
    with pytest.raises(WeldError, match="ERR_REFERENCE"):
        StaticScene(p, k.model, k, geometry=g, mounts={p.parts[0].id: GANTRY_TRACK})
    home, moved = (build_world(p, k.model, k, q, static_scene=scene, positioner_joints=axes(x))
                   for x in (0., 1400.))
    assert not check_world(home) and not check_world(moved)
    for a, b in zip(home.bodies, moved.bodies, strict=True):
        expected = 0 if a.key.startswith(("fixture:", "part:")) else 1400
        np.testing.assert_allclose(b.matrix[:3, 3]-a.matrix[:3, 3], (expected, 0, 0), atol=1e-8)
    np.testing.assert_allclose(moved.tcp[:3, 3]-home.tcp[:3, 3], [1400, 0, 0])
    link = moved.robot_links[2]
    obstacle = np.eye(4)
    obstacle[:3, 3] = link.mesh.triangles_center[0]
    p.fixtures.append(Fixture("限位挡板", (), {"kind": "box", "size_mm": [20., 20., 20.]},
                              tuple(obstacle.ravel().tolist()), id="stop"))
    requests = [Station(w.tcp, joints_deg=q, positioner_joints=axes(x))
                for w, x in ((home, 0.), (moved, 1400.))]
    report = scan_stations(p, k.model, k, requests)
    assert not report.samples[0].hits
    assert any(d.code == PE_COLLISION and set(d.detail["pair"]) == {link.key, "fixture:stop"}
               for d in report.samples[1].diagnostics)


def test_slide_sampling_and_clamp():
    for step, n in ((5., 60), (.5, 600)):
        commands = list(motion((0.,), (0.,), axes(0.), axes(3000.), step, 60., linear_axes={(GANTRY_TRACK, 0)}))
        assert len(commands) == n and sum(dt for _, _, dt in commands) == pytest.approx(6.)
    p, k, g = long_panel()
    r = place_gantry_inverted_workcell(p, g, k, gantry_stroke_mm=1000.)
    r["track"].axes[0].soft_limit = (-320., 450.)
    assert compute_gantry_stationing(p, p.welds, k) == [axes(x) for x in (-320., 0., 450.)]
    mount_platform_preset(p, g, "riser_blocks", kin=k)
    assert p.positioners[0].axes[0].operating_limit == (-320., 450.)


def test_transverse_rail_and_column_collisions():
    p, k = _robot_source("weld6_demo")
    r = place_gantry_inverted_workcell(p, {}, k, table_preset="table_custom", custom_table_mm=(950, 3000, 600))
    scene = StaticScene(p, k.model, k)
    np.testing.assert_allclose(scene.base_at(axes(520))[:3, 3]-scene.base[:3, 3], [0, 520, 0])
    q = k.model.joint_zeros
    before = build_world(p, k.model, k, q, static_scene=scene)
    assert not check_world(before)
    # Deliberately displace a real steel column into a moving link. Neither the
    # saddle contact nor the frame's component bounds may hide this collision.
    frame = r["gantry"]
    pose = np.reshape(frame.placement, (4, 4)).copy()
    link = before.robot_links[2]
    pose[:2, 3] = link.mesh.bounds.mean(axis=0)[:2]-pose[:2, 0]*r["half_span_mm"]
    frame.placement = tuple(pose.ravel().tolist())
    report = scan_stations(p, k.model, k, [Station(before.tcp, joints_deg=q)])
    assert any(d.code == PE_COLLISION and set(d.detail["pair"]) == {link.key, "fixture:"+ENV_GANTRY}
               for d in report.samples[0].diagnostics)


@pytest.fixture(scope="module")
def solved_cell():
    p, k, g = gantry()
    solved = plan_program(p, k.model, k, p.welds, program=p.programs[0], use_rrt=True)
    assert fully_clear(solved) and solved.matches_source(p, k.model)
    return p, k, solved


def test_floor_out_of_reach_and_partitioned_fk_playback(solved_cell):
    p, k, solved = solved_cell
    floor, arm, geometry = long_panel()
    place_robot_relative_to_table(floor, geometry, arm, table_preset="table_adaptive")
    failed = plan_program(floor, arm.model, arm, floor.welds, use_rrt=True)
    assert PE_IK_UNREACHABLE in failed.report.code_counts
    np.testing.assert_allclose(solved.base[:3, :3], np.diag([1, -1, -1]))
    assert {f.positioner_joints[GANTRY_TRACK][0] for f in solved.frames if f.phase == "weld"} == {-1100, 0, 1100}
    assert len(solved.frames) < 300 and solved.carrier.pos is not p.positioners[0]
    for a, b in zip(solved.frames, solved.frames[1:]):
        x, y = (f.positioner_joints[GANTRY_TRACK][0] for f in (a, b))
        assert abs(y-x) <= 50+1e-8
        assert abs(y-x) <= 500*(b.t_s-a.t_s)+1e-8
        frame = evaluate_timeline(solved, (a.t_s+b.t_s)/2)
        expected = solved.base.copy()
        expected[0, 3] += (x+y)/2
        np.testing.assert_allclose(frame.link_matrices[k.links[0]], expected, atol=1e-8)
        np.testing.assert_allclose(frame.tcp_matrix, frame.link_matrices["tool_flange"] @ solved.flange_tcp)


@pytest.mark.parametrize("plugin,group,pattern", [
    ("fanuc_ls", "GP2:", r"J1 = (-?[\d.]+) mm"),
    ("abb_rapid", "9E9", r"CONST robtarget p\d+ := .*\[(-?[\d.]+),9E9"),
    ("yaskawa_inform", "ST1", r"EC\d{5}=(-?[\d.]+)"),
])
def test_three_brand_axis_mm(solved_cell, plugin, group, pattern):
    p, _, solved = solved_cell
    out = export_program(plugin, p, solved, program_name="GANTRY")
    assert group in out.text
    values = [float(v) for v in re.findall(pattern, out.text)]
    expected = [f.positioner_joints[GANTRY_TRACK][0] for f in solved.frames]
    np.testing.assert_allclose(values, expected, atol=5.1e-7, rtol=0)


def test_heal_manual_slide_without_overwriting_source():
    p, k, geo = gantry()
    before = deepcopy(p)
    failed = plan_program(p, k.model, k, p.welds, positioner_joints=axes(1400.),
                          program=p.programs[0], use_rrt=True)
    assert PE_IK_UNREACHABLE in failed.report.code_counts
    with pytest.raises(WeldError):
        export_program("abb_rapid", p, failed)
    result = auto_heal_plan(p, k.model, k, solved=failed, geometry=geo)
    assert p == before and result.healed and fully_clear(result.solved)
    assert result.attempts[-1].action == "gantry_stationing" and result.attempts[-1].accepted


def test_wizard_and_background_partition(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("WELDSTUDIO_COMPONENT_DIR", str(tmp_path/"empty"))
    win = MainWindow()
    qtbot.addWidget(win, before_close_func=lambda obj: obj.modified(False))
    win.setAttribute(Qt.WA_DontShowOnScreen)
    win.resize(1660, 1090)
    win.show()
    p, k, g = long_panel()
    win.set_project(p, prepared_kin=k, prepared_geometry=g)
    dlg = WorkcellWizardDialog(win)
    dlg.setAttribute(Qt.WA_DontShowOnScreen)
    dlg.show()
    dlg.layout_mode.setCurrentIndex(dlg.layout_mode.findData("gantry_inverted"))
    dlg.part_mode.setCurrentIndex(dlg.part_mode.findData("current"))
    dlg.gantry_lateral.setValue(-260.)
    dlg.risers.setChecked(True)
    assert dlg.draft and not dlg.plan.grab().isNull() and "扫掠覆盖" in dlg.summary.text()
    dlg.risers.setChecked(False)
    assert dlg.draft[3]["assessment"]["covered_welds"] == 3
    dlg.create_button.click()
    assert win.project.positioners[0].carries_robot == win.project.robots[0].id
    assert win.viewport.carrier_guides and len(win.viewport.reach_actors) >= 7
    win.actions_by_key["scan"].trigger()
    station = win.station
    qtbot.waitUntil(lambda: not station.busy, timeout=60000)
    assert station.solved and fully_clear(station.solved), win.log_box.toPlainText()
    frame = next(f for f in station.solved.frames if f.phase == "weld")
    station.timeline.seek(frame.t_s)
    for name in ("link:"+k.links[0], "positioner:"+GANTRY_TRACK):
        assert station.view.actors[name][0].user_matrix[0, 3] == pytest.approx(-1100.)
    assert "按焊缝自动分区" in win.log_box.toPlainText()
    assert "龙门 -1100.00 mm" in win.timeline_panel.clock.text()


def test_platform_preview_isolated_until_apply(qtbot):
    win = MainWindow()
    qtbot.addWidget(win, before_close_func=lambda obj: obj.modified(False))
    win.setAttribute(Qt.WA_DontShowOnScreen)
    win.show()
    win.build_workcell_from_spec()
    old = deepcopy(win.project)
    for confirm in (False, True):
        dlg = CellBuilderDialog(win)
        dlg.setAttribute(Qt.WA_DontShowOnScreen)
        dlg.platform_combo.setCurrentIndex(dlg.platform_combo.findData("gantry_frame"))
        dlg.add_builtin_platform()
        assert dlg.draft.positioners[0].carries_robot == old.robots[0].id
        assert all(box.isReadOnly() for box in dlg.base_boxes)
        assert win.project == old and win.station.kin.model == old.robots[0]
        if confirm:
            dlg.apply()
        else:
            dlg.reject()
            assert win.project == old
    assert win.station.axes == axes(0.) and win.station.view.carrier
    win.mount_platform_preset("table_standard")
    assert win.station.view.carrier and win.station.axes == axes(0.)
    base = win.project.robots[0].base_matrix
    win.switch_to_demo_arm()
    assert win.station.kin.model.base_matrix == base
