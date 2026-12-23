"""Independent static snapshots, solver round trips and real Qt/VTK animation."""
from dataclasses import replace
from io import BytesIO
import struct
from zipfile import ZipFile

import numpy as np
import pytest
from PySide6.QtCore import Qt

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.cad import hecz
from weldstudio.core.models import PE_NOT_CHECKED, WeldError
from weldstudio.robot.hecz_kin import build_robot_kin
from weldstudio.robot.kinematics import fk, link_transforms, residuals, solve_ik
from weldstudio.robot.robot_lib import iaii_cas_root
from weldstudio.trajectory import hecz_demo
from weldstudio.trajectory.playback import evaluate_timeline

ROOT = iaii_cas_root()/"components"
ABB = ROOT/"Robot/ABB/IRB2600-20_1.65.hecz"
FANUC = ROOT/"Robot/Fanuc/ARCMate120iD_M-20iD12L.hemz"
KUKA = ROOT/"Robot/KUKA/KR100-2_HA.hecz"
FLIP = ROOT/"Machine/FlipTable.hecz"
BAD = ROOT/"Robot/KUKA/KR120_R3500_press.hecz"


def _compare(path, info, kin):
    snapshot = hecz.read_mesh(path)
    links = link_transforms(kin, info.joint_values)
    count = faces = 0
    for g in info.link_meshes:
        assert g.first_vertex == count and g.first_face == faces
        t = links[g.link]
        v = g.mesh.vertices @ t[:3, :3].T + t[:3, 3]
        assert np.max(np.linalg.norm(v-snapshot.vertices[count:count+len(v)], axis=1)) < 1e-5
        assert np.array_equal(g.mesh.faces+count, snapshot.faces[faces:faces+len(g.mesh.faces)])
        assert np.array_equal(g.mesh.visual.face_colors,
                              snapshot.visual.face_colors[faces:faces+len(g.mesh.faces)])
        count += len(v)
        faces += len(g.mesh.faces)
    assert count == len(snapshot.vertices) and faces == len(snapshot.faces)


@pytest.mark.parametrize("path,expected", [
    (ABB, [1030, 0, 1260]), (FANUC, [1490, 0, 1480]), (KUKA, [1560, 0, 1955]),
])
def test_saved_mesh_alignment_and_nonzero_fk_ik(path, expected, iaii_assets):
    info = hecz.read_kinematics(path.read_bytes())
    assert info.robot_type == "Six456Cross" and len(info.frame_chain) == 7
    assert all(j.kind == "revolute" and tuple(j.axis) == (0, 0, 1) for j in info.joints)
    assert len(info.reset_joints) == 6
    assert np.allclose(info.tool_frame, np.eye(4), atol=1e-6)
    kin = build_robot_kin(info)
    assert kin.dof == 6 and kin.links[-1] == "tool_flange"
    assert all(kin.collision_meshes[name] for name in kin.links[:-1])
    assert kin.reach_mm > 1500 and np.allclose(kin.solver_scale, np.pi/180)
    assert fk(kin, info.joint_values)[:3, 3] == pytest.approx(expected, abs=.001)
    _compare(path, info, kin)
    if path == ABB:
        assert [j.name for j in info.joints] == [f"Axis{i}" for i in range(1, 7)]
        assert [(j.lower, j.upper, j.max_velocity) for j in info.joints] == [
            (-180, 180, 175), (-95, 155, 175), (-180, 75, 175),
            (-400, 400, 360), (-120, 120, 360), (-400, 400, 500)]
        assert info.joints[1].origin[:3, 3] == pytest.approx([150, 0, 445], abs=.001)
        assert info.joint_values == info.reset_joints == (0.,)*6
        assert all(np.allclose(j.origin, m) for j, m in zip(kin.joints, info.frame_chain))
        assert np.allclose(fk(kin, (90, 0, 0, 0, 0, 0))[:3, 3], [0, 1030, 1260], atol=.001)
    elif path == FANUC:
        assert info.joints[0].origin[:3, 3] == pytest.approx([75, 0, 425], abs=.001)
        assert info.external_manager
    else:
        assert info.joint_values == pytest.approx((0, -90, 90, 0, 0, 0))
    q = np.array(info.joint_values) + [12, 7, -9, 14, 20, -10]
    target = fk(kin, q)
    result = solve_ik(kin, target, seeds_deg=[q+[2, -3, 3, -2, 4, -5]], retry=False)
    assert result.solution and result.solution.within_limits
    mm, rad = residuals(fk(kin, result.solution.q_deg), target)
    assert mm < .001 and rad < 1e-5
    before = link_transforms(kin, q)
    q[2] += 10
    after = link_transforms(kin, q)
    delta = after["link_3"] @ np.linalg.inv(before["link_3"])
    assert not np.allclose(delta, np.eye(4))
    for name in kin.links:
        assert np.allclose(after[name], before[name] if name in kin.links[:3] else delta @ before[name])


def test_fixed_main_axis_and_zero_speed_auxiliaries(iaii_assets):
    path = ROOT/"Robot/Fanuc/M-20iA20T.hecz"
    info = hecz.read_kinematics(path)
    kin = build_robot_kin(info)
    assert kin.dof == 5 and kin.joints[0].kind == "fixed" and info.warnings
    _compare(path, info, kin)
    info = hecz.read_kinematics(ROOT/"Robot/Comau/NH3 165-30.hecz")
    assert info.auxiliary_joints == 3 and len(info.joints) == 6
    assert info.active[1].max_velocity == info.active[2].max_velocity == 0
    demo = hecz_demo.generate_demo(build_robot_kin(info), info, np.eye(4), info.joint_values)
    assert all(f.joints_deg[1:3] == info.joint_values[1:3] for f in demo.frames)


def _archive(data):
    target = BytesIO()
    with ZipFile(target, "w") as archive:
        archive.writestr("rig.hecz", data)
    return target.getvalue()


def test_static_and_corrupt_archives(iaii_assets):
    assert hecz.read_kinematics(FLIP) is None
    with pytest.raises(WeldError) as error:
        hecz.read_kinematics(BAD)
    assert error.value.code == "ERR_PACKAGE"


def test_malformed_kinematics_archives():
    for source in (b"not zip", _archive(b"broken"), _archive(b"binary\x00"*7)):
        with pytest.raises(WeldError) as error:
            hecz.read_kinematics(source)
        assert error.value.code == "ERR_PACKAGE"


def test_missing_chain_fallback_and_invalid_joint(monkeypatch, iaii_assets):
    original = hecz._objects
    objects = original(hecz._read_body(ABB), kinematics=True)
    manager = next(fields for kind, fields in objects.values() if kind == "RobotManager")
    del manager["frameChain"]
    monkeypatch.setattr(hecz, "_objects", lambda *a, **kw: objects)
    info = hecz.read_kinematics(ABB)
    assert not info.frame_chain and any("frameChain" in w for w in info.warnings)
    assert np.allclose(fk(build_robot_kin(info), info.joint_values)[:3, 3], [1030, 0, 1260], atol=.001)
    first = objects[hecz._value(manager, "joints")[0]][1]
    first["jointValue"] = memoryview(b"\xcb"+struct.pack(">d", float("nan")))
    with pytest.raises(WeldError, match="ERR_PACKAGE"):
        hecz.read_kinematics(ABB)


@pytest.mark.parametrize("mode", ["joint", "ik"])
def test_timing_and_world_tcp_with_offset_tool(mode, monkeypatch, iaii_assets):
    info = hecz.read_kinematics(ABB)
    base = np.eye(4)
    base[:3, 3] = [11, 12, 13]
    tool = np.eye(4)
    tool[:3, 3] = [0, 0, 140]
    info = replace(info, tool_frame=tool, joints=(replace(info.joints[0], max_velocity=9), *info.joints[1:]))
    kin = build_robot_kin(info)
    calls = []

    def record(*args, **kwargs):
        calls.append(args[1])
        return solve_ik(*args, **kwargs)

    monkeypatch.setattr(hecz_demo, "solve_ik", record)
    solved = hecz_demo.generate_demo(kin, info, base, info.joint_values, mode)
    assert len(calls) == (4 if mode == "ik" else 0)
    assert solved.status == "NOT_CHECKED" and PE_NOT_CHECKED in solved.report.code_counts
    assert solved.frames[0].joints_deg == solved.frames[-1].joints_deg == info.joint_values
    q = np.asarray([f.joints_deg for f in solved.frames])
    dt = np.diff([f.t_s for f in solved.frames])
    assert np.all(dt > 0) and np.isfinite(q).all()
    assert (q >= [j.lower for j in info.active]).all() and (q <= [j.upper for j in info.active]).all()
    assert np.all(abs(np.diff(q, axis=0))/dt[:, None] <= np.array([j.max_velocity for j in info.active])+1e-8)
    frame = evaluate_timeline(solved, .327*solved.duration_s)
    assert np.allclose(frame.tcp_matrix, base @ fk(kin, frame.joints_deg) @ tool)
    if calls:
        for goal, segment in zip(calls, solved.program.segments[1:]):
            mm, rad = residuals(fk(kin, segment.joints), goal)
            assert mm < .1 and rad < .001


@pytest.fixture
def window(iaii_assets, qtbot):
    w = MainWindow()
    w.setAttribute(Qt.WA_DontShowOnScreen)
    qtbot.addWidget(w, before_close_func=lambda obj: obj.modified(False))
    w.resize(1860, 1220)
    w.show()
    return w


def test_sliders_incremental_actors_and_playback(window, qtbot):
    w = window
    w.add_part(ABB)
    w.modified(False)
    view = w.hecz_preview
    panel = view.panel
    assert panel.isVisible() and len(panel.sliders) == 6 and len(view.actors) == 7
    actors = dict(view.actors)
    saved = {k: a.user_matrix.copy() for k, a in actors.items()}
    old_x = panel.values[0].text()
    panel.sliders[1].setValue(2525)
    assert view.q[1] == panel.boxes[1].value() == 25.25 and panel.values[0].text() != old_x
    for name, actor in actors.items():
        assert np.allclose(actor.user_matrix, saved[name]) == (name in ("base_link", "link_1"))
    panel.boxes[1].setValue(700)
    assert view.q[1] == 155
    assert w.set_hecz_joints([-999]*6) == tuple(j.lower for j in view.info.active)
    with pytest.raises(WeldError):
        w.set_hecz_joints([np.nan]*6)
    panel.reset.click()
    assert view.q == view.info.reset_joints
    panel.joint_demo.click()
    controls = w.timeline_panel
    t = controls.timeline
    assert controls.isVisible() and view.path and t.solved is view.solved
    controls.play.click()
    qtbot.waitUntil(lambda: t.frame.t_s > 0., timeout=4000)
    controls.pause.click()
    assert not t.timer.isActive()
    controls.slider.setValue(45200)
    assert t.frame.t_s == pytest.approx(.452*t.solved.duration_s)
    prior = t.frame.t_s
    controls.step.click()
    assert t.frame.t_s > prior and view.q == t.frame.joints_deg
    for name, actor in actors.items():
        assert view.actors[name] is actor and np.allclose(actor.user_matrix, t.frame.link_matrices[name])
    assert np.allclose(view.marker.GetPosition(), t.frame.tcp_matrix[:3, 3])
    controls.loop.click()
    t.play()
    t.origin -= t.solved.duration_s
    t.tick()
    assert t.timer.isActive() and 0 <= t.frame.t_s < t.solved.duration_s
    controls.stop.click()
    assert t.frame.t_s == 0 and view.q == view.info.joint_values
    panel.ik_demo.click()
    frame = w.seek_hecz_demo(2.25)
    assert view.q == frame.joints_deg and not np.allclose(view.q, 0)
    panel.reset.click()
    assert view.q == view.info.reset_joints and t.solved is None and view.path is None
    assert not w.dirty and not w.station.solved and not w.project.programs
    assert all(view.actors[k] is a for k, a in actors.items())


def test_switch_component_stops_demo_and_restores_cad(window):
    w = window
    w.add_part(FANUC)
    view = w.hecz_preview
    assert view.panel and len(view.panel.sliders) == 6
    w.generate_hecz_demo()
    w.timeline_panel.timeline.play()
    w.add_part(FLIP)
    assert not w.timeline_panel.timeline.timer.isActive()
    assert view.panel is None and not view.actors and w.timeline_panel.isHidden()
    assert w.timeline_panel.timeline.solved is None
    w.select("part", w.project.parts[0])
    assert view.panel and view.q == view.info.joint_values
    w.add_part(EXAMPLES/"t_joint_assembly.step")
    assert view.panel is None and w.timeline_panel.isHidden()


def test_linear_joint_units_and_rejection_of_inconsistent_pose(monkeypatch, iaii_assets):
    objects = hecz._objects(hecz._read_body(ABB), kinematics=True)
    manager = next(fields for kind, fields in objects.values() if kind == "RobotManager")
    joint = objects[hecz._value(manager, "joints")[0]][1]
    joint["jointType"] = memoryview(b"\xabTranslation")
    joint["axis"] = memoryview(b"\xa1X")
    monkeypatch.setattr(hecz, "_objects", lambda *a, **kw: objects)
    info = hecz.read_kinematics(ABB)
    kin = build_robot_kin(info)
    assert info.joints[0].kind == "prismatic" and kin.solver_scale[0] == .001
    initial = fk(kin, info.joint_values)
    moved = fk(kin, [65, 0, 0, 0, 0, 0])
    assert np.allclose(moved[:3, 3]-initial[:3, 3], [65, 0, 0])
    assert np.allclose(moved[:3, :3], initial[:3, :3])
    joint["jointValue"] = memoryview(b"\x03")
    with pytest.raises(WeldError, match="ERR_PACKAGE"):
        build_robot_kin(hecz.read_kinematics(ABB))


def test_preview_world_placement_visibility_and_station_isolation(window):
    w = window
    w.demo_robot()
    station = w.station
    arm = station.kin
    w.add_part(ABB)
    view = w.hecz_preview
    part = w.project.parts[-1]
    assert view.part is part and view.kin is not arm
    placement = np.eye(4)
    placement[:3, 3] = [140, -40, 21]
    part.matrix = tuple(placement.flat)
    w.draw()
    w.set_hecz_joints([12, 7, -9, 14, 20, -10])
    assert np.allclose(view.tcp, placement @ fk(view.kin, view.q) @ view.info.tool_frame)
    assert np.allclose(view.actors["base_link"].user_matrix, placement)
    w.generate_hecz_demo()
    assert station.solved is None and station.timeline.solved is view.solved
    w.visible(part, False)
    assert view.panel is None and station.kin is arm and not w.timeline_panel.preview
    assert station.timeline.solved is None and w.viewport.robot_mode
    w.visible(part, True)
    assert view.panel and w.timeline_panel.preview
    w.select("cell", None)
    assert not w.timeline_panel.preview and w.viewport.robot_mode
    assert station.view.kin is arm and view.kin is None
