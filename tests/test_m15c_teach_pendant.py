import numpy as np
from weldstudio.robot.jog import joint_jog, cartesian_jog, limit_margin


def test_joint_jog_blocks_limit_crossing():
    r = joint_jog((0.,), 0, 20., [(-10.,10.)])
    assert not r.ok and r.clamped and r.joints == (10.,) and r.diagnostics[0]["code"] == "ERR_PENDANT"
    r = joint_jog((0.,), 0, 5., [(-10.,10.)])
    assert r.ok and r.joints == (5.,)


def test_cartesian_tool_jog_and_feedback():
    pose = np.eye(4)
    out = cartesian_jog(pose, "tool", (0.,0.,10.), (0.,0.,0.))
    assert not out.ok and np.allclose(np.asarray(out.pose)[:3,3], (0.,0.,10.))
    blocked = cartesian_jog(pose, "world", (1.,0.,0.), ik=lambda target: (0.,), limit_check=lambda q: ({"code":"ERR_PENDANT"},))
    assert not blocked.ok


def test_unbounded_limit_margin_is_safe():
    assert limit_margin((0.,), [(-float("inf"), float("inf"))]) == (1.0,)


def test_checked_cartesian_and_explicit_segment_round_trip(tmp_path):
    from weldstudio import EXAMPLES
    from weldstudio.core.project_io import load_project, save_project
    from weldstudio.robot.jog import jog_checked, record_pose
    from weldstudio.robot.kinematics import world_tcp
    from weldstudio.robot.urdf_loader import load_urdf
    from weldstudio.trajectory.plan import plan_program
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    model, q = p.robots[0], p.programs[0].home_joints
    kin = load_urdf(model, p.assets)
    axes = {"A1": (0.,)}
    move = jog_checked(p, kin, q, axes, {}, frame="tool", xyz=(0., 0., 10.))
    assert move.ok
    def fk(joints):
        return world_tcp(kin, joints, np.reshape(model.base_matrix, (4,4)), np.reshape(p.cell.tcp_matrix, (4,4)))
    assert np.linalg.norm(fk(move.joints)[:3,3]-fk(q)[:3,3]-fk(q)[:3,2]*10) < .001
    assert not jog_checked(p, kin, q, axes, {}, goal=(*q[:4], 0., q[5])).ok
    new = record_pose(p, model.id, move.joints, "home")
    new = record_pose(new, model.id, q, "point")
    path = tmp_path/"teach.weldproj"
    save_project(new, path)
    new = load_project(path)
    program = new.programs[0]
    assert program.home_joints == program.segments[0].joints == move.joints
    assert program.segments[1].joints == q and program.segments[1].joint_mode == "explicit"
    assert plan_program(new, new.robots[0], kin, new.welds, program=program).status == "CLEAR"


def test_pendant_ui_real_scan(qtbot):
    from weldstudio import EXAMPLES
    from weldstudio.app.main_window import MainWindow
    from weldstudio.core.project_io import load_project
    w = MainWindow()
    qtbot.addWidget(w, before_close_func=lambda obj: obj.modified(False))
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    w.set_project(p)
    pendant = w.teach_pendant
    assert len(pendant.sliders) == 6
    old = p.programs[0].home_joints
    pendant.sliders[0].setValue(100)
    qtbot.waitUntil(lambda: not pendant.busy, timeout=20000)
    assert pendant.checked and pendant.current_joints[0] == 1., pendant.state_label.text()
    assert p.programs[0].home_joints == old
    assert pendant.record_point("T1")
    qtbot.waitUntil(lambda: not pendant.busy, timeout=20000)
    assert p.programs[0].segments[1].joint_mode == "explicit"
    assert pendant.jog_joint(4, -35.)
    qtbot.waitUntil(lambda: not pendant.busy, timeout=20000)
    assert "红色" in pendant.state_label.text() and pendant.current_joints[4] == old[4]
    w.modified(False)


def test_collision_rollback_and_agent_confirm(qtbot):
    from weldstudio import EXAMPLES
    from weldstudio.agents.commands import OfflineCommandParser
    from weldstudio.app.main_window import MainWindow
    from weldstudio.core.models import Fixture
    from weldstudio.core.project_io import load_project
    from weldstudio.robot.jog import jog_checked
    from weldstudio.robot.kinematics import world_tcp
    win = MainWindow()
    qtbot.addWidget(win, before_close_func=lambda obj: obj.modified(False))
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    win.set_project(p)
    session = win.copilot.session
    pendant, kin = win.teach_pendant, win.station.kin
    original = pendant.current_joints
    command = session.prepare(OfflineCommandParser().parse("jog robot J1 2"))
    assert pendant.current_joints == original and not pendant.busy
    assert session.execute(command).ok
    qtbot.waitUntil(lambda: not pendant.busy, timeout=20000)
    assert pendant.current_joints[0] == 2. and p.programs[0].home_joints == original
    q = (10., *original[1:])
    tcp = world_tcp(kin, q, np.reshape(kin.model.base_matrix,(4,4)), np.reshape(p.cell.tcp_matrix,(4,4)))
    obstacle = np.eye(4)
    obstacle[:3,3] = tcp[:3,3]+tcp[:3,2]*40
    p.fixtures.append(Fixture("test fixture", (), {"kind":"box", "size_mm":[20.,20.,20.]}, tuple(obstacle.flat)))
    result = jog_checked(p, kin, original, win.station.axes, {}, goal=q)
    assert not result.ok and result.joints == original and "PE_COLLISION" in str(result.diagnostics)
