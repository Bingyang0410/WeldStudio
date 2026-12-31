import numpy as np
from weldstudio.trajectory.coordination import plan_coordination


def poses():
    out=[]
    for x in np.linspace(0., 10., 3):
        m=np.eye(4); m[0,3]=x; out.append(m)
    return out


def test_coordination_sampling_and_scurve():
    plan = plan_coordination(poses(), {"id":"A1", "limit":(-180.,180.)}, 0., 10., smooth="scurve")
    assert plan.status == "NOT_CHECKED" and len(plan.samples) > 5
    assert max(abs(b.positioner_deg-a.positioner_deg) for a,b in zip(plan.samples, plan.samples[1:])) <= 1.0 + 1e-9
    assert max(np.linalg.norm(np.asarray(b.tcp)[:3,3]-np.asarray(a.tcp)[:3,3]) for a,b in zip(plan.samples,plan.samples[1:])) <= 2.0 + 1e-9


def test_coordination_callback_blocks_export():
    plan = plan_coordination(poses(), {"id":"A1", "limit":(-180.,180.)}, 0., 10., collision_check=lambda q,a,p: False)
    assert plan.unsafe and plan.status == "UNSAFE" and plan.samples[0].diagnostics


def test_coordination_ik_and_diagnostics():
    def ik(pose, angle): return (angle, 0., 0.)
    plan = plan_coordination(poses(), {"id":"A1", "limit":(-180.,180.)}, 0., 3., ik=ik)
    assert plan.samples[-1].joints_deg[0] == 3.


def test_real_coordination_ir_four_brands_and_collision(tmp_path):
    import pytest
    from weldstudio import EXAMPLES
    from weldstudio.core.models import Fixture, WeldError
    from weldstudio.core.project_io import load_project, save_project, validate_project
    from weldstudio.trajectory.coordination import bind_motion
    from weldstudio.robot.urdf_loader import load_urdf
    from weldstudio.trajectory.plan import plan_program
    from weldstudio.export import export_program
    from weldstudio.agents.sim_tools import coord_preview
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    bind_motion(p, p.welds[0], "A1", 0, 10, "scurve", .8)
    path = tmp_path/"sync.weldproj"
    save_project(p, path)
    p = load_project(path)
    robot, program = p.robots[0], p.programs[0]
    kin = load_urdf(robot, p.assets)
    def plan():
        return plan_program(p, robot, kin, p.welds, program=program)
    solved = plan()
    frames = [f for f in solved.frames if f.phase == "weld"]
    assert coord_preview(solved)["clear"] and len(frames) > 150
    assert max(abs(a.positioner_joints["A1"][0]-b.positioner_joints["A1"][0])
               for a,b in zip(frames,frames[1:])) <= 1.
    tcp = np.stack([f.tcp_matrix[:3,3] for f in frames])
    assert np.linalg.norm(np.diff(tcp,axis=0),axis=1).max() <= 2.
    assert tcp[-1,1] == pytest.approx(150*np.sin(np.deg2rad(10))-5*np.cos(np.deg2rad(10)), abs=.001)
    for k in ("fanuc_ls", "abb_rapid", "yaskawa_inform", "kuka_krl"):
        result = export_program(k, p, solved)
        assert "SOFTWARE COORDINATION - VERIFY ON CONTROLLER" in result.text
        assert result.text.count("COORD_POINT") == len(frames)
        assert "COORD WELD" in result.text and "ratio 0.8" in result.text
    obstacle = np.eye(4)
    mid = frames[len(frames)//2].tcp_matrix
    obstacle[:3,3] = mid[:3,3]+mid[:3,2]*40.
    p.fixtures.append(Fixture("test clamp", (), {"kind":"box","size_mm":[20.,20.,20.]}, tuple(obstacle.flat)))
    blocked = plan()
    assert any(f.phase == "weld" and f.status == "COLLISION" for f in blocked.frames)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("fanuc_ls", p, blocked)
    assert "UNSAFE DRAFT" in export_program("fanuc_ls", p, blocked, allow_unsafe=True).text
    seg = program.segments[3]
    seg.positioner_targets = {"A1": (0.,)}
    with pytest.raises(WeldError, match="ERR_PROGRAM"):
        validate_project(p)
    seg.positioner_targets.clear()
    seg.positioner_motion["start_deg"] = 1.
    with pytest.raises(WeldError, match="ERR_PROGRAM"):
        validate_project(p)


def test_ui_motion_and_playback(qtbot):
    from weldstudio import EXAMPLES
    from weldstudio.app.main_window import MainWindow
    from weldstudio.core.project_io import load_project
    w = MainWindow()
    qtbot.addWidget(w, before_close_func=lambda obj: obj.modified(False))
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    p.welds[0].points[1].xyz = (-120., -5., 0.)
    w.set_project(p)
    w.select("weld", p.welds[0])
    fields = w.properties.fields
    fields["coord_end"].setValue(3.)
    fields["coord_apply"].click()
    assert p.programs[0].segments[3].positioner_motion["end_deg"] == 3.
    w.station.timer.stop()
    w.station.start()
    qtbot.waitUntil(lambda: not w.station.busy, timeout=30000)
    solved = w.station.solved
    assert solved and solved.status == "CLEAR", w.summary.text()
    for frame in solved.frames:
        if frame.phase == "weld":
            w.station.timeline.seek(frame.t_s)
            assert w.station.timeline.frame.positioner_joints == frame.positioner_joints
    assert w.station.timeline.frame.positioner_joints["A1"] == (3.,)
    w.modified(False)


def test_negative_numpy_check_cannot_grant_clearance():
    plan = plan_coordination(poses(), {"limit": (-90., 90.)}, 0., 10.,
                             ik=lambda tcp, angle: (0.,)*6,
                             limit_check=lambda q, angle: True,
                             singularity_check=lambda q, angle: (),
                             collision_check=lambda q, angle, tcp: np.bool_(angle != 5.))
    assert plan.status == "UNSAFE" and plan.reason == "PE_COLLISION"


def test_coordination_rate_survives_process_and_weave_edits(qtbot):
    import pytest
    from weldstudio import EXAMPLES
    from weldstudio.agents.commands import OfflineCommandParser
    from weldstudio.app.main_window import MainWindow
    from weldstudio.core.project_io import load_project
    from weldstudio.trajectory.coordination import bind_motion
    from weldstudio.trajectory.program import process_for
    win = MainWindow()
    qtbot.addWidget(win, before_close_func=lambda obj: obj.modified(False))
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    bind_motion(p, p.welds[0], "A1", 0, 10, "scurve", .6)
    win.set_project(p)
    win.select("setting", process_for(p, p.welds[0]))
    win.properties.fields["voltage_v"].setValue(24.)
    win.properties.fields["speed_mm_s"].setValue(9.)
    assert p.programs[0].segments[3].speed_mm_s == pytest.approx(5.4)
    qtbot.waitUntil(lambda: not win.station.busy and not win.station.timer.isActive(), timeout=30000)
    session = win.copilot.session
    proposal = session.prepare(OfflineCommandParser().parse("weave W001 1 on 0.3"))
    assert not proposal.blocked_reasons
    assert session.execute(proposal).ok
    assert win.project.programs[0].segments[3].speed_mm_s == pytest.approx(5.4)
    win.modified(False)
