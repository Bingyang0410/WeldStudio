import numpy as np
import pytest
from weldstudio.agents.commands import OfflineCommandParser
from weldstudio.core.models import PassSpec, WeldError, WeldPoint, WeldSeam
from weldstudio.core.schema import validate_pass
from weldstudio.welds.weave import WeavePattern, sample_weave, envelope_polygon


def seam():
    return WeldSeam("W1", [WeldPoint((0., 0., 0.), (1., 0., 0.)), WeldPoint((10., 0., 0.), (1., 0., 0.))])


def test_sampling_straight_is_backward_compatible():
    path = seam().points
    out = sample_weave(path, WeavePattern("straight", 5., speed_mm_s=10.))
    assert [p.xyz for p in out] == [p.xyz for p in path]
    assert all(p.offset_mm == 0 for p in out)


def test_sinusoid_width_and_envelope():
    out = sample_weave(seam().points, WeavePattern("sinusoid", 3., 2., speed_mm_s=10.), step_mm=.5)
    assert len(out) > 10
    assert min(np.diff([p.distance_mm for p in out])) >= .5
    assert max(abs(p.offset_mm) for p in out) <= 3.0 + 1e-9
    assert envelope_polygon(out)


def test_pass_schema_and_command():
    spec = PassSpec("Fill", weave=True, weave_width_mm=2., weave_pattern="circular", weave_frequency_hz=2.)
    validate_pass({**spec.__dict__}, 45., 0.)
    plan = OfflineCommandParser().parse("weave W001 1 on 4 1.5 0.2 zigzag")
    assert plan and plan.actions[0].tool == "weave"
    assert plan.actions[0].params["width_mm"] == 4.


def test_invalid_pattern_rejected():
    with pytest.raises(WeldError):
        validate_pass({"name":"x", "weave":True, "weave_width_mm":2., "weave_pattern":"bad"}, 45., 0.)

    with pytest.raises(ValueError):
        WeavePattern("zigzag", 21.)


def test_wave_phase_and_hold():
    sine = sample_weave(seam().points, WeavePattern("sinusoid", 2., speed_mm_s=12.))
    for point in sine:
        assert abs(point.xyz[1]+2*np.sin(3*np.pi*point.t_s)) < 1e-9
    wave = sample_weave(seam().points, WeavePattern("zigzag", 2., speed_mm_s=12.))
    assert any(p.dwell for p in wave)
    for a, b in zip(wave, wave[1:]):
        if b.dwell:
            assert b.xyz == a.xyz and b.t_s-a.t_s == pytest.approx(.2)


def test_sampled_real_planning_and_collision_rejection():
    from weldstudio import EXAMPLES
    from weldstudio.core.project_io import load_project
    from weldstudio.robot.urdf_loader import load_urdf
    from weldstudio.trajectory.plan import plan_program
    from weldstudio.export import export_program, build_ir
    project = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    robot = project.robots[0]
    kin = load_urdf(robot, project.assets)
    project.programs.clear()
    project.welds[0].points[-1].xyz = (-120., -5., 0.)
    for width in (.2, 4.):
        project.settings[0].passes = (PassSpec("Root", weave=True, weave_width_mm=width),)
        center = plan_program(project, robot, kin, project.welds)
        sampled = plan_program(project, robot, kin, project.welds, weave_strategy="sampled")
        assert center.status == "CLEAR" and len(sampled.frames) > len(center.frames)
        if width == 4.:
            assert sampled.status == "COLLISION"
            with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
                build_ir(project, center, weave_strategy="sampled")
            continue
        assert sampled.status == "CLEAR" and any(f.dwell_s for f in sampled.frames)
        for plugin in ("fanuc_ls", "abb_rapid", "yaskawa_inform", "kuka_krl"):
            native = export_program(plugin, project, center)
            text = "".join(f.text for f in native.files)
            assert "shape zigzag" in text
            if plugin == "fanuc_ls":
                assert "weavedata[1] = [1, 0.2, 1.5, 0.2, 0]" in text
                assert any("weavedata" in line for line in native.warnings)
            assert native.metadata["code_counts"] == center.report.code_counts
            result = export_program(plugin, project, sampled, weave_strategy="sampled")
            assert "SOFTWARE WEAVE" in result.text and "shape zigzag" not in result.text


def test_pass_editor_agent_confirmation_and_viewport(qtbot):
    from weldstudio import EXAMPLES
    from weldstudio.app.main_window import MainWindow
    from weldstudio.core.project_io import load_project, validate_project
    win = MainWindow()
    qtbot.addWidget(win, before_close_func=lambda obj: obj.modified(False))
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    win.set_project(p)
    session = win.copilot.session
    prepared = session.prepare(OfflineCommandParser().parse("weave W001 1 on 3 1.2 0.3 zigzag"))
    assert not prepared.blocked_reasons and not p.settings[0].passes
    result = session.execute(prepared)
    assert result.ok, result.error
    setting = next(s for s in p.settings if s.name == p.welds[0].settings["weld_process"])
    win.select("setting", setting)
    editor = win.properties.pass_editor
    editor.table.cellWidget(0, 10).setCurrentText("circular")
    editor.table.item(0, 13).setText("2")
    assert setting.passes[0].weave_pattern == "circular" and setting.passes[0].weave_shape_mm == 2
    validate_project(p)
    assert len(win.viewport.weave_actors) == 2
    assert win.viewport.weave_actors[0][1].mapper.dataset.n_cells > 10
    win.modified(False)


@pytest.mark.parametrize("text", ["weave W001 0 on 2", "weave W001 1 on 23", "weave W001 1 on 2 11",
                                  "weave W001 1 off 2", "jog robot tcp 21", "sense W001 import ../m.csv",
                                  "sense W001 import D:/test.exe", "coord W001 A1 0 10 linear 1.1"])
def test_m15_command_boundary(text):
    proposal = OfflineCommandParser().parse(text)
    assert not proposal or not proposal.actions
