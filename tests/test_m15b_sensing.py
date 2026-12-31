import numpy as np
import pytest
from weldstudio.core.models import WeldError
from weldstudio.correction.touch import TouchMeasurement, TouchProbePlan, TouchPoint, solve_touch_correction
from weldstudio.sensing.probe_plan import plan_weld_probe
from weldstudio.sensing.loop import measurements_from_points, import_measurements
from weldstudio.core.models import WeldPoint, WeldSeam


def seam():
    return WeldSeam("W1", [WeldPoint((float(i), 0., 0.), (0., 0., 1.)) for i in range(8)])


def test_weld_probe_sequence_and_collision_gate():
    p = plan_weld_probe(seam(), count=4)
    assert [x.kind for x in p.points] == ["safe", "contact", "contact", "contact", "contact", "retract"]
    with pytest.raises(WeldError, match="ERR_TOUCH_COLLISION"):
        plan_weld_probe(seam(), count=4, collision_check=lambda point: point.index != 2)


def test_measurement_import_and_translation_fit(tmp_path):
    p = plan_weld_probe(seam(), count=6)
    offset = np.array([8., -2., 1.])

    # A translation-only plan has full rank when normals are varied. Construct
    # a compact synthetic probe for the solver contract.
    points = tuple(TouchPoint((float(i%3), float(i//3), 0.), ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))[i%3], (0.,0.,0.)) for i in range(6))
    tp = TouchProbePlan("P", points, 15., 40., 3, 3, tuple(np.eye(4).ravel()))
    vals = tuple(TouchMeasurement(i, True, tuple(np.asarray(x.target)+offset)) for i, x in enumerate(points))
    detail = solve_touch_correction(tp, vals, mode="translation")
    assert detail.converged and detail.rms_mm < 1e-6
    path = tmp_path / "m.csv"
    path.write_text("1,2,3\n4,5,6\n7,8,9\n", encoding="utf-8")
    assert import_measurements(path).shape == (3,3)
    assert sum(m.hit for m in measurements_from_points(p, import_measurements(path), tolerance_mm=100.)) >= 3


def test_degenerate_hits_rejected():
    points = tuple(TouchPoint((float(i),0.,0.), (0.,0.,1.), (0.,0.,10.)) for i in range(6))
    tp = TouchProbePlan("P", points, 15., 40., 3, 1, tuple(np.eye(4).ravel()))
    vals = tuple(TouchMeasurement(i, i == 0, (0.,0.,1.)) for i in range(6))
    with pytest.raises(WeldError, match="ERR_TOUCH_DEGENERATE"):
        solve_touch_correction(tp, vals)


def test_fitted_offset_uses_true_rank_and_rechecks_each_motion():
    from weldstudio import EXAMPLES
    from weldstudio.core.project_io import load_project
    from weldstudio.robot.urdf_loader import load_urdf
    from weldstudio.cad.importer import read_geometry
    from weldstudio.correction import manual_correction
    from weldstudio.sensing import run_sensing_loop, sensing_block, plan_laser_points
    from weldstudio.trajectory.plan import plan_program
    from weldstudio.export import export_program
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    robot = p.robots[0]
    kin = load_urdf(robot, p.assets)
    weld, part = p.welds[0], p.parts[0]
    geo = read_geometry(part)
    plan = plan_weld_probe(weld, part=part, geometry=geo, count=32)
    assert plan.as_touch_plan(part.id).rank == 6
    assert len(plan_laser_points(weld, part=part, geometry=geo).points) == 3
    result = run_sensing_loop(p, weld, part, geo, plan=plan, noise_mm=.1,
                              true_offset_matrix=manual_correction(8, 0, 0, 0, 0, 2).offset_matrix)
    from weldstudio.agents.sim_tools import READ_ONLY_TOOLS
    check = READ_ONLY_TOOLS["simulate_touch_probe"](part, geo, weld,
              manual_correction(8, 0, 0, 0, 0, 2).offset_matrix, noise_mm=.1)
    assert check["converged"] and check["rms_mm"] == pytest.approx(result.detail.rms_mm)
    assert result.detail.rms_mm < .3 and result.needs_recompute and not weld.needs_recompute
    assert result.correction.offset_matrix[3] == pytest.approx(8, abs=.3)
    weld.points[1].xyz = (-120., -5., 0.)
    weld.sensing = sensing_block(plan_weld_probe(weld, count=3))
    def replan(project):
        return plan_program(project, robot, kin, project.welds, program=project.programs[0])
    with pytest.raises(WeldError, match="ERR_SENSE"):
        run_sensing_loop(p, weld, part, geo, plan=plan, measurements=result.measurements, replan=lambda p: None)
    verified = run_sensing_loop(p, weld, part, geo, plan=plan, measurements=result.measurements, replan=replan)
    assert verified.replanned and not verified.needs_recompute and verified.solved.status == "CLEAR"
    solved = replan(p)
    assert solved.status == "CLEAR"
    assert [f.sense_index for f in solved.frames if f.sense_index is not None] == [0, 1, 2]
    for k in ("fanuc_ls", "abb_rapid", "yaskawa_inform", "kuka_krl"):
        text = export_program(k, p, solved).text
        assert "SENSE WELD" in text and text.count("SENSE_POINT") == 3
    weld.sensing["points"][0]["xyz"] = (-140., 10., -25.)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("abb_rapid", p, solved)
    bad = replan(p)
    assert "PE_COLLISION" in bad.report.code_counts
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("fanuc_ls", p, bad)


def test_sensing_ui_csv_fit(qtbot, tmp_path):
    from weldstudio import EXAMPLES
    from weldstudio.app.main_window import MainWindow
    from weldstudio.app.correction_dialog import CorrectionDialog
    from weldstudio.core.project_io import load_project
    window = MainWindow()
    qtbot.addWidget(window, before_close_func=lambda obj: obj.modified(False))
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    window.set_project(p)
    dialog = CorrectionDialog(window)
    qtbot.addWidget(dialog)
    dialog.tabs.setCurrentIndex(1)
    plan = dialog.plan_sensing()
    assert len(window.viewport.probe_actors) == 3*len(plan.contact_points)
    path = tmp_path/"probe.csv"
    np.savetxt(path, np.array([v.xyz for v in plan.contact_points])+[.2, .05, -.1], delimiter=",")
    dialog.solve_sensing(path)
    qtbot.waitUntil(lambda: not dialog.busy, timeout=15000)
    assert dialog.sense_result and dialog.apply_sense.isEnabled(), dialog.sense_info.text()
    assert "RMS" in dialog.sense_info.text() and "命中率" in dialog.sense_info.text()
    assert not p.welds[0].sensing
    dialog.reject()
    assert not window.viewport.probe_actors


def test_missing_and_collapsed_observations():
    probe = plan_weld_probe(seam(), count=6)
    assert probe.as_touch_plan("part").translation_rank == 1
    assert len({p.xyz for p in probe.contact_points}) == 6
    misses = measurements_from_points(probe, np.zeros((0, 3)))
    with pytest.raises(WeldError, match="ERR_TOUCH_DEGENERATE"):
        solve_touch_correction(probe.as_touch_plan("part"), misses)


def test_apply_ui_keeps_program_targets_and_rechecks_offset(qtbot):
    from weldstudio import EXAMPLES
    from weldstudio.app.main_window import MainWindow
    from weldstudio.app.correction_dialog import CorrectionDialog
    from weldstudio.core.project_io import load_project
    from weldstudio.export import export_program
    from weldstudio.sensing import sensing_block
    from weldstudio.trajectory.diagnostics import fully_clear
    window = MainWindow()
    qtbot.addWidget(window, before_close_func=lambda obj: obj.modified(False))
    project = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    weld = project.welds[0]
    weld.points[1].xyz = (-120., -5., 0.)
    weld.sensing = sensing_block(plan_weld_probe(weld, count=3))
    window.set_project(project)
    dialog = CorrectionDialog(window)
    qtbot.addWidget(dialog)
    dialog.tabs.setCurrentIndex(1)
    assert len(dialog.plan_sensing().contact_points) == 32
    dialog.solve_sensing()
    qtbot.waitUntil(lambda: not dialog.busy, timeout=15000)
    assert dialog.sense_result and "保留原程序 3 个" in dialog.sense_info.text()
    dialog.apply_sense.click()
    qtbot.waitUntil(lambda: not window.station.busy, timeout=30000)
    solved = window.station.solved
    assert window.correction and fully_clear(solved), window.summary.text()
    assert len(weld.sensing["points"]) == 3
    assert export_program("abb_rapid", project, solved).text.count("SENSE_POINT") == 3
    window.modified(False)


def test_planar_bearing_surface_constraint_blocks_table_sink():
    from weldstudio import EXAMPLES
    from weldstudio.cad.importer import read_geometry
    from weldstudio.core.project_io import load_project
    from weldstudio.correction import manual_correction
    from weldstudio.robot.urdf_loader import load_urdf
    from weldstudio.sensing import run_sensing_loop, sensing_block
    from weldstudio.trajectory.plan import plan_program

    # Purely horizontal planes (normal = +Z) have zero XY/Yaw observability and must be rejected.
    z_only = tuple(TouchPoint((float(i), float(i % 2), 0.), (0., 0., 1.), (float(i), float(i % 2), 15.))
                   for i in range(6))
    tp_deg = TouchProbePlan("P", z_only, 15., 40., 3, 1, tuple(np.eye(4).ravel()))
    vals_deg = tuple(TouchMeasurement(i, True, (float(i), float(i % 2), 0.1)) for i in range(6))
    with pytest.raises(WeldError, match="ERR_TOUCH_DEGENERATE"):
        solve_touch_correction(tp_deg, vals_deg, mode="planar")

    # On a flush-mounted T-joint with 0.1 mm 3D measurement noise, planar mode keeps ΔZ=Rx=Ry=0 exactly.
    p = load_project(EXAMPLES / "demo_mvp2_cell.weldproj")
    robot = p.robots[0]
    kin = load_urdf(robot, p.assets)
    weld, part = p.welds[0], p.parts[0]
    geo = read_geometry(part)
    weld.points[1].xyz = (-120., -5., 0.)
    plan = plan_weld_probe(weld, part=part, geometry=geo, count=32)
    res = run_sensing_loop(
        p, weld, part, geo, plan=plan, correction_mode="planar", noise_mm=0.1,
        true_offset_matrix=manual_correction(8., -3., 0., 0., 0., 2.).offset_matrix,
    )
    mat = np.reshape(res.correction.offset_matrix, (4, 4))
    assert res.detail.mode == "planar" and res.detail.rank == 3 and res.detail.converged
    assert abs(mat[2, 3]) == 0.0 and np.allclose(mat[2, :3], (0., 0., 1.)) and np.allclose(mat[:3, 2], (0., 0., 1.))
    assert mat[0, 3] == pytest.approx(8., abs=.35) and mat[1, 3] == pytest.approx(-3., abs=.35)
    weld.sensing = sensing_block(plan_weld_probe(weld, count=3))
    verified = run_sensing_loop(
        p, weld, part, geo, plan=plan, correction_mode="planar", measurements=res.measurements,
        replan=lambda proj: plan_program(proj, robot, kin, proj.welds, program=proj.programs[0]),
    )
    assert verified.replanned and verified.solved.status == "CLEAR"
