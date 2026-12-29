"""M14 regression fixtures use only the bundled six-axis demo and in-memory geometry."""
from dataclasses import replace
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import trimesh

from scripts.verify_m12a_agent_engine import demo, dual
from weldstudio.collision.checker import Obstacle, reference_collision
from weldstudio.collision.scene import StaticScene, build_world, build_dual_home_world, check_world
from weldstudio.core.models import Fixture, PE_CODES, PE_COLLISION, PHASES, WeldError
from weldstudio.export import export_program
from weldstudio.robot import kinematics as ik, load_robot
from weldstudio.trajectory.diagnostics import diagnose_plan, fully_clear, planning_summary
from weldstudio.trajectory.dual_plan import _scenes, plan_dual_program
from weldstudio.trajectory.optimize import optimize_torch_angles
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.program import cell_mounts, home_axes
from weldstudio.trajectory import rrt


def test_headless_and_frozen_sets():
    assert len(PHASES) == 6 and len(PE_CODES) == 10
    subprocess.run([sys.executable, "-c", """
import importlib, pkgutil, sys
for group in ('agents', 'robot', 'collision', 'welds', 'trajectory'):
    package = importlib.import_module('weldstudio.'+group)
    for m in pkgutil.walk_packages(package.__path__, package.__name__+'.'):
        importlib.import_module(m.name)
assert not set(n.split('.')[0] for n in sys.modules) & {'PySide6','shiboken6','vtk','vtkmodules','pyvista'}
"""], check=True)


def obstacle(p, xyz, size):
    m = np.eye(4)
    m[:3, 3] = xyz
    p.fixtures.append(Fixture("挡块", (), dict(kind="box", size_mm=size), tuple(m.flat)))


def compare(w):
    with reference_collision():
        reference = check_world(w)
    actual = check_world(w)
    assert bool(actual) == bool(reference)
    assert [(h.pair, h.kind) for h in actual] == [(h.pair, h.kind) for h in reference]
    return actual


@pytest.mark.parametrize("gap", [-1e-4, 0., 5e-8, 1e-4])
def test_contact_near_boundary(gap):
    a = Obstacle(trimesh.creation.box([2.]*3))
    b = Obstacle(trimesh.creation.box([2.]*3))
    matrix = np.eye(4)
    matrix[0, 3] = 2.+gap
    with reference_collision():
        ref = a.contact(b, matrix)
    got = a.contact(b, matrix)
    assert bool(got) == bool(ref) == (gap < 1e-7)


def test_moving_tree_and_wide_faces_match_oracle():
    dense = Obstacle(trimesh.creation.icosphere(subdivisions=4, radius=50.))
    thin = Obstacle(trimesh.creation.box([250., 250., 1.]))
    for tool in (thin, dense):
        for z in (100.0001, 99.9999, 49.99):
            m = np.eye(4)
            m[:3, :3] = Rotation.from_euler("z", 31., degrees=True).as_matrix()
            m[:3, 3] = (0., 0., z)
            ref = dense.reference_contact(tool, m)
            got = dense.contact(tool, m)
            assert bool(got) == bool(ref)
            if got:
                assert got.kind == ref.kind and got.point == pytest.approx(ref.point, abs=1e-9)
    # No overlapping surface, but a complete enclosure in either order.
    outer = Obstacle(trimesh.creation.box([160.]*3))
    for target, tool in ((dense, outer), (outer, dense)):
        assert target.contact(tool, np.eye(4)).kind == target.reference_contact(tool).kind == "contained"


def test_moving_cell_complete_pairs():
    p, g, _ = demo(obstacle=True)
    obstacle(p, (-80., 0., 140.), [48.]*3)
    robot = p.robots[0]
    k = load_robot(robot, p.assets)
    sc = StaticScene(p, robot, k, geometry=g, mounts=cell_mounts(p))
    a = plan_program(p, robot, k, p.welds, static_scene=sc, use_rrt=False)
    observed = []
    for f in a.frames:
        observed.append(bool(compare(build_world(p, robot, k, f.joints_deg, static_scene=sc,
                                                 positioner_joints=f.positioner_joints))))
    assert any(observed) and not all(observed)


def test_dual_inverted_gantry_and_sync():
    p, g, _ = dual()
    ks = [load_robot(r, p.assets) for r in p.robots]
    for delta in (0., 30., 290., 695.):
        axes = {pos.id: (pos.axes[0].home+sign*delta,) for pos, sign in zip(p.positioners, (1, -1))}
        hits = compare(build_dual_home_world(p, ks, g, axes))
        if delta == 0.:
            assert not hits
        elif delta == 695.:
            assert hits
    joint = plan_dual_program(p, ks, geometry=g)
    assert joint.status == "CLEAR" and joint.matches_verification()
    assert joint.checked_frames == joint.total_frames == len(joint.sample_times_s)
    assert joint.planning_details["failed_stage"] is None


def test_numerical_recovery_is_not_geometric_rejection(monkeypatch):
    p, _, _ = demo()
    k = load_robot(p.robots[0], p.assets)
    target = ik.fk(k, [-164.7563086636648, -26.388907374516037, -146.31499225388484,
                       -117.49275358369626, 35.38387227053033, 348.57111295224286])
    with monkeypatch.context() as m:
        m.setattr(ik, "recovery_seeds", lambda kin: [])
        old = ik.solve_ik(k, target, prev_q=k.model.joint_zeros)
    assert old.solution is None and old.diagnostics[0].detail["reason"] == "search_exhausted"
    result = ik.solve_ik(k, target, prev_q=k.model.joint_zeros)
    assert result.solution and result.solution.converged and result.attempts > old.attempts
    assert result.solution.residual_mm < .1 and result.solution.orientation_error_rad < .001
    # A known wrist ball, offset and reference pose yield different distances.
    beyond = np.diag([1., -1., -1., 1.])
    beyond[:3, 3] = np.asarray(k.reach_center_mm) + [0., 0., k.reach_mm-1.]
    far = ik.solve_ik(k, beyond, prev_q=k.model.joint_zeros)
    d = far.diagnostics[0].detail
    assert d["reason"] == "outside_wrist_envelope" and far.attempts == 0
    assert d["wrist_gap_mm"] == d["nearest_distance_mm"] != d["reference_residual_mm"]


def test_collision_only_switches_real_wrist_and_rechecks():
    p, _, _ = demo()
    r = p.robots[0]
    k = load_robot(r, p.assets)
    p.parts, p.fixtures, p.positioners, p.programs = [], [], [], []
    w = p.welds[0]
    w.points = [replace(w.points[0], xyz=(x, -35., 90.)) for x in (30., 60.)]
    w.work_angle_deg, w.part_id, w.part_ids = 65., None, ()
    obstacle(p, [17.90873001, -24.47799411, 188.83290812], [6.]*3)
    a = plan_program(p, r, k, [w], rrt_max_iters=0)
    assert a.candidates[0]["rejected"] == PE_COLLISION
    assert a.candidates[0]["routes"][0]["reason"] == "max_iterations"
    assert a.candidates[1]["branch"] == 1 and fully_clear(a)
    assert a.planning_details["checked_frames"] == len(a.frames)
    with reference_collision():
        again = plan_program(p, r, k, [w], rrt_max_iters=0)
    assert fully_clear(again) and len(again.frames) == len(a.frames)
    np.testing.assert_allclose([f.joints_deg for f in a.frames], [f.joints_deg for f in again.frames])


def test_automatic_station_retry_respects_explicit_targets():
    p, g, _ = dual()
    ks = [load_robot(r, p.assets) for r in p.robots]
    scene = _scenes(p, ks, g)[p.robots[0].id]
    w = p.welds[0]
    w.work_angle_deg = 55.
    a = plan_program(scene.project, scene.robot, scene.kin, [w], static_scene=scene, rrt_max_iters=0)
    assert fully_clear(a) and a.candidates[0]["rejected"] == PE_COLLISION
    assert a.candidates[-1]["offset_mm"] == 150. and a.matches_source(scene.project, scene.robot)
    q = next(f.positioner_joints[scene.carrier.id][0] for f in a.frames if f.phase == "weld")
    b = plan_program(scene.project, scene.robot, scene.kin, [w], static_scene=scene,
                     rrt_max_iters=0, positioner_joints={scene.carrier.id: (q-150.,)})
    assert b.status == "COLLISION" and all(c["offset_mm"] == 0 for c in b.candidates)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("fanuc_ls", scene.project, b)


def test_all_rejected_preserve_hits_and_audit():
    p, g, _ = demo(obstacle=True)
    r = p.robots[0]
    k = load_robot(r, p.assets)
    a = plan_program(p, r, k, p.welds)
    info = a.planning_details
    assert a.status == "COLLISION" and info["collision_pairs"]
    assert info["first_error"]["t_s"] == a.frames[info["first_error"]["index"]].t_s
    assert info["checked_frames"] == info["total_frames"] == len(a.frames)
    assert info["first_error"]["index"] == next(i for i, s in enumerate(a.report.samples) if s.codes)
    assert all(c.get("rejected") for c in info["candidates"])
    diag = diagnose_plan(p, a, k, g)
    text = planning_summary(diag.planning_details)
    assert "已检" in text and "禁止导出" in text and "RRT" in text and "挡块" in text
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("fanuc_ls", p, a)
    # Even a different angle cannot authorize a program through the blocking plate.
    blocked = optimize_torch_angles(p, r, k, p.welds[0], max_evaluations=2)
    assert not blocked.feasible
    stopped = plan_program(p, r, k, p.welds, cancel_check=lambda: True)
    assert stopped.planning_details["checked_frames"] == 0
    assert stopped.planning_details["rrt_reason"] == "cancelled"


def test_rrt_reuses_only_exact_directed_edges(monkeypatch):
    p, g, _ = demo()
    obstacle(p, (-84., 26., 180.), [52., 32., 340.])
    r = p.robots[0]
    k = load_robot(r, p.assets)
    sc = StaticScene(p, r, k, geometry=g, mounts=cell_mounts(p))
    direct = plan_program(p, r, k, p.welds, static_scene=sc, use_rrt=False)
    start = direct.frames[0].joints_deg
    end = [f for f in direct.frames if f.phase == "transition"][-1].joints_deg
    x = home_axes(p)
    fast = rrt.plan_rrt_connect(sc, start, end, x, x)
    assert fast.success and fast.iterations and fast.raw_length_deg > fast.simplified_length_deg
    original = rrt._check_joint_edge

    def exhaustive(*args, **kwargs):
        kwargs.pop("_poses", None)
        return original(*args, **kwargs)

    monkeypatch.setattr(rrt, "_check_joint_edge", exhaustive)
    slow = rrt.plan_rrt_connect(sc, start, end, x, x)
    assert fast == slow
    for a, b in zip(fast.simplified_waypoints, fast.simplified_waypoints[1:]):
        assert rrt.check_joint_edge(sc, a, b, x, x)


def test_f9_precheck_and_complete_revalidation():
    p, g, _ = dual()
    sc = _scenes(p, [load_robot(r, p.assets) for r in p.robots], g)[p.robots[0].id]
    w = p.welds[0]
    result = optimize_torch_angles(sc.project, sc.robot, sc.kin, w, static_scene=sc, max_evaluations=5)
    assert {c.work_angle_deg for c in result.candidates} >= {25., 38.75, 55., 65.}
    assert any(c.rejection and not c.stations for c in result.candidates)
    p, _, _ = demo()
    r = p.robots[0]
    kin = load_robot(r, p.assets)
    w = p.welds[0]
    w.work_angle_deg = 45.
    result = optimize_torch_angles(p, r, kin, w, max_evaluations=7)
    assert result.feasible
    w.work_angle_deg, w.travel_angle_deg = result.work_angle_deg, result.travel_angle_deg
    assert fully_clear(plan_program(p, r, kin, [w]))
