"""Real indexed robot geometry, bounded search and end-to-end 3a regression."""
from copy import deepcopy

import numpy as np
import pytest

from weldstudio import EXAMPLES
from weldstudio.collision.checker import Obstacle
from weldstudio.collision.scene import StaticScene, build_world, check_world
from weldstudio.core.models import (
    Fixture, PE_COLLISION, PE_JOINT_LIMIT, PE_NOT_CHECKED, WeldError,
)
from weldstudio.core.project_io import load_project
from weldstudio.export import export_program
from weldstudio.robot.limits import check_limits, geometric_jacobian, manipulability_ratio
from weldstudio.robot.urdf_loader import load_urdf
from weldstudio.trajectory.optimize import optimize_torch_angles
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.playback import evaluate_timeline
from weldstudio.trajectory.program import cell_mounts
from weldstudio.trajectory.rrt import check_joint_edge, plan_rrt_connect


def block(center, size):
    pose = np.eye(4)
    pose[:3, 3] = center
    return Fixture("barrier", (), dict(kind="box", size_mm=size), tuple(pose.ravel().tolist()), id="barrier")


def cell(obstacle=None):
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    if obstacle:
        p.fixtures.append(obstacle)
    m = p.robots[0]
    return p, m, load_urdf(m, p.assets)


def test_angles_real_sweep_reuses_indices_and_exports(monkeypatch):
    p, m, k = cell()
    w = p.welds[0]
    w.work_angle_deg = 45.
    scene = StaticScene(p, m, k, mounts=cell_mounts(p))
    before = plan_program(p, m, k, [w], static_scene=scene)
    assert before.report.code_counts == {PE_COLLISION: 45}
    untouched = deepcopy(p)

    def fail(*args):
        pytest.fail("a candidate rebuilt the scene")

    monkeypatch.setattr(Obstacle, "__init__", fail)
    result = optimize_torch_angles(p, m, k, w, static_scene=scene)
    assert result.feasible and not result.code_counts and p == untouched
    assert 25 <= result.work_angle_deg <= 80 and -25 <= result.travel_angle_deg <= 25
    assert result.min_manipulability > .001 and result.min_joint_margin > 0.
    assert result.evaluations == 20
    assert all(c.stations >= 38 for c in result.candidates)
    assert any(c.code_counts and c.score > max(x.score for x in result.candidates if not x.code_counts)
               for c in result.candidates)  # better quality cannot excuse collisions
    w.work_angle_deg, w.travel_angle_deg = result.work_angle_deg, result.travel_angle_deg
    after = plan_program(p, m, k, [w], static_scene=scene, program=p.programs[0])
    assert after.status == "CLEAR" and not after.report.code_counts
    assert {f.phase for f in after.frames} == {"home", "transition", "approach", "weld", "retract"}
    assert min(manipulability_ratio(k, f.joints_deg) for f in after.frames) == pytest.approx(result.min_manipulability)
    J = geometric_jacobian(k, after.frames[-1].joints_deg)
    J[:3] /= k.reach_mm
    sv = np.linalg.svd(J, compute_uv=False)
    assert manipulability_ratio(k, after.frames[-1].joints_deg) == pytest.approx(sv[-1]/sv[0])
    assert export_program("fanuc_ls", p, after).metadata["point_count"] == len(after.frames)


def test_angles_refinement_seeded_and_repeatable():
    p, m, k = cell()
    scene = StaticScene(p, m, k, mounts=cell_mounts(p))
    options = dict(work_angle_range=(64., 70.), travel_angle_range=(0., 0.), static_scene=scene,
                   max_evaluations=8, seed=14)
    first, second = [optimize_torch_angles(p, m, k, p.welds[0], **options) for _ in range(2)]
    assert first == second and first.feasible and first.evaluations == 8


@pytest.mark.parametrize("center, phase", [((-72, -361, 568), "approach"), ((80, -369, 569), "retract")])
def test_no_false_acceptance_when_only_non_weld_phases_hit(center, phase):
    p, m, k = cell(block(center, [5., 5., 5.]))
    s = plan_program(p, m, k, p.welds, use_rrt=False)
    phases = {s.frames[x.index].phase for x in s.report.conflicts}
    assert phase in phases and "weld" not in phases
    result = optimize_torch_angles(p, m, k, p.welds[0], work_angle_range=(68., 68.), travel_angle_range=(0., 0.))
    assert not result.feasible and result.code_counts == s.report.code_counts
    assert result.reason == "no_feasible_candidate" and result.evaluations == 1


def test_angles_fail_closed_for_tight_limits_and_bad_ranges():
    p, m, k = cell()
    result = optimize_torch_angles(p, m, k, p.welds[0], max_evaluations=3, joint_limits={"J2": (-20., 150.)})
    assert not result.feasible and result.code_counts[PE_JOINT_LIMIT] > 0
    assert result.evaluations == 3
    with pytest.raises(WeldError, match="ERR_PROGRAM"):
        optimize_torch_angles(p, m, k, p.welds[0], work_angle_range=(80., 70.))


def test_angles_cancel_mid_candidate():
    p, m, k = cell()
    calls = 0

    def stop():
        nonlocal calls
        calls += 1
        return calls >= 12

    result = optimize_torch_angles(p, m, k, p.welds[0], cancel_check=stop)
    assert result.cancelled and not result.feasible and result.work_angle_deg is None
    assert result.code_counts[PE_NOT_CHECKED] > 0 and calls == 12


@pytest.fixture(scope="module")
def obstacle():
    p, m, k = cell(block([-84., 26., 180.], [52., 32., 340.]))
    scene = StaticScene(p, m, k, mounts=cell_mounts(p))
    blocked = plan_program(p, m, k, p.welds, static_scene=scene, use_rrt=False)
    assert blocked.status == "COLLISION" and blocked.transitions_retried == (1,)
    assert not blocked.transitions_lifted and not blocked.transitions_rrt
    assert [s.index for s in blocked.report.conflicts] == [2]
    assert set(blocked.report.samples[2].hits) == {"喷嘴 / barrier", "鹅颈 / barrier"}
    q0, q1 = blocked.frames[0].joints_deg, blocked.frames[4].joints_deg
    return scene, q0, q1, {"A1": (0.,)}, blocked.frames[2].joints_deg


def test_rrt_waypoints_pruning_shortcuts_dense_checks_and_seed(obstacle):
    scene, a, b, x, _ = obstacle
    assert not check_joint_edge(scene, a, b, x, x)
    r = plan_rrt_connect(scene, a, b, x, x)
    assert r.success and r == plan_rrt_connect(scene, a, b, x, x, seed=20261223)
    assert r.iterations > 0 and r.raw_length_deg > r.pruned_length_deg > r.simplified_length_deg
    assert len(r.simplified_waypoints) <= len(r.pruned_waypoints) < len(r.raw_waypoints)
    assert r.simplified_length_deg <= r.raw_length_deg*.9
    for points in (r.raw_waypoints, r.pruned_waypoints, r.simplified_waypoints, r.dense_waypoints):
        assert points[0] == a and points[-1] == b
    assert np.max(abs(np.diff(r.dense_waypoints, axis=0))) <= 5.+1e-10
    for q, axes in zip(r.dense_waypoints, r.dense_axes, strict=True):
        world = build_world(scene.project, scene.robot, scene.kin, q, static_scene=scene, positioner_joints=axes)
        assert not check_limits(scene.kin, q) and not world.diagnostics and not check_world(world)
    for u, v in zip(r.simplified_waypoints, r.simplified_waypoints[1:]):
        assert check_joint_edge(scene, u, v, x, x, max_step_deg=.1)


def test_edge_catches_obstacle_between_clear_commands(obstacle):
    scene, a, b, x, _ = obstacle
    # With 30 degrees there is only one commanded interval, both endpoints clear.
    assert check_joint_edge(scene, a, a, x, x)
    assert check_joint_edge(scene, b, b, x, x)
    assert not check_joint_edge(scene, a, b, x, x, max_step_deg=30.)
    assert not check_joint_edge(scene, a, a, x, x, joint_limits={"J2": (-70., 120.)})
    assert not check_joint_edge(scene, a, a, x, {"A1": [200.]})
    with pytest.raises(WeldError, match="ERR_PROGRAM"):
        check_joint_edge(scene, a, b, x, x, max_step_deg=0.)


def test_fast_routes_cannot_skip_barrier_between_endpoints(obstacle):
    scene, _, _, _, _ = obstacle
    p = scene.project
    s = plan_program(p, scene.robot, scene.kin, p.welds, static_scene=scene,
                     max_joint_step_deg=30., use_rrt=False)
    assert s.status == "COLLISION" and s.transitions_retried == (1,)
    assert not s.transitions_lifted and not s.transitions_rrt
    assert any("喷嘴 / barrier" in sample.hits for sample in s.report.conflicts)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("fanuc_ls", p, s)


def test_rrt_synchronized_turntable(obstacle):
    scene, a, b, x, _ = obstacle
    end = {"A1": (-2.,)}
    r = plan_rrt_connect(scene, a, b, x, end, shortcut_iters=4)
    assert r.success and r.iterations > 0
    assert r.dense_axes[0] == x and r.dense_axes[-1] == end
    positions = [v["A1"][0] for v in r.dense_axes]
    assert min(positions) == -2 and max(positions) == 0
    assert np.all(np.diff(positions) <= 0) and len(set(positions)) > 2
    for i in range(1, len(r.simplified_waypoints)):
        assert check_joint_edge(scene, r.simplified_waypoints[i-1], r.simplified_waypoints[i],
                                r.simplified_axes[i-1], r.simplified_axes[i])


def test_rrt_cancel_budget_and_impossible_endpoints(obstacle):
    scene, a, b, x, bad = obstacle
    calls = 0

    def cancel():
        nonlocal calls
        calls += 1
        return calls == 40

    for start, goal, options, expected in (
            (bad, b, {}, "start_in_collision"), (a, bad, {}, "goal_in_collision"),
            (a, b, dict(joint_limits={"J2": (-70., 150.)}), "start_out_of_limits"),
            (a, b, dict(max_iters=0), "max_iters_exceeded"),
            (a, b, dict(max_iters=2, goal_bias=1.), "max_iters_exceeded"),
            (a, b, dict(cancel_check=cancel), "cancelled")):
        r = plan_rrt_connect(scene, start, goal, x, x, **options)
        assert not r.success and r.reason == expected
        assert not r.simplified_waypoints and not r.dense_waypoints
    assert calls == 40


def test_integrated_rrt_and_export_no_fallback_on_failure(obstacle):
    scene, _, _, _, _ = obstacle
    p, m, k = scene.project, scene.robot, scene.kin
    fail = plan_program(p, m, k, p.welds, static_scene=scene, rrt_max_iters=0)
    assert fail.status == "COLLISION" and not fail.transitions_rrt
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("fanuc_ls", p, fail)
    s = plan_program(p, m, k, p.welds, static_scene=scene, program=p.programs[0], use_rrt=True)
    assert s.transitions_rrt == (1,) and s.transitions_retried == (1,) and not s.transitions_lifted
    assert s.status == "CLEAR" and not s.report.code_counts and s.matches_source(p, m)
    assert all(i == sm.index for i, sm in enumerate(s.report.samples))
    for a, b in zip(s.frames, s.frames[1:]):
        assert a.t_s < b.t_s
        mid = evaluate_timeline(s, (a.t_s+b.t_s)/2)
        assert mid.status == "CLEAR" and np.allclose(mid.joints_deg, np.mean([a.joints_deg, b.joints_deg], axis=0))
    export = export_program("fanuc_ls", p, s)
    assert export.is_complete and not export.metadata["unsafe"]
    assert export.text.count("GP1:") == len(s.frames)


def test_cancel_during_rrt_does_not_publish_rejected_transfer(obstacle, monkeypatch):
    from weldstudio.trajectory import plan
    scene, _, _, _, _ = obstacle
    entered = False

    def search(*args, **kwargs):
        nonlocal entered
        entered = True
        return plan_rrt_connect(*args, **kwargs)

    monkeypatch.setattr(plan, "plan_rrt_connect", search)
    s = plan_program(scene.project, scene.robot, scene.kin, scene.project.welds,
                     static_scene=scene, cancel_check=lambda: entered)
    assert s.cancelled and s.status == "NOT_CHECKED" and not s.transitions_rrt
    assert all(f.joints_deg is None and f.diagnostics[0].code == PE_NOT_CHECKED for f in s.frames[1:])
