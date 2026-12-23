"""Reproducible offline planning checks against two independent demo snapshots."""
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from weldstudio import EXAMPLES
from weldstudio.collision.scene import StaticScene, build_world, check_world
from weldstudio.core.models import Fixture, PE_COLLISION
from weldstudio.core.project_io import load_project
from weldstudio.export import export_program
from weldstudio.robot.limits import check_limits
from weldstudio.robot.urdf_loader import load_urdf
from weldstudio.trajectory.optimize import optimize_torch_angles
from weldstudio.trajectory.plan import _Planner, _offset, plan_program, weld_targets
from weldstudio.trajectory.playback import evaluate_timeline
from weldstudio.trajectory.program import cell_mounts
from weldstudio.trajectory.rrt import check_joint_edge, plan_rrt_connect

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"/"bench_planning_3b.json"
SEED = 20261223


def cell():
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    arm = p.robots[0]
    return p, arm, load_urdf(arm, p.assets)


def trees(scene):
    return {id(t) for o in scene.indices.values() for t in (o.tree, *o.solid_trees)}


def summary(solved):
    return dict(status=solved.status, stations=len(solved.frames), duration_s=solved.duration_s,
                conflict_stations=len(solved.report.conflicts), code_counts=solved.report.code_counts,
                retried=solved.transitions_retried, lifted=solved.transitions_lifted,
                rrt=solved.transitions_rrt)


def verify(project, solved, scene):
    assert solved.status == "CLEAR" and not solved.report.code_counts
    assert solved.matches_source(project, scene.robot)
    for a, b in zip(solved.frames, solved.frames[1:]):
        assert a.t_s < b.t_s
        assert check_joint_edge(scene, a.joints_deg, b.joints_deg, a.positioner_joints, b.positioner_joints)
        frame = evaluate_timeline(solved, (a.t_s+b.t_s)/2)
        assert frame.joints_deg is not None and frame.status == "CLEAR"
    exported = export_program("fanuc_ls", project, solved, program_name="PLAN3B")
    assert exported.is_complete and not exported.metadata["unsafe"]
    assert exported.metadata["point_count"] == len(solved.frames)
    return dict(**summary(solved), midpoint_playback_checks=len(solved.frames)-1,
                all_edges_rechecked_step=.5, fanuc_ascii_bytes=len(exported.content),
                fanuc_points=exported.metadata["point_count"])


def experiment_a():
    p, m, k = cell()
    weld = p.welds[0]
    weld.work_angle_deg, weld.travel_angle_deg = 45., 0.
    scene = StaticScene(p, m, k, mounts=cell_mounts(p))
    indexes = trees(scene)
    before = plan_program(p, m, k, p.welds, static_scene=scene)
    assert before.report.code_counts.get(PE_COLLISION, 0) > 0
    start = perf_counter()
    result = optimize_torch_angles(p, m, k, weld, static_scene=scene, seed=SEED)
    seconds = perf_counter()-start
    assert result.feasible and weld.work_angle_deg == 45. and weld.travel_angle_deg == 0.
    weld.work_angle_deg, weld.travel_angle_deg = result.work_angle_deg, result.travel_angle_deg
    after = plan_program(p, m, k, p.welds, static_scene=scene, program=p.programs[0])
    checked = verify(p, after, scene)
    assert trees(scene) == indexes
    return dict(before=dict(**summary(before), work_angle_deg=45., travel_angle_deg=0.),
                search_s=seconds, evaluations=result.evaluations, optimization=asdict(result),
                after=checked, reused_rtrees=len(indexes))


def experiment_b():
    p, m, k = cell()
    # 340 mm vertical panel beside the seam. No exemptions for this fixture.
    pose = np.eye(4)
    pose[:3, 3] = [-84., 26., 180.]
    barrier = Fixture("高挡板", (), dict(kind="box", size_mm=[52., 32., 340.]),
                      tuple(pose.ravel().tolist()), id="barrier")
    p.fixtures.append(barrier)
    scene = StaticScene(p, m, k, mounts=cell_mounts(p))
    indexes = trees(scene)
    blocked = plan_program(p, m, k, p.welds, static_scene=scene, use_rrt=False)
    assert blocked.transitions_retried == (1,) and not blocked.transitions_lifted
    assert all(blocked.frames[s.index].phase == "transition" for s in blocked.report.conflicts)
    a = blocked.frames[0]
    b = [f for f in blocked.frames if f.phase == "transition"][-1]
    q0, q1, x0, x1 = a.joints_deg, b.joints_deg, a.positioner_joints, b.positioner_joints
    assert not check_joint_edge(scene, q0, q1, x0, x1)
    # Replay the fast path explicitly so the JSON records the discarded lift hits.
    planner = _Planner(scene, blocked.program, 5., 60., None, None, None, use_rrt=False)
    planner.previous, planner.axes = q0, x0
    goal = _offset(weld_targets(p, p.welds[0])[0][1], 30.)
    via = goal.copy()
    via[:3, 3] = (a.tcp_matrix[:3, 3]+goal[:3, 3])*.5
    via[2, 3] = max(a.tcp_matrix[2, 3], goal[2, 3])+30.
    raised = planner.solve(via)
    assert raised.solution is not None
    lift = planner.route([(raised.solution.q_deg, x0, via), (q1, x1, goal)])[2]
    hits = [dict(station=s.index, hits=s.hits) for s in lift if s.hits]
    assert hits and all(any(barrier.name in hit for hit in h["hits"]) for h in hits)
    start = perf_counter()
    path = plan_rrt_connect(scene, q0, q1, x0, x1, seed=SEED)
    runtime = perf_counter()-start
    assert path.success and path.raw_length_deg > path.pruned_length_deg > path.simplified_length_deg
    assert len(path.simplified_waypoints) < len(path.raw_waypoints)
    assert (path.dense_waypoints[0], path.dense_waypoints[-1]) == (q0, q1)
    collisions = violations = 0
    for q, axes in zip(path.dense_waypoints, path.dense_axes, strict=True):
        world = build_world(p, m, k, q, static_scene=scene, positioner_joints=axes)
        collisions += len(check_world(world))
        violations += len(check_limits(k, q)) + len(world.diagnostics)
    assert collisions == violations == 0
    for i in range(1, len(path.simplified_waypoints)):
        assert check_joint_edge(scene, path.simplified_waypoints[i-1], path.simplified_waypoints[i],
                                path.simplified_axes[i-1], path.simplified_axes[i], max_step_deg=.1)
    start = perf_counter()
    full = plan_program(p, m, k, p.welds, static_scene=scene, rrt_seed=SEED, program=p.programs[0])
    full_time = perf_counter()-start
    assert full.transitions_rrt == (1,) and not full.transitions_lifted
    assert tuple(f.joints_deg for f in full.frames if f.segment_index <= 1) == path.dense_waypoints
    checked = verify(p, full, scene)
    assert trees(scene) == indexes
    return dict(barrier=asdict(barrier), direct=summary(blocked),
                direct_hits=[dict(station=s.index, hits=s.hits) for s in blocked.report.conflicts],
                lift=dict(stations=len(lift), conflict_stations=len(hits), hits=hits, via_tcp=via.tolist()),
                rrt_s=runtime, rrt=asdict(path), raw_nodes=len(path.raw_waypoints),
                pruned_nodes=len(path.pruned_waypoints), simplified_nodes=len(path.simplified_waypoints),
                dense_stations=len(path.dense_waypoints), dense_collisions=collisions,
                dense_limit_violations=violations,
                max_dense_step_deg=float(abs(np.diff(path.dense_waypoints, axis=0)).max()),
                simplified_edges_rechecked_step=.1,
                reduction_pct=100*(1-path.simplified_length_deg/path.raw_length_deg),
                full_plan_s=full_time, after=checked, reused_rtrees=len(indexes))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable validation")
    data = dict(seed=SEED, discrete_only=True, max_step_deg=5., experiment_a=experiment_a(),
                experiment_b=experiment_b())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf8")
    for name in ("experiment_a", "experiment_b"):
        print(name, data[name]["after"])
    print(OUT)
