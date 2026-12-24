"""Differential checks against the original SAT and bidirectional solid oracle."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import trimesh

from scripts.bench_m5_collision_accel import compare_plans, demo, tee
from weldstudio.collision.checker import Obstacle, reference_collision
from weldstudio.collision.scene import StaticScene, build_world, check_world
from weldstudio.core.models import Fixture, PE_COLLISION, PE_JOINT_LIMIT, PE_NOT_CHECKED
from weldstudio.robot import load_robot
from weldstudio.trajectory.plan import plan_program


def pose(xyz, rotation=None):
    m = np.eye(4)
    m[:3, 3] = xyz
    if rotation is not None:
        m[:3, :3] = rotation
    return m


def compare_pair(target, tool, m):
    before = target.reference_contact(tool, m)
    after = target.contact(tool, m)
    assert (after is None) == (before is None)
    if before is None:
        return None
    assert before.kind == after.kind
    assert after.point is not None and np.isfinite(after.point).all()
    np.testing.assert_allclose(after.point, before.point, atol=1e-9, rtol=0)
    points = (tool.mesh if isinstance(tool, Obstacle) else tool).vertices @ m[:3, :3].T + m[:3, 3]
    for lo, hi in [target.bounds, (points.min(0), points.max(0))]:
        assert np.all(after.point >= lo-1e-6) and np.all(after.point <= hi+1e-6)
    return after.kind


@pytest.mark.parametrize("xyz,expected", [
    ((2, 0, 0), "surface"), ((2, 2, 0), "surface"), ((2, 2, 2), "surface"),
    ((2+5e-8, 0, 0), "surface"), ((2+1e-4, 0, 0), None), ((2+.01, 0, 0), None),
    ((0, 0, 0), "surface"),
])
def test_closed_boxes_touch_and_separation(xyz, expected):
    a, b = [Obstacle(trimesh.creation.box([2]*3)) for _ in range(2)]
    assert compare_pair(a, b, pose(xyz)) == expected
    moved = b.mesh.copy().apply_translation(xyz)
    assert a.intersects(moved) == (expected is not None)
    assert compare_pair(a, moved, np.eye(4)) == expected


def test_coplanar_and_single_vertex_on_open_face():
    face = trimesh.Trimesh([[-3, -2, 0], [3, -2, 0], [0, 4, 0]], [[0, 1, 2]], process=False)
    tip = trimesh.Trimesh([[0, 0, 0], [1, 2, 1], [0, 1, 2]], [[0, 1, 2]], process=False)
    target = Obstacle(face)
    assert compare_pair(target, Obstacle(face.copy()), pose((.5, 0, 0))) == "surface"
    assert compare_pair(target, Obstacle(tip), np.eye(4)) == "surface"
    assert compare_pair(target, tip, pose((0, 0, .0001))) is None
    assert compare_pair(Obstacle(trimesh.creation.box([20]*3)), target, np.eye(4)) == "contained"


def test_bidirectional_containment_in_later_component_and_open_shell():
    parts = [trimesh.creation.box([4]*3).apply_translation([x, 0, 0]) for x in (-20, 0, 20)]
    nested = trimesh.util.concatenate([trimesh.creation.box().apply_translation([x, 0, 0])
                                       for x in (-10, 20)])
    large = Obstacle(trimesh.util.concatenate(parts))
    small = Obstacle(nested)
    for target, tool in [(large, small), (small, large)]:
        for other in (tool, tool.mesh):
            assert compare_pair(target, other, np.eye(4)) == "contained"
    shell = parts[1].copy()
    shell.update_faces(np.arange(len(shell.faces)-2))
    assert not shell.is_watertight
    assert compare_pair(Obstacle(shell), Obstacle(trimesh.creation.box()), np.eye(4)) is None


def test_random_rotations_full_and_cached_bvh_queries():
    rng = np.random.default_rng(524)
    a = Obstacle(trimesh.creation.icosphere(subdivisions=2, radius=5.))
    b = Obstacle(trimesh.creation.icosphere(subdivisions=2, radius=2.))
    kinds = set()
    for i in range(128):
        rot = Rotation.random(random_state=rng).as_matrix()
        m = pose(rot[:, 0]*rng.uniform(0., 10.), rot)
        kinds.add(compare_pair(a, b, m))
        # A second query inside the padded neighborhood must still recompute SAT.
        m[0, 3] += .25
        compare_pair(a, b, m)
    assert kinds == {None, "contained", "surface"}


def test_motion_across_contact_and_cache_boundary():
    a = Obstacle(trimesh.creation.icosphere(subdivisions=3, radius=10.))
    b = Obstacle(trimesh.creation.icosphere(subdivisions=2, radius=3.))
    for x in (6.5, 7., 7.5, 8.49999, 8.50001, 11., 12.9, 13., 13.0001, 0.):
        compare_pair(a, b, pose((x, 0., 0.)))
    assert compare_pair(b, a, pose((9., 0., 0.))) == "surface"


def test_large_sparse_multi_body_hierarchy_and_last_leaf():
    rng = np.random.default_rng(14)
    groups = [trimesh.creation.icosphere(subdivisions=2).apply_translation([i*8., 0, 0])
              for i in range(15)]
    target = Obstacle(trimesh.util.concatenate(groups))
    for i in range(len(groups)):
        m = pose([8*i+.9, 0., 0.], Rotation.random(random_state=rng).as_matrix())
        assert compare_pair(target, Obstacle(trimesh.creation.box()), m) == "surface"


def test_second_submesh_hit_and_explicit_exemption():
    project = demo(68)
    model = project.robots[0]
    kin = load_robot(model, project.assets)
    point = (3000., 3000., 500.)
    placement = np.reshape(model.base_matrix, (4, 4)) @ pose(point)
    project.fixtures.append(Fixture("remote", (), dict(kind="box", size_mm=[2]*3),
                                    tuple(placement.ravel().tolist()), id="remote"))
    meshes = dict(kin.collision_meshes)
    meshes["base_link"] += (trimesh.creation.box([4]*3).apply_translation(point),)
    full = replace(kin, collision_meshes=meshes)
    pair = ("link:base_link", "fixture:remote")
    with reference_collision():
        expected = check_world(build_world(project, model, full, model.joint_zeros))
    world = build_world(project, model, full, model.joint_zeros)
    assert check_world(world) == expected
    assert pair in {h.pair for h in expected if h.kind == "contained"}
    assert pair not in {h.pair for h in check_world(world, world.allowed_pairs | {pair})}
    assert pair in {h.pair for h in check_world(world, allowed_pairs=set())}
    original = build_world(project, model, kin, model.joint_zeros)
    assert pair not in {h.pair for h in check_world(original)}


def dual_plan(project, **options):
    model = project.robots[0]

    def run():
        kin = load_robot(model, project.assets)
        return plan_program(project, model, kin, project.welds, **options)

    with reference_collision():
        before = run()
    after = run()
    assert compare_plans(before, after) == len(before.frames) > 0
    return after


@pytest.mark.parametrize("angle,options,status", [
    (45, {}, "COLLISION"),
    (68, {}, "CLEAR"),
    (45, {"joint_limits": {"J2": (-10., 10.)}}, "COLLISION"),
    (68, {"joint_limits": {"J2": (-10., 10.)}}, "WARNING"),
    (45, {"positioner_joints": {"A1": (15.,)}}, "COLLISION"),
    (68, {"positioner_joints": {"A1": (15.,)}}, "CLEAR"),
    (68, {"cancel_check": lambda: True}, "NOT_CHECKED"),
])
def test_complete_station_diagnostics(angle, options, status):
    solved = dual_plan(demo(angle), **options)
    assert solved.status == status
    if "joint_limits" in options:
        assert PE_JOINT_LIMIT in solved.report.code_counts
        if angle == 45:
            assert any({PE_JOINT_LIMIT, PE_COLLISION} <= set(x.codes) for x in solved.report.samples)
    if "positioner_joints" in options:
        assert solved.frames[-1].positioner_joints["A1"] == (15.,)
    if solved.cancelled:
        assert all(PE_NOT_CHECKED in x.codes for x in solved.report.samples)


@pytest.mark.parametrize("blocked", [True, False])
def test_optional_full_abb_arm(iaii_assets, blocked):
    project = tee(blocked)
    solved = dual_plan(project)
    assert solved.status == ("COLLISION" if blocked else "CLEAR")
    scene = StaticScene(project, solved.kin.model, solved.kin)
    assert sum(len(o.mesh.faces) for k, o in scene.indices.items() if k.startswith("link:")) == 52988
