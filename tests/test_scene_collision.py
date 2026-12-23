"""MVP-2c whole-cell acceptance against the real T STEP and weld6_demo URDF."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import trimesh

from weldstudio import EXAMPLES
from weldstudio.collision import scene, torch
from weldstudio.collision.checker import Obstacle
from weldstudio.collision.scene import (
    Station, StaticScene, ScanTiming, build_world, check_world, scan_stations, scan_weld_cell,
)
from weldstudio.core.models import (
    IDENTITY, Fixture, PE_COLLISION, PE_IK_NO_CONVERGE, PE_IK_UNREACHABLE, PE_JOINT_FLIP,
    PE_JOINT_LIMIT, PE_JOINT_WRAP, PE_NOT_CHECKED, PE_SINGULARITY,
    Positioner, PositionerAxis, WeldError,
)
from weldstudio.core.project_io import load_project
from weldstudio.robot.examples import demo_assets
from weldstudio.robot.kinematics import fk, world_tcp
from weldstudio.robot.urdf_loader import load_urdf


def matrix(x=0., y=0., z=0., yaw=0.):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
    result[:3, 3] = [x, y, z]
    return tuple(result.ravel().tolist())


def cell(side):
    p = load_project(EXAMPLES/"demo_project.weldproj")
    model, assets = demo_assets()
    model.base_matrix = matrix(y=side*680, yaw=-side*90)
    p.robots.append(model)
    p.assets.update(assets)
    kin = load_urdf(model, assets)
    p.cell.tcp_matrix = (1., 0., 0., -13.32, 0., -1., 0., 0.,
                         0., 0., -1., 164., 0., 0., 0., 1.)
    p.fixtures.append(Fixture("support", (p.parts[0].id,), dict(kind="box", size_mm=[20, 48, 20]),
                              matrix(145, 0, -22), id="support"))
    return p, model, kin, p.welds[1 if side > 0 else 0]


@pytest.fixture
def blocked():
    return cell(-1)


def target(p, w, x):
    return torch.pose(replace(p.cell, tcp_matrix=IDENTITY), w,
                      (x, w.points[0].xyz[1], 0), [1, 0, 0])


def test_open_full_seam_clear():
    p, m, k, w = cell(1)
    timing = ScanTiming()
    report = scan_weld_cell(p, m, k, w, timing=timing)
    assert len(report.samples) == 31
    assert report.status == "CLEAR" and report.code_counts == {} and not report.conflicts
    assert timing.attempts == [4]+[1]*30
    assert all(s.joints is not None and not s.diagnostics for s in report.samples)
    assert report.samples[15].xyz == pytest.approx([0, 5, 0])
    for s in report.samples:
        assert np.allclose(np.reshape(s.matrix, (4, 4)), world_tcp(k, s.joints, m.base_matrix, p.cell.tcp_matrix))
        assert np.allclose(np.reshape(s.matrix, (4, 4))[:3, 3], s.xyz, atol=.1)


def test_torch_fixture_side_collision(blocked):
    p, m, k, w = blocked
    p.parts[0].visible = False
    report = scan_weld_cell(p, m, k, w)
    assert [s.index for s in report.conflicts] == list(range(7, 18))
    assert report.code_counts == {PE_COLLISION: 20}
    assert report.status == "COLLISION"
    s = report.samples[13]
    assert set(s.hits) == {"鹅颈 / t_joint_assembly.step", "枪体 / t_joint_assembly.step"}
    for d in s.diagnostics:
        assert d.code == PE_COLLISION and d.detail["station"] == 13
        assert d.detail["kind"] == "surface"
        assert d.detail["penetration_mm"] is None
        x, y, z = d.detail["point_mm"]
        assert -55 <= x <= 23 and -73.00001 <= y <= -65.99999 and 28 <= z <= 76


def test_joint_limit_and_multiple_hits_same_sample(blocked):
    p, m, k, w = blocked
    p.fixtures.append(Fixture("probe", (), dict(kind="box", size_mm=[12, 14, 16]),
                              matrix(-2, -563, 339), id="probe"))
    report = scan_weld_cell(p, m, k, w, joint_limits={"J2": (-32., 100.)})
    s = report.samples[13]
    assert s.codes.count(PE_COLLISION) == 3 and s.codes.count(PE_JOINT_LIMIT) == 1
    assert set(s.hits) == {"upper_arm / probe", "鹅颈 / t_joint_assembly.step", "枪体 / t_joint_assembly.step"}
    event = next(d for d in s.diagnostics if d.code == PE_JOINT_LIMIT)
    assert event.detail["joint"] == "J2" and event.detail["q"] < -32
    assert event.detail["limit"] == [-32., 100.]
    assert report.code_counts[PE_JOINT_LIMIT] == 31
    assert k.active[1].lower == -150  # no change to the mechanical model
    with pytest.raises(WeldError, match="ERR_JOINT_VECTOR"):
        scan_stations(p, m, k, [], joint_limits={"J2": (-160, 100)})


def test_self_collision_and_singularity_not_short_circuited(blocked):
    p, m, k, _ = blocked
    q = [0., 90., 0., 0., 0., 0.]
    request = world_tcp(k, q, m.base_matrix, p.cell.tcp_matrix)
    report = scan_stations(p, m, k, [request], seeds_deg=[q])
    assert report.status == "COLLISION"
    assert report.code_counts == {PE_COLLISION: 1, PE_SINGULARITY: 1}
    assert report.samples[0].hits == ("base_link / upper_arm",)
    world = build_world(p, m, k, q)
    pair = ("link:base_link", "link:upper_arm")
    exemptions = world.allowed_pairs | {pair}
    assert check_world(world, exemptions) == []
    assert [h.pair for h in check_world(world, exemptions-{pair})] == [pair]


def test_only_explicit_exemptions():
    p, m, k, w = cell(1)
    stat = StaticScene(p, m, k)
    sample = scan_stations(p, m, k, [target(p, w, 0)], static_scene=stat).samples[0]
    world = build_world(p, m, k, sample.joints, static_scene=stat)
    assert not check_world(world)
    all_hits = {hit.names for hit in check_world(world, allowed_pairs=set())}
    assert {("upper_arm", "forearm"), ("tool_flange", "枪体"),
            ("t_joint_assembly.step", "support")} <= all_hits
    pair = ("link:forearm", "link:upper_arm")
    assert [hit.names for hit in check_world(world, world.allowed_pairs-{pair})] == [("upper_arm", "forearm")]
    handle = next(b for b in world.torch if b.name == "枪体")
    assert np.allclose(handle.matrix, world.tcp)
    flange = np.reshape(m.base_matrix, (4, 4)) @ fk(k, sample.joints)
    assert np.allclose((world.tcp @ [13.32, 0, 164, 1])[:3], flange[:3, 3])


def test_unreachable_vs_numerical_failure(blocked):
    p, m, k, w = blocked
    goal = np.eye(4)
    goal[:3, 3] = [2000., 0., 0.]
    report = scan_stations(p, m, k, [goal, target(p, w, -50)], optimizer_budget=1, retry=False)
    assert report.status == "NOT_CHECKED"
    assert report.code_counts == {PE_IK_UNREACHABLE: 1, PE_IK_NO_CONVERGE: 1}
    assert report.samples[0].diagnostics[0].detail["reason"] == "outside_envelope"
    assert report.samples[0].diagnostics[0].detail["nearest_distance_mm"] > 0
    assert all(s.joints is None and not s.hits for s in report.samples)
    assert scan_stations(p, m, k, []).status == "NOT_CHECKED"


def test_turntable_reversible_fixed_world_target(blocked):
    p, m, k, w = blocked
    pos = Positioner("turntable", matrix(z=-40), axes=[PositionerAxis("revolute")], id="A")
    p.positioners.append(pos)
    static = StaticScene(p, m, k, mounts={"support": "A"})
    fixed = target(p, w, -50)
    statuses, worlds = [], []
    for angle in (0, 90, 0):
        axes = {"A": [angle]}
        report = scan_stations(p, m, k, [fixed], static_scene=static, positioner_joints=axes)
        statuses.append(report.status)
        worlds.append(build_world(p, m, k, report.samples[0].joints,
                                  static_scene=static, positioner_joints=axes))
    assert statuses == ["COLLISION", "CLEAR", "COLLISION"]
    R = np.reshape(matrix(yaw=90), (4, 4))
    for group in ("positioners", "parts", "fixtures"):
        before, rotated, after = (getattr(v, group)[0] for v in worlds)
        assert before.obstacle.tree is rotated.obstacle.tree is after.obstacle.tree
        assert np.allclose(rotated.matrix, R @ before.matrix)
        assert np.allclose(after.matrix, before.matrix)
    moving = Station(fixed, part_id=p.parts[0].id, positioner_joints={"A": [90]})
    follow = scan_stations(p, m, k, [moving], static_scene=static)
    assert np.allclose(follow.samples[0].xyz, (R @ fixed)[:3, 3])
    assert np.allclose(np.reshape(p.parts[0].matrix, (4, 4)), np.eye(4))


def test_axis_order_parent_home_and_limits(blocked):
    p, m, k, _ = blocked
    # Rotary Z followed by prismatic local Z tilted to X.
    tilt = np.eye(4)
    tilt[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    axes = [PositionerAxis("revolute"), PositionerAxis("prismatic", tuple(tilt.flat), (0., 50.), 10.)]
    p.positioners.append(Positioner("positioner_2axis", IDENTITY, m.id, axes, id="A"))
    static = StaticScene(p, m, k, mounts={"support": "A"})
    world = build_world(p, m, k, [0]*6, static_scene=static, positioner_joints={"A": [90, 70]})
    platform = world.positioners[0]
    # The base and platform each add +90° yaw. Local +X now points along world -X.
    assert platform.matrix[:3, 3] == pytest.approx([-70, -680, 0])
    assert world.diagnostics[0].code == PE_JOINT_LIMIT
    home = build_world(p, m, k, [0]*6, static_scene=static, positioner_joints={"A": [0, 10]})
    assert np.allclose(home.parts[0].matrix, np.eye(4))
    with pytest.raises(WeldError, match="ERR_JOINT_VECTOR"):
        build_world(p, m, k, [0]*6, static_scene=static, positioner_joints={"A": [0]})


@pytest.mark.parametrize("kind", ["mesh", "cylinder", "box"])
def test_link_contacts_distinct_fixture_shapes(kind):
    p, m, k, w = cell(1)
    env = {"kind": "cylinder", "radius_mm": 16, "height_mm": 20}
    if kind == "mesh":
        path = "assets/fixtures/test.stl"
        p.assets[path] = trimesh.creation.box([30, 30, 30]).export(file_type="stl")
        env = {"kind": "mesh", "path": path}
    elif kind == "box":
        env = {"kind": "box", "size_mm": [25, 25, 25]}
    p.fixtures.append(Fixture("stop", (), env, matrix(0, 680, 40)))
    report = scan_stations(p, m, k, [target(p, w, 0)])
    assert report.status == "COLLISION" and report.samples[0].hits == ("base_link / stop",)
    assert report.samples[0].diagnostics[0].detail["kind"] == "contained"


def test_static_indexes_once_and_cancel(monkeypatch):
    p, m, k, w = cell(1)
    p.positioners.append(Positioner("turntable", matrix(z=-50), axes=[PositionerAxis("revolute")]))
    original = Obstacle.__init__
    builds = []

    def count(self, mesh):
        original(self, mesh)
        builds.append(self.tree)

    monkeypatch.setattr(Obstacle, "__init__", count)
    static = StaticScene(p, m, k)
    assert len(builds) == len(static.indices) == 14
    trees = {key: value.tree for key, value in static.indices.items()}
    def unexpected_tree(*args, **kwargs):
        pytest.fail("R-tree construction during a scan")

    monkeypatch.setattr(trimesh.util, "bounds_tree", unexpected_tree)
    progress = []
    report = scan_weld_cell(p, m, k, w, static_scene=static,
                            progress_cb=lambda n, t: progress.append((n, t)),
                            cancel_check=lambda: len(progress) == 3)
    assert progress == [(1, 31), (2, 31), (3, 31)]
    assert report.status == "NOT_CHECKED"
    assert len(report.samples) == 31 and report.code_counts == {PE_NOT_CHECKED: 28}
    for s in report.samples[3:]:
        assert s.joints is None and s.codes == (PE_NOT_CHECKED,)
        assert s.diagnostics[0].detail["station"] == s.index
    assert scan_weld_cell(p, m, k, w, static_scene=static).status == "CLEAR"
    assert len(builds) == 14 and all(static.indices[key].tree is tree for key, tree in trees.items())


def test_wrap_and_flip_over_real_ik(blocked):
    p, m, k, _ = blocked
    joints = [[a, -55, 90, 20, -40, 15] for a in range(0, 376, 25)]
    goals = [world_tcp(k, q, m.base_matrix, p.cell.tcp_matrix) for q in joints]
    report = scan_stations(p, m, k, goals, seeds_deg=[joints[0]], jump_deg=20.)
    assert report.code_counts[PE_JOINT_WRAP] == 1
    assert report.code_counts[PE_JOINT_FLIP] >= 15
    assert report.status != "CLEAR"
    assert any(d.code == PE_JOINT_WRAP and d.detail["station"] == 15 for d in report.samples[15].diagnostics)


def test_surface_witness_and_coplanar_contact():
    obstacle = Obstacle(trimesh.creation.box([2, 2, 2]))
    tool = Obstacle(trimesh.creation.box([2, 2, 2]))
    for offset in (1.75, 2.):
        contact = obstacle.contact(tool, np.reshape(matrix(x=offset), (4, 4)))
        assert contact.kind == "surface" and contact.point is not None
        assert np.abs(contact.point).max() <= 1.000001
        assert np.abs(np.array(contact.point)-[offset, 0, 0]).max() <= 1.000001
    assert obstacle.contact(tool, np.reshape(matrix(x=2.01), (4, 4))) is None


def test_missing_link_cannot_report_clear():
    p, m, k, w = cell(1)
    k.collision_meshes["waist"] = ()
    report = scan_stations(p, m, k, [target(p, w, 0)])
    assert report.status == "NOT_CHECKED"
    assert report.code_counts == {PE_NOT_CHECKED: 1}


def test_scan_does_not_suppress_failed_fk_recheck(blocked, monkeypatch):
    p, m, k, w = blocked
    good = scene.solve_ik(k, fk(k, [0., 90., 0., 0., 0., 0.]), [[0., 90., 0., 0., 0., 0.]])
    monkeypatch.setattr(scene, "solve_ik", lambda *a, **kw: good)
    sample = scan_stations(p, m, k, [target(p, w, 0)]).samples[0]
    assert PE_IK_NO_CONVERGE in sample.codes and PE_COLLISION in sample.codes


def test_angle_only_reuses_scene_but_stale_geometry_is_rejected(blocked):
    p, m, k, w = blocked
    static = StaticScene(p, m, k)
    assert scan_weld_cell(p, m, k, w, static_scene=static).status == "COLLISION"
    p.parts[0].visible = False
    w.work_angle_deg = 68.
    report = scan_weld_cell(p, m, k, w, static_scene=static, step_mm=20.)
    assert report.status == "CLEAR" and len(report.samples) == 31
    p.fixtures[0].envelope["size_mm"][0] = 50
    with pytest.raises(WeldError, match="ERR_SCENE"):
        scan_weld_cell(p, m, k, w, static_scene=static)
    p.fixtures[0].envelope["size_mm"][0] = 20
    m.base_matrix = matrix(x=5)
    with pytest.raises(WeldError, match="ERR_SCENE"):
        build_world(p, m, k, [0]*6, static_scene=static)


def test_cancel_before_first_attempt(blocked):
    p, m, k, w = blocked
    timing = ScanTiming()
    report = scan_weld_cell(p, m, k, w, timing=timing, cancel_check=lambda: True)
    assert not timing.attempts and not timing.station_ms
    assert report.status == "NOT_CHECKED" and report.code_counts == {PE_NOT_CHECKED: 31}


def test_unreachable_preserves_external_axis_diagnostic(blocked):
    p, m, k, _ = blocked
    p.positioners.append(Positioner("linear_track", IDENTITY,
                                    axes=[PositionerAxis("prismatic", limit=(-50, 50))], id="slide"))
    goal = Station(matrix(x=2500), positioner_joints={"slide": [90.]})
    report = scan_stations(p, m, k, [goal])
    assert report.status == "NOT_CHECKED"
    assert report.code_counts == {PE_IK_UNREACHABLE: 1, PE_JOINT_LIMIT: 1}
    assert report.samples[0].diagnostics[-1].detail["joint"] == "slide/0"


def test_reject_inconsistent_mounts(blocked):
    p, m, k, _ = blocked
    for uid in ("A", "B"):
        p.positioners.append(Positioner("turntable", IDENTITY, axes=[PositionerAxis("revolute")], id=uid))
    with pytest.raises(WeldError, match="ERR_REFERENCE"):
        StaticScene(p, m, k, mounts={"support": "A", p.parts[0].id: "B"})


def test_nested_second_component_is_not_lost():
    outside = trimesh.creation.box([1, 1, 1]).apply_translation([10, 0, 0])
    inside = trimesh.creation.box([1, 1, 1])
    both = trimesh.util.concatenate([outside, inside])
    enclosing = Obstacle(trimesh.creation.box([4, 4, 4]))
    for other in (both, Obstacle(both)):
        hit = enclosing.contact(other)
        assert hit.kind == "contained" and abs(np.array(hit.point)).max() == .5
    assert Obstacle(both).contact(enclosing).kind == "contained"
