"""MVP-2b acceptance. No GUI, no installation and no motion of physical devices."""
from io import BytesIO
import json
import subprocess
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from weldstudio.core.models import (
    IDENTITY, PE_CHAIN_UNSUPPORTED, PE_IK_NO_CONVERGE, PE_IK_UNREACHABLE, PE_JOINT_FLIP,
    PE_JOINT_LIMIT, PE_JOINT_WRAP, PE_SINGULARITY, PE_URDF_INVALID, Project, RobotModel, WeldError,
)
from weldstudio.core.project_io import load_project, save_project
from weldstudio.robot.examples import DEMO_DIR, demo_assets, demo_chain, proxy_chain
from weldstudio.robot.kinematics import (
    default_seeds, fk, ik_all, ik_best, link_transforms, residuals, solve_ik, world_tcp,
)
from weldstudio.robot.limits import (
    check_jump, check_limits, check_singularity, check_wrap, geometric_jacobian,
)
from weldstudio.robot.urdf_loader import load_urdf

Q = np.array([15., -55., 90., 20., -40., 15.])
MODEL = RobotModel("test", "assets/robots/test.urdf")
SMALL = b"""<robot name="slide">
  <link name="tool_flange"/>
  <link name="base_link"><collision><geometry><sphere radius=".02"/></geometry></collision></link>
  <link name="carriage">
    <collision><origin xyz=".01 .02 .03" rpy="0 0 1.5707963267948966"/>
      <geometry><box size=".02 .04 .06"/></geometry></collision>
    <collision><geometry><cylinder length=".05" radius=".01"/></geometry></collision>
  </link>
  <joint name="fixed" type="fixed"><parent link="carriage"/><child link="tool_flange"/>
    <origin xyz=".1 0 0"/></joint>
  <joint name="slide" type="prismatic"><parent link="base_link"/><child link="carriage"/>
    <origin xyz="0 .02 0" rpy="0 0 1.5707963267948966"/>
    <axis xyz="2 0 0"/><limit lower="-.05" upper=".2" velocity="1" effort="4"/></joint>
</robot>"""


@pytest.fixture(scope="module")
def arm():
    return demo_chain()


def test_demo_regeneration(tmp_path):
    script = DEMO_DIR.parents[2]/"scripts"/"build_robot_assets.py"
    subprocess.run([sys.executable, "-B", str(script), "--output-dir", str(tmp_path)], check=True)
    def contents(folder):
        # Git may check out URDF and JSON text with Windows line endings.
        return {p.relative_to(folder): p.read_bytes() if p.suffix == ".stl" else p.read_text(encoding="utf8")
                for p in folder.rglob("*") if p.is_file()}

    assert contents(DEMO_DIR) == contents(tmp_path)


def test_demo_memory_zip_and_project(tmp_path, arm):
    model, assets = demo_assets()
    path = tmp_path/"robot.weldproj"
    save_project(Project(robots=[model], assets=assets), path)
    with ZipFile(path) as archive:
        zipped = load_urdf(model, archive)
    loaded = load_project(path)
    restored = load_urdf(loaded.robots[0], loaded.assets)
    assert not (tmp_path/"assets").exists()
    meta = json.loads((DEMO_DIR/"robot.json").read_text())
    for kin in (arm, zipped, restored):
        assert kin.dof == 6 and len(kin.links) == 8
        assert [j.name for j in kin.active] == meta["joint_names"]
        assert kin.reach_mm == pytest.approx(meta["reach_from_shoulder_mm"])
        assert kin.reach_center_mm == pytest.approx([0, 0, meta["shoulder_height_mm"]])
        assert kin.active[0].kind == "continuous"
        assert kin.active[1].lower == pytest.approx(-150.)
        assert kin.active[2].origin[0, 3] == pytest.approx(360.)
        assert kin.joints[-1].rpy_deg == pytest.approx((0, 90, 0))
        assert set(kin.collision_meshes) == set(kin.links)
        assert all(len(m) == 1 and m[0].is_volume for m in kin.collision_meshes.values())
        assert kin.collision_meshes["base_link"][0].extents == pytest.approx([190, 190, 105], abs=1e-4)
        assert np.allclose(fk(kin, [0]*6)[:3, 3], [825, 0, 230])
        assert np.allclose(fk(kin, Q), fk(arm, Q))


def test_primitives_nonzero_origin_and_prismatic():
    kin = load_urdf(MODEL, {MODEL.urdf_file: SMALL})
    assert kin.links == ("base_link", "carriage", "tool_flange")
    assert kin.active[0].lower == -50 and kin.active[0].upper == 200
    assert kin.active[0].axis == pytest.approx([1, 0, 0])
    assert kin.collision_meshes["base_link"][0].extents == pytest.approx([40]*3)
    box, cylinder = kin.collision_meshes["carriage"]
    assert box.extents == pytest.approx([40, 20, 60])
    assert box.centroid == pytest.approx([10, 20, 30])
    assert cylinder.extents == pytest.approx([20, 20, 50])
    target = fk(kin, [40.])
    assert target[:3, 3] == pytest.approx([0, 160, 0])
    assert geometric_jacobian(kin, [40])[:, 0] == pytest.approx([0, 1, 0, 0, 0, 0])
    assert ik_best(kin, target, [[0]]).q_deg == pytest.approx([40], abs=.1)


def test_mesh_scale_is_local_and_applied_once():
    model, assets = demo_assets()
    root = ET.fromstring(assets[model.urdf_file])
    link = root.find("link")
    collision = link.find("collision")
    ET.SubElement(collision, "origin", xyz=".1 0 0")
    second = ET.fromstring(ET.tostring(collision))
    second.find("geometry/mesh").set("scale", "2 1 .5")
    link.append(second)
    assets[model.urdf_file] = ET.tostring(root)
    first, second = load_urdf(model, assets).collision_meshes["base_link"]
    assert first.centroid[0] == pytest.approx(100)
    assert second.extents == pytest.approx(first.extents*[2, 1, .5])
    assert first.extents[0] == pytest.approx(190)


@pytest.mark.parametrize("xml", [
    b'<!DOCTYPE robot [<!ENTITY x SYSTEM "file:///forbidden">]><robot name="a">&x;</robot>',
    '<!DOCTYPE robot><robot name="b"/>'.encode("utf-16"),
    b'<!ENTITY a "injected"><robot/>', b'<robot name="bad">', b'<robot name="none"/>',
    SMALL.replace(b'axis xyz="2 0 0"', b'axis xyz="0 0 0"'),
    SMALL.replace(b'lower="-.05"', b'lower="NaN"'),
    SMALL.replace(b'upper=".2"', b'upper="-.1"'),
    SMALL.replace(b'length=".05"', b'length="-5"'),
    SMALL.replace(b'<sphere radius=".02"/>', b'<other/>'),
    SMALL.replace(b'<child link="carriage"', b'<child link="unknown"'),
    SMALL.replace(b'name="slide" type=', b'name="fixed" type='),
    SMALL.replace(b'xyz=".1 0 0"', b'xyz=".1 0"'),
    SMALL.replace(b'xyz=".1 0 0"', b'xyz="inf 0 0"'),
])
def test_reject_invalid_urdf(xml):
    with pytest.raises(WeldError, match=PE_URDF_INVALID):
        load_urdf(MODEL, {MODEL.urdf_file: xml})


@pytest.mark.parametrize("filename", ["../bad.stl", "https://example.invalid/a.stl",
                                       "file:///bad.stl", "package://bad/arm.stl",
                                       "C:/bad.stl", "missing.stl"])
def test_no_external_resolution(filename):
    model, assets = demo_assets()
    assets[model.urdf_file] = assets[model.urdf_file].replace(b"meshes/base_link.stl", filename.encode())
    with pytest.raises(WeldError, match=PE_URDF_INVALID):
        load_urdf(model, assets)


def test_duplicate_zip_entry():
    with ZipFile(BytesIO(), "w") as archive:
        archive.writestr(MODEL.urdf_file, SMALL)
        with pytest.warns(UserWarning, match="Duplicate"):
            archive.writestr(MODEL.urdf_file, SMALL)
        with pytest.raises(WeldError, match=PE_URDF_INVALID):
            load_urdf(MODEL, archive)


@pytest.mark.parametrize("parent,child", [("base_link", "fork"), ("fork", "tool_flange"),
                                          ("tool_flange", "base_link"), ("fork", "fork")])
def test_reject_branch_parallel_and_loop(parent, child):
    root = ET.fromstring(SMALL)
    ET.SubElement(root, "link", name="fork")
    extra = ET.SubElement(root, "joint", type="fixed", name="extra")
    ET.SubElement(extra, "parent", link=parent)
    ET.SubElement(extra, "child", link=child)
    with pytest.raises(WeldError, match=PE_CHAIN_UNSUPPORTED):
        load_urdf(MODEL, {MODEL.urdf_file: ET.tostring(root)})


def test_frames_and_world_order(arm):
    frames = link_transforms(arm, Q)
    assert list(frames) == list(arm.links)
    assert np.array_equal(frames["base_link"], np.eye(4))
    assert np.array_equal(frames["tool_flange"], fk(arm, Q))
    independent = arm.chain.forward_kinematics(np.r_[np.deg2rad(Q), 0], full_kinematics=True)
    for name, m in zip(arm.links[1:], independent):
        m[:3, 3] *= 1000
        assert np.allclose(frames[name], m, atol=1e-9)
    base, tcp = np.eye(4), np.eye(4)
    base[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    base[:3, 3] = [10, -100, 4]
    tcp[:3, 3] = [7, 0, 123]
    assert np.allclose(world_tcp(arm, Q, tuple(base.flat), tcp), base @ fk(arm, Q) @ tcp)
    assert np.allclose(world_tcp(arm, Q, IDENTITY, IDENTITY), fk(arm, Q))
    with pytest.raises(WeldError, match="ERR_JOINT_VECTOR"):
        fk(arm, Q[:-1])


@pytest.mark.parametrize("perturb", [True, False], ids=["noise_0.08_rad", "zero_seed"])
def test_proxy_200_round_trips(perturb):
    kin = proxy_chain()
    rng = np.random.default_rng(20261223)
    source = rng.uniform(-2., 2., (200, 6))
    starts = source+rng.normal(0., .08, source.shape) if perturb else np.zeros_like(source)
    passed = 0
    for q, start in zip(np.rad2deg(source), np.rad2deg(starts)):
        target = fk(kin, q)
        answer, = ik_all(kin, target, [start], optimizer_budget=80)
        pos, ang = residuals(fk(kin, answer.q_deg), target)
        ok = pos <= .1 and ang <= .001
        assert answer.converged == ok
        if not ok:
            assert answer.code == PE_IK_NO_CONVERGE
            assert answer.detail["seed_count"] == 1
        passed += int(ok)
    print("perturb" if perturb else "zero", passed, "/200")
    if perturb:
        assert passed >= 198
    else:
        assert 180 <= passed < 200


def test_fallback_and_independent_orientation_check(arm, monkeypatch):
    target = fk(arm, Q)
    original = arm.chain.inverse_kinematics_frame
    calls = []

    def planted(matrix, **kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            # Rotate J6 around the same flange position. A position-only test would pass.
            return np.r_[np.deg2rad(Q+[0, 0, 0, 0, 0, 25]), 0]
        return original(matrix, **kwargs)

    monkeypatch.setattr(arm.chain, "inverse_kinematics_frame", planted)
    result = solve_ik(arm, target, prev_q=Q)
    assert result.attempts == 5 and result.solution.converged
    assert all(c["orientation_mode"] == "all" and c["optimizer_budget"] == 80 for c in calls)


def test_start_and_warm_jump(arm):
    target = fk(arm, Q)
    assert len(default_seeds(arm)) == 4
    assert solve_ik(arm, target).attempts == 4
    assert solve_ik(arm, target, prev_q=Q).attempts == 1
    result = solve_ik(arm, target, prev_q=Q+[70, 0, 0, 0, 0, 0])
    assert result.attempts == 5 and result.solution.converged
    assert PE_JOINT_FLIP in {d.code for d in result.diagnostics}


def test_expanded_budget_and_failure_classification(arm, monkeypatch):
    target = fk(arm, Q)
    budgets = []

    def stalled(matrix, **kwargs):
        budgets.append(kwargs["optimizer_budget"])
        return np.zeros(7)

    monkeypatch.setattr(arm.chain, "inverse_kinematics_frame", stalled)
    single = solve_ik(arm, target, [Q], retry=False)
    assert single.solution is None and single.diagnostics[0].code == PE_IK_NO_CONVERGE
    budgets.clear()
    result = solve_ik(arm, target)
    assert result.solution is None and result.attempts == 8
    assert budgets == [80]*4+[160]*4
    assert result.diagnostics[0].code == PE_IK_UNREACHABLE
    assert result.diagnostics[0].detail["reason"] == "search_exhausted"


def test_outside_envelope(arm):
    target = np.eye(4)
    target[:3, 3] = [900, 0, 230]
    result = solve_ik(arm, target)
    assert result.solution is None and result.attempts == 0
    diag, = result.diagnostics
    assert diag.code == PE_IK_UNREACHABLE and diag.detail["nearest_distance_mm"] == pytest.approx(75)
    assert diag.detail["distance_kind"] == "sphere_lower_bound"
    assert ik_best(arm, target) is None


def test_jacobian_finite_difference(arm):
    J = geometric_jacobian(arm, Q)
    eps = 1e-6
    for i, perturb in enumerate(np.eye(6)*np.rad2deg(eps)):
        plus, minus = fk(arm, Q+perturb), fk(arm, Q-perturb)
        numeric = (plus[:3, 3]-minus[:3, 3])/(2*eps)
        omega = Rotation.from_matrix(plus[:3, :3] @ minus[:3, :3].T).as_rotvec()/(2*eps)
        assert np.allclose(J[:, i], np.r_[numeric, omega], atol=1e-6)
    assert not check_singularity(arm, Q)


@pytest.mark.parametrize("index", range(20))
def test_known_singularities(arm, index):
    q = Q.copy()
    q[0] += 5*index
    q[3] -= 2*index
    q[4 if index < 10 else 2] = 0
    diagnostic, = check_singularity(arm, q)
    info = diagnostic.detail
    assert diagnostic.code == PE_SINGULARITY and info["ratio"] < 1e-3
    assert info["type"] == ("wrist" if index < 10 else "elbow")
    assert np.linalg.norm(info["direction"]) == pytest.approx(1.)


def test_joint_boundaries_and_unwrapped_trajectory(arm):
    q = np.zeros(6)
    assert not check_limits(arm, [500, 150, -160, 180, 135, 360])
    violation, = check_limits(arm, [0, 151, 0, 0, 0, 0])
    assert violation.code == PE_JOINT_LIMIT
    assert violation.detail == {"joint": "J2", "q": 151., "limit": [-150., 150.]}
    assert not check_jump(arm, q, [30, 0, 0, 0, 0, 0])
    assert check_jump(arm, q, [31, 0, 0, 0, 0, 0])[0].code == PE_JOINT_FLIP
    assert not check_wrap(arm, [[x, 0, 0, 0, 0, x] for x in (0, 90, 180, 360, 0)])
    wraps = check_wrap(arm, [[x, 0, 0, 0, 0, -x] for x in (0, 180, 360, 365)])
    assert [w.code for w in wraps] == [PE_JOINT_WRAP]*2
    assert [w.detail["wrap_total"] for w in wraps] == [365., -365.]
    assert check_wrap(arm, [[x, 0, 0, 0, 0, 0] for x in (0, 100, -160, -60, 40)],
                      wrapped=True)[0].detail["wrap_total"] == 400.


def test_singular_shoulder_and_regular_configuration(arm):
    # The wrist centre lies on J1 when the signed radial projections cancel.
    a = np.deg2rad(70.)
    shoulder = np.rad2deg(np.arctan2(360+350*np.cos(a), 350*np.sin(a)))
    singular, = check_singularity(arm, [25, shoulder, 70, 20, -40, 15])
    assert singular.detail["type"] == "shoulder"
    assert singular.detail["ratio"] < 1e-10


def test_wrap_continuity_across_signed_boundary(arm):
    prev = np.array([-179., -55., 90., 20., -40., 15.])
    target = fk(arm, [179., -55., 90., 20., -40., 15.])
    result = solve_ik(arm, target, prev_q=prev)
    assert result.attempts == 1 and result.solution.q_deg[0] == pytest.approx(-181)
    assert not result.diagnostics


def test_invalid_mesh_data_and_namespaced_branch():
    model, assets = demo_assets()
    assets["assets/robots/weld6_demo/meshes/waist.stl"] = b"invalid mesh"
    with pytest.raises(WeldError, match=PE_URDF_INVALID):
        load_urdf(model, assets)
    bad = SMALL.replace(b"</robot>", b'<x:joint xmlns:x="urn:extra"/></robot>')
    with pytest.raises(WeldError, match=PE_URDF_INVALID):
        load_urdf(MODEL, {MODEL.urdf_file: bad})


def test_single_attempt_outside_sphere(arm):
    target = np.eye(4)
    target[0, 3] = 10000.
    s, = ik_all(arm, target, [Q])
    assert not s.converged and s.code == PE_IK_UNREACHABLE
    assert s.detail["seed_count"] == 0 and s.detail["nearest_distance_mm"] > 0
