"""The five old interferences must be resolved by installation, including after reload."""
from io import BytesIO
from itertools import combinations

import numpy as np
import pytest
import trimesh

from test_standard_scenes import _make_synthetic_scenes
from weldstudio.cad.importer import read_geometry
from weldstudio.collision.checker import reference_collision
from weldstudio.collision.scene import StaticScene, build_world, check_world
from weldstudio.core.models import Project, Workpiece
from weldstudio.core.project_io import save_project, load_project
from weldstudio.core.standard_scenes import BOOM_RAIL_ID, build_boom_stick_workcell, standard_scenes_root
from weldstudio.robot import load_robot
from weldstudio.robot.limits import check_limits, check_singularity
from weldstudio.robot.mount import torch_mount


def _verify(p, kin, geometry):
    q = kin.model.joint_zeros
    assert not check_limits(kin, q) and not check_singularity(kin, q)
    s = StaticScene(p, kin.model, kin, geometry=geometry)
    allowed = {tuple(sorted(("link:"+j.parent, "link:"+j.child))) for j in kin.joints}
    allowed.add(("link:"+kin.flange_mount_link, "torch:枪体"))
    allowed.update(tuple(sorted(("torch:"+a, "torch:"+b))) for a, b in combinations(("喷嘴", "鹅颈", "枪体"), 2))
    allowed.add(("link:"+kin.links[0], "positioner:"+BOOM_RAIL_ID))
    for f in p.fixtures:
        for pid in f.holds:
            assert f.id.endswith(("fixture_left", "fixture_right"))
            allowed.add(("fixture:"+f.id, "part:"+pid))
    assert s.allowed_pairs == allowed
    track, = p.positioners
    assert track.axes[0].operating_limit == (-2200., 2200.)
    for x in (-2200., -1800., -900., 0., 900., 1800., 2200.):
        world = build_world(p, kin.model, kin, q, static_scene=s, positioner_joints={track.id: (x,)})
        assert not world.diagnostics
        saddle = world.positioners[0].mesh.bounds
        assert np.ptp(saddle[:, 2]) == pytest.approx(140.)
        assert saddle[:, 0].mean() == pytest.approx(x)
        assert world.robot_links[0].mesh.bounds[0, 2] == pytest.approx(saddle[1, 2], abs=1e-6)
        fast = check_world(world)
        with reference_collision():
            assert check_world(world) == fast == []


def _roundtrip(result):
    p = result["project"]
    geometry = {part.id: read_geometry(part) for part in p.parts}
    _verify(p, result["kin"], geometry)
    stream = BytesIO()
    save_project(p, stream)
    restored = load_project(stream)
    assert restored == p
    _verify(restored, load_robot(restored.robots[0], restored.assets), geometry)


def test_boom_synthetic_rail_without_robot_cache(tmp_path, monkeypatch):
    root = _make_synthetic_scenes(tmp_path)
    monkeypatch.setattr("weldstudio.core.standard_scenes.iaii_cas_root", lambda: tmp_path / "empty")
    result = build_boom_stick_workcell(Project(), {}, root=root)
    assert result["kin"].model.name == "weld6_demo"
    assert result["project"].cell.tcp_matrix == torch_mount(result["project"].cell)
    _roundtrip(result)


@pytest.mark.parametrize("robot", ["weld6_demo", "KR120_R2500_pro.hecz"])
def test_boom_cached_cell_with_crossmember(iaii_assets, robot):
    if not (standard_scenes_root() / "boom_stick_cell" / "manifest.json").is_file():
        pytest.skip("本机未准备动臂斗杆总装缓存")
    src = robot if robot == "weld6_demo" else iaii_assets / "components" / "Robot" / "KUKA" / robot
    mesh = trimesh.creation.box((4740., 160., 90.)).apply_translation([0., 1381., 45.])
    part = Workpiece("合成横梁", "stl", mesh.export(file_type="stl"))
    g = {part.id: read_geometry(part)}
    result = build_boom_stick_workcell(Project(parts=[part]), g, robot_source=src)
    p, kin = result["project"], result["kin"]
    assert sum(part.id in f.holds for f in p.fixtures) == 2
    assert result["fixture_offsets_mm"]["fixture_left"][0] == pytest.approx(-4.25)
    assert result["fixture_offsets_mm"]["fixture_right"][0] == pytest.approx(4.25)
    _roundtrip(result)
    if robot != "weld6_demo":
        # Negative control. Reintroducing the old calibration and clamp poses
        # must still expose all five contacts with the same collision policy.
        assert kin.model.name == "KR 120 R2500 pro"
        assert p.cell.tcp_matrix[11] == -278.
        p.cell.tcp_matrix = torch_mount(p.cell)
        for fixture in p.fixtures:
            if fixture.holds:
                fixture.placement = tuple(np.eye(4).flat)
        scene = StaticScene(p, kin.model, kin, geometry=g)
        world = build_world(p, kin.model, kin, (0., -90., 90., 0., 35., -80.), static_scene=scene)
        pairs = {hit.pair for hit in check_world(world)}
        assert {("link:link_4", "torch:鹅颈"), ("link:link_5", "torch:鹅颈"),
                ("link:link_5", "torch:枪体")} <= pairs
        assert sum(a.startswith("fixture:") and b.startswith("fixture:") for a, b in pairs) == 2
