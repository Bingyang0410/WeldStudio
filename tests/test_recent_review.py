"""Regression checks for workstation edits, standard contacts and wrist retries."""
from dataclasses import replace
from io import BytesIO
import json
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt

from test_m10a_setups import panel
from test_standard_scenes import _make_synthetic_scenes
from weldstudio import EXAMPLES
from weldstudio.app.error_guide_dialog import ErrorGuideDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.cad.importer import import_part
from weldstudio.collision.scene import StaticScene, build_world, check_world
from weldstudio.core.models import (
    Diagnostic, PE_JOINT_FLIP, PE_JOINT_LIMIT, PE_NOT_CHECKED, Project, WeldError,
)
from weldstudio.core.project_io import load_project, save_project, validate_project
from weldstudio.core.standard_scenes import (
    build_zhongke_v1_large_workcell, build_zhongke_v1_workcell, list_standard_scenes,
    load_zhongke_urdf_assets,
)
from weldstudio.robot.kinematics import _wrap_in_limits
from weldstudio.robot.layout import center_on_table
from weldstudio.robot.urdf_loader import load_urdf
from weldstudio.trajectory.plan import _Planner, plan_program


def demo():
    return load_project(EXAMPLES / "demo_mvp2_cell.weldproj")


def roundtrip(p):
    validate_project(p)
    buf = BytesIO()
    save_project(p, buf)
    assert p == load_project(buf)


@pytest.fixture
def window(qtbot):
    win = MainWindow()
    qtbot.addWidget(win, before_close_func=lambda w: w.modified(False))
    win.setAttribute(Qt.WA_DontShowOnScreen)
    win.show()
    return win


def test_large_floor_rail_clearances_and_travel(tmp_path):
    root = _make_synthetic_scenes(tmp_path)
    opts = dict(root=root, robot_source="weld6_demo")
    for invalid in (0., float("nan"), -25.):
        with pytest.raises(WeldError):
            build_zhongke_v1_large_workcell(Project(), {}, gantry_stroke_mm=invalid, **opts)
    result = build_zhongke_v1_large_workcell(Project(), {}, **opts)
    p, kin = result["project"], result["kin"]
    pos, = p.positioners
    assert pos.axes[0].limit == (-1300., 1300.)
    scene = StaticScene(p, kin.model, kin, geometry={})
    for x in (-1300., 0., 1300.):
        world = build_world(p, kin.model, kin, kin.model.joint_zeros, static_scene=scene,
                            positioner_joints={pos.id: (x,)})
        bed = next(f.mesh.bounds for f in world.fixtures if f.key.endswith("zhongke_rail"))
        saddle = world.positioners[0].mesh.bounds
        assert saddle[:, 0].mean() == pytest.approx(x)
        assert bed[0, 0] <= saddle[0, 0] < saddle[1, 0] <= bed[1, 0]
        assert saddle[0, 2] - bed[1, 2] == pytest.approx(5.)
        assert world.robot_links[0].mesh.bounds[0, 2] - saddle[1, 2] == pytest.approx(8., abs=.1)
        assert not check_world(world)
    roundtrip(p)


@pytest.mark.parametrize("build", [build_zhongke_v1_workcell, build_zhongke_v1_large_workcell])
def test_stale_standard_support_does_not_hide_penetration(tmp_path, build):
    root = _make_synthetic_scenes(tmp_path)
    part, geo = import_part(EXAMPLES / "t_joint_assembly.step")
    project, geometry = Project(parts=[part]), {part.id: geo}
    center_on_table(project, geometry)
    result = build(project, geometry, root=root, robot_source="weld6_demo")
    p, kin = result["project"], result["kin"]
    table, part = p.fixtures[0], p.parts[0]
    assert table.holds == (part.id,)
    pair = ("fixture:"+table.id, "part:"+part.id)
    assert pair in StaticScene(p, kin.model, kin, geometry=geometry).allowed_pairs
    matrix = list(part.matrix)
    matrix[11] -= 3.
    part.matrix = tuple(matrix)
    scene = StaticScene(p, kin.model, kin, geometry=geometry)
    assert pair not in scene.allowed_pairs
    world = build_world(p, kin.model, kin, kin.model.joint_zeros, static_scene=scene)
    assert any(set(h.pair) == set(pair) for h in check_world(world))
    rebuilt = build(p, geometry, root=root, robot_source="weld6_demo")
    assert not rebuilt["project"].fixtures[0].holds


@pytest.mark.parametrize("field, value", [("stl", "../other.stl"), ("extents_mm", [1., 2.])])
def test_bad_standard_manifest_is_isolated(tmp_path, field, value):
    root = _make_synthetic_scenes(tmp_path)
    path = root / "zhongke_v1" / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf8"))
    manifest["components"]["table"][field] = value
    path.write_text(json.dumps(manifest), encoding="utf8")
    assert [s.id for s in list_standard_scenes(root)] == ["boom_stick_cell"]


def test_damaged_robot_metadata_is_a_controlled_error(tmp_path):
    folder = tmp_path / "zhongke_v1" / "urdf"
    (folder / "meshes").mkdir(parents=True)
    (folder / "zhongke_kr70_r2100.urdf").touch()
    (folder / "robot.json").write_text("{}", encoding="utf8")
    with pytest.raises(WeldError, match="robot.json"):
        load_zhongke_urdf_assets(tmp_path)


def test_remove_fixture_preserves_shared_mesh_and_drops_rotary_program(window):
    p = demo()
    urdf = p.robots[0].urdf_file
    old = "assets/robots/weld6_demo/meshes/base_link.stl"
    shared = "assets/shared/base.stl"
    p.assets[shared] = p.assets[old]
    p.assets[urdf] = p.assets[urdf].replace(b"meshes/base_link.stl", shared.encode())
    p.fixtures[1].envelope = {"kind": "mesh", "path": shared}
    weld = next(s for s in p.programs[0].segments if s.phase == "weld")
    weld.positioner_targets["A1"] = (15.,)
    window.set_project(p)
    assert window.remove_fixture([p.fixtures[1]]) == 1
    assert shared in p.assets and old not in p.assets and p.programs
    roundtrip(p)
    assert window.clear_fixtures() == 1
    assert not p.programs
    roundtrip(p)
    assert window.remove_robot([]) == 0
    assert window.remove_robot() == 1
    assert not p.assets
    roundtrip(p)


def test_delete_does_not_reuse_a_stale_tree_selection(window):
    p = demo()
    window.set_project(p)
    window.select("part", p.parts[0])
    assert window.actions_by_key["delete_part"].isEnabled()
    window.tree.clearSelection()
    assert not window.actions_by_key["delete"].isEnabled()
    assert not window.actions_by_key["delete_part"].isEnabled()
    assert not window.delete_selected() and p.parts
    window.tree.setCurrentItem(window.program_root.child(0))
    assert not window.actions_by_key["delete"].isEnabled()
    assert not window.delete_selected() and p.parts


def test_remove_parent_and_clear_last_part(window):
    p = demo()
    p.positioners[0].parent = p.robots[0].id
    window.set_project(p)
    window.auto_split_double_sided_setups()
    assert p.setups
    assert window.remove_robot() == 1
    assert not p.positioners and not p.programs
    assert window.station.kin is None and not window.actions_by_key["scan"].isEnabled()
    roundtrip(p)
    assert window.clear_parts() == 1
    assert not p.welds and not p.setups and p.active_setup_id is None
    assert not window.geometry and not window.correction and not window.hecz_preview.part
    assert all(not f.holds for f in p.fixtures)
    roundtrip(p)


@pytest.mark.parametrize("drop_track", [True, False])
def test_remove_one_dual_carrier_or_arm(window, drop_track):
    p, geos, kins = panel("dual_gantry_inverted")
    window.set_project(p, prepared_geometry=geos, prepared_kin=kins)
    assert window.station.is_dual
    if drop_track:
        track = p.positioners[0]
        assert window.remove_positioner([track]) == 1
        assert track.id not in window.station.axes and window.station.is_dual
    else:
        arm = p.robots[0]
        p.welds[0].robot_id = arm.id
        assert window.remove_robot([arm]) == 1
        assert not window.station.is_dual and window.station.kin.model.id == p.robots[0].id
        assert not window.dual_menu.menuAction().isVisible()
        assert all(w.robot_id != arm.id for w in p.welds)
        assert all(t.carries_robot != arm.id for t in p.positioners)
    assert window.station.dual_solved is None and window.actions_by_key["scan"].isEnabled()
    roundtrip(p)
    assert window.clear_workstation()
    assert not p.assets and not p.positioners and not p.robots and p.parts and p.welds
    assert not window.actions_by_key["scan"].isEnabled()
    roundtrip(p)


def test_unassigned_dual_guide_never_claims_clear(window, qtbot):
    station = window.station
    station.dual_solved = SimpleNamespace(status="NOT_CHECKED")
    station.rows = [(0., None, "未分配", None, "焊缝未指定机器人")]
    try:
        guide = ErrorGuideDialog(window)
        qtbot.addWidget(guide)
        assert guide.groups[0][0] == PE_NOT_CHECKED
        assert "CLEAR" not in guide.header.text()
        station.rows.clear()
        guide.refresh()
        assert "NOT_CHECKED" in guide.header.text() and not guide.btn_locate.isEnabled()
    finally:
        station.dual_solved = None


def test_multiturn_wrap_respects_all_limits():
    assert _wrap_in_limits(2165., -90., 90.) == 5.
    assert _wrap_in_limits(-2165., 0., 90.) is None
    assert _wrap_in_limits(0., -np.inf, np.inf, prefer=1439.) == 1440.


@pytest.mark.parametrize("cancel", [True, False])
def test_wrist_retry_progress_cancellation_and_limits(monkeypatch, cancel):
    p = demo()
    robot = p.robots[0]
    kin = load_urdf(robot, p.assets)
    progress, runs = [], []
    transition = _Planner.transition
    append = _Planner.append

    def starts(planner, tcp, poses, axes):
        # Exercise rollback independently of which IK minimum wins on this platform.
        return [planner.solve(tcp, axes).solution] * 2

    def begin(planner, *args, **kwargs):
        runs.append(len(progress))
        return transition(planner, *args, **kwargs)

    def inject(planner, index, *args, **kwargs):
        append(planner, index, *args, **kwargs)
        if index == 3 and len(runs) == 1:
            s = planner.samples[-1]
            flip = Diagnostic(PE_JOINT_FLIP, {"joint": kin.active[3].name})
            planner.samples[-1] = replace(s, diagnostics=s.diagnostics+(flip,))

    monkeypatch.setattr(_Planner, "_wrist_candidates", starts)
    monkeypatch.setattr(_Planner, "transition", begin)
    monkeypatch.setattr(_Planner, "append", inject)
    solved = plan_program(p, robot, kin, p.welds, cancel_check=lambda: cancel and len(runs) == 2,
                          progress_cb=lambda n, total: progress.append((n, total)),
                          joint_limits={kin.active[0].name: (-.01, .01)})
    assert runs[:2] == [1, 4]
    assert progress == [(n, 5) for n in range(1, 5 if cancel else 6)]
    assert solved.cancelled == cancel and solved.status != "CLEAR"
    assert PE_JOINT_FLIP not in solved.report.code_counts
    if cancel:
        assert solved.status == "NOT_CHECKED" and PE_JOINT_LIMIT not in solved.report.code_counts
        assert all(PE_NOT_CHECKED in s.codes for s in solved.report.samples[1:])
    else:
        assert PE_JOINT_LIMIT in solved.report.code_counts
        assert len(runs) == 2 and PE_NOT_CHECKED not in solved.report.code_counts
