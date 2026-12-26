"""Tests for standard validation scenes (Zhongke v1 & Boom/Stick multi-rail cell)."""
import json
from time import perf_counter

import pytest
import trimesh
from PySide6.QtCore import Qt

from weldstudio import EXAMPLES
from weldstudio.app.library_dialog import LibraryDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.cad.importer import import_part
from weldstudio.collision.scene import StaticScene, build_world
from weldstudio.core.models import Project, WeldError
from weldstudio.core.project_io import load_project, save_project
from weldstudio.core.standard_scenes import (
    BOOM_RAIL_ID,
    build_boom_stick_workcell,
    build_standard_scene,
    build_zhongke_v1_large_workcell,
    build_zhongke_v1_workcell,
    list_standard_scenes,
    standard_scenes_root,
)
from weldstudio.robot.kinematics import fk, wrist_branch_candidates, wrist_flip_seed
from weldstudio.robot.layout import center_on_table
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.program import make_program
from weldstudio.welds.detector import detect_fillets


def _make_synthetic_scenes(tmp_path):
    """Self-contained synthetic standard scenes so tests run even without local offline assets."""
    zk = tmp_path / "zhongke_v1"
    zk.mkdir(parents=True)
    table = trimesh.creation.box((1500., 1500., 645.)).apply_translation((0., 0., -322.5))
    ped = trimesh.creation.box((1050., 1050., 700.)).apply_translation((0., 0., -350.0))
    (zk / "table_zhongke_1500.stl").write_bytes(table.export(file_type="stl"))
    (zk / "pedestal_zhongke_700.stl").write_bytes(ped.export(file_type="stl"))
    (zk / "manifest.json").write_text(json.dumps({
        "id": "zhongke_v1",
        "name": "中科 1.0 标准焊接工作站",
        "components": {
            "table": {"title": "中科工作台", "step": "工作台.stp", "stl": "table_zhongke_1500.stl", "extents_mm": [1500., 1500., 645.]},
            "pedestal": {"title": "中科底座", "step": "底座.step", "stl": "pedestal_zhongke_700.stl", "extents_mm": [1050., 1050., 700.]},
        },
    }), encoding="utf-8")

    bs = tmp_path / "boom_stick_cell"
    bs.mkdir(parents=True)
    subs = {}
    for key, center, size in [
        ("right_base_track", (-2300., 1300., 0.), (2000., 1000., 1000.)),
        ("left_base_track", (2300., 1300., 0.), (2000., 1000., 1000.)),
        ("main_rail_rm3", (0., -200., 1000.), (5000., 1200., 3000.)),
        ("fixture_left", (2000., 1300., -450.), (600., 900., 900.)),
        ("fixture_right", (-2000., 1300., -450.), (600., 900., 900.)),
    ]:
        mesh = trimesh.creation.box(size).apply_translation(center)
        (bs / f"{key}.stl").write_bytes(mesh.export(file_type="stl"))
        subs[key] = {
            "title": key,
            "stl": f"{key}.stl",
            "role": "fixture",
            "bounds_min": mesh.bounds[0].tolist(),
            "bounds_max": mesh.bounds[1].tolist(),
        }
    (bs / "manifest.json").write_text(json.dumps({
        "id": "boom_stick_cell",
        "name": "动臂斗杆多导轨焊接工作站总图",
        "step": "动臂斗杆总图.stp",
        "floor_z_mm": -1509.403,
        "cell_extents_mm": [7192., 4062., 6530.],
        "subassemblies": subs,
    }), encoding="utf-8")
    return tmp_path


def test_synthetic_standard_scenes_build_collision_and_roundtrip(tmp_path):
    root = _make_synthetic_scenes(tmp_path)
    specs = list_standard_scenes(root)
    assert [s.id for s in specs] == ["zhongke_v1", "zhongke_v1_large", "boom_stick_cell"]

    # 1. Zhongke v1 scene with T-joint workpiece -> F6 detect + save/load roundtrip
    part, geo = import_part(EXAMPLES / "t_joint_assembly.step")
    p = Project(parts=[part])
    gmap = {part.id: geo}
    center_on_table(p, gmap)
    res = build_zhongke_v1_workcell(p, gmap, root=root, robot_source="weld6_demo")
    p2, kin = res["project"], res["kin"]
    assert len(p2.fixtures) == 2 and len(p2.robots) == 1
    assert res["floor_z"] == pytest.approx(-645.0)
    scene = StaticScene(p2, kin.model, kin, geometry=gmap)
    world = build_world(p2, kin.model, kin, kin.model.joint_zeros, static_scene=scene)
    assert len(world.fixtures) == 2
    saved = tmp_path / "zk.weldproj"
    save_project(p2, saved)
    reloaded = load_project(saved)
    assert len(reloaded.fixtures) == 2 and len(reloaded.robots) == 1

    # 2. Zhongke v1 large floor-rail scene -> adaptive large table + upright robot
    res_lg = build_zhongke_v1_large_workcell(Project(), {}, root=root, robot_source="weld6_demo")
    plg, kin_lg = res_lg["project"], res_lg["kin"]
    assert res_lg["scene_id"] == "zhongke_v1_large" and res_lg["gantry"] is True
    assert res_lg["table_dims_mm"][0] >= 3000.0 and res_lg["gantry_stroke_mm"] >= 2400.0
    assert len(plg.robots) == 1 and len(plg.positioners) == 1
    assert plg.positioners[0].carries_robot == kin_lg.model.id
    scene_lg = StaticScene(plg, kin_lg.model, kin_lg, geometry={})
    world_lg = build_world(plg, kin_lg.model, kin_lg, kin_lg.model.joint_zeros, static_scene=scene_lg)
    assert len(world_lg.fixtures) >= 2
    saved_lg = tmp_path / "zk_large.weldproj"
    save_project(plg, saved_lg)
    assert len(load_project(saved_lg).positioners) == 1

    # 3. Boom/Stick multi-rail scene -> 5 fixtures + 4400mm X-axis carrier track
    res_b = build_boom_stick_workcell(Project(), {}, root=root, robot_source="weld6_demo")
    pb, kin_b = res_b["project"], res_b["kin"]
    assert len(pb.fixtures) == 5 and len(pb.positioners) == 1
    assert pb.positioners[0].id == BOOM_RAIL_ID
    assert pb.positioners[0].carries_robot == kin_b.model.id
    scene_b = StaticScene(pb, kin_b.model, kin_b, geometry={})
    world_b = build_world(pb, kin_b.model, kin_b, kin_b.model.joint_zeros, static_scene=scene_b)
    assert len(world_b.fixtures) == 5

    with pytest.raises(WeldError):
        build_standard_scene("unknown_scene", Project(), {}, root=root)


def test_real_standard_scenes_fast_load_and_ui_integration(qtbot, tmp_path, monkeypatch):
    # Run the same UI and planning assertions in a source-only checkout.
    if not (standard_scenes_root() / "zhongke_v1" / "manifest.json").is_file():
        monkeypatch.setenv("WELDSTUDIO_STANDARD_SCENES_DIR", str(_make_synthetic_scenes(tmp_path)))
    # Verify Zhongke v1 scene loads fast and runs F6 + F8 with a workpiece.
    t0 = perf_counter()
    part, geo = import_part(EXAMPLES / "t_joint_assembly.step")
    p = Project(parts=[part])
    gmap = {part.id: geo}
    center_on_table(p, gmap)
    res = build_zhongke_v1_workcell(p, gmap)
    dt_zk = perf_counter() - t0
    assert dt_zk < 5.0
    p_zk, kin_zk = res["project"], res["kin"]
    seams = detect_fillets(geo, part)
    assert len(seams) == 2
    p_zk.welds = seams
    scene = StaticScene(p_zk, kin_zk.model, kin_zk, geometry=gmap)
    prog = make_program(p_zk, kin_zk.model, [seams[0]])
    solved = plan_program(p_zk, kin_zk.model, kin_zk, [seams[0]], static_scene=scene, program=prog, use_rrt=False)
    assert solved is not None and len(solved.frames) > 0

    # Verify real Boom/Stick 5-subassembly cell loads fast and renders in MainWindow + LibraryDialog.
    win = MainWindow()
    qtbot.addWidget(win, before_close_func=lambda widget: widget.modified(False))
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    win.resize(1520, 960)
    win.show()
    qtbot.wait(100)

    t1 = perf_counter()
    out_b = win.load_standard_scene("boom_stick_cell")
    dt_bs = perf_counter() - t1
    assert dt_bs < 10.0
    assert out_b["fixture_count"] == 5
    assert win.station.kin is not None and len(win.project.fixtures) == 5

    dlg = LibraryDialog(win)
    qtbot.addWidget(dlg)
    top_texts = [dlg.asset_tree.topLevelItem(i).text(0) for i in range(dlg.asset_tree.topLevelItemCount())]
    assert any("标准验证场景" in t for t in top_texts)


def test_wrist_branch_candidates_provide_alternate_j4_branch():
    from weldstudio.robot.examples import demo_chain
    kin = demo_chain()
    q_near_cut = (10., -55., 85., 172., 48., 25.)
    flipped = wrist_flip_seed(kin, q_near_cut)
    assert flipped is not None
    assert abs(flipped[3]) < 20.0
    assert flipped[4] == pytest.approx(-48.0)
    target = fk(kin, q_near_cut)
    cands = wrist_branch_candidates(kin, target, prev_q=q_near_cut)
    assert len(cands) == 2
    assert all(c.converged for c in cands)
    assert abs(cands[1].q_deg[3]) < 25.0


def test_delete_cad_parts_and_workstation_objects(qtbot, tmp_path):
    root = _make_synthetic_scenes(tmp_path)
    win = MainWindow()
    qtbot.addWidget(win, before_close_func=lambda widget: widget.modified(False))
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    win.resize(1400, 900)
    win.show()
    qtbot.wait(60)

    # Load CAD part + detect welds + mount synthetic Zhongke v1 workcell
    win.add_part(str(EXAMPLES / "t_joint_assembly.step"))
    win.detect()
    assert len(win.project.parts) == 1 and len(win.project.welds) == 2

    res = build_zhongke_v1_workcell(win.project, win.geometry, root=root, robot_source="weld6_demo")
    win.set_project(res["project"], win.path, prepared_kin=res["kin"])
    assert len(win.project.robots) == 1 and len(win.project.fixtures) == 2

    # 1. Remove a single fixture
    f0 = win.project.fixtures[0]
    assert win.remove_fixture([f0]) == 1
    assert len(win.project.fixtures) == 1

    # 2. Remove the robot (workstation cleanly uninstalled, CAD part & welds preserved)
    assert win.remove_robot() == 1
    assert len(win.project.robots) == 0 and win.station.kin is None
    assert len(win.project.parts) == 1 and len(win.project.welds) == 2

    # 3. Reload large gantry workcell, then clear workstation keeping parts
    res2 = build_zhongke_v1_large_workcell(win.project, win.geometry, root=root, robot_source="weld6_demo")
    win.set_project(res2["project"], win.path, prepared_kin=res2["kin"])
    assert len(win.project.robots) == 1 and len(win.project.positioners) == 1
    assert win.clear_workstation(keep_parts=True) is True
    assert not win.project.robots and not win.project.fixtures and not win.project.positioners
    assert win.station.kin is None and len(win.project.parts) == 1

    # 4. Delete CAD part via context-sensitive delete_selected (cascades related welds)
    win.select("part", win.project.parts[0])
    assert win.delete_selected() == 1
    assert len(win.project.parts) == 0 and len(win.project.welds) == 0

    # 5. Project remains valid for save/load roundtrip after deletions
    out_proj = tmp_path / "after_delete.weldproj"
    save_project(win.project, out_proj)
    reloaded = load_project(out_proj)
    assert len(reloaded.parts) == 0 and len(reloaded.robots) == 0 and len(reloaded.fixtures) == 0
