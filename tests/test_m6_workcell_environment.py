"""Self-contained platform geometry, contact policy, planning and desktop checks."""
from copy import deepcopy
from io import BytesIO

import numpy as np
import pytest
import trimesh
from PySide6.QtCore import Qt

from weldstudio import EXAMPLES
from weldstudio.app.cell_builder import CellBuilderDialog
from weldstudio.app.library_dialog import LibraryDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.app.viewport import RED
from weldstudio.cad.importer import import_part, read_geometry
from weldstudio.collision.checker import check_project
from weldstudio.collision.scene import Station, _fixture_mesh, build_world, check_world, scan_stations
from weldstudio.core.models import PE_COLLISION, Fixture, Project, WeldError
from weldstudio.core.project_io import save_project, load_project, validate_project
from weldstudio.robot import load_robot
from weldstudio.robot.platforms import (
    ENV_TABLE, ENV_RISERS, ENV_PEDESTAL, PLATFORM_PRESETS, build_stable_workcell,
    mesh_for_preset, mount_platform_preset, render_preset_thumbnail,
)
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.program import cell_mounts
from weldstudio.welds.detector import detect_fillets

TEE = EXAMPLES/"t_joint_assembly.step"


def pose(xyz):
    matrix = np.eye(4)
    matrix[:3, 3] = xyz
    return tuple(matrix.ravel().tolist())


def cell():
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    p.fixtures.clear()
    p.positioners.clear()
    p.programs.clear()
    return p, {a.id: read_geometry(a) for a in p.parts}, load_robot(p.robots[0], p.assets)


def placed(project, key):
    fixture = next(f for f in project.fixtures if f.id == key)
    return _fixture_mesh(fixture, project.assets).apply_transform(np.reshape(fixture.placement, (4, 4)))


@pytest.mark.parametrize("preset,dims,feet", [
    ("table_compact", (900, 700, 750), 4),
    ("table_standard", (1500, 1200, 750), 4),
    ("table_heavy", (2400, 1600, 650), 6),
    ("table_adaptive", (1200, 800, 750), 4),
    ("riser_blocks", (500, 237, 60), 2),
    ("robot_pedestal", (390, 390, 500), 1),
])
def test_binary_stl_closed_dimensions_and_supports(preset, dims, feet):
    raw = mesh_for_preset(preset).export(file_type="stl")
    mesh = trimesh.load(BytesIO(raw), file_type="stl")
    assert len(raw) == 84+50*len(mesh.faces) and len(mesh.faces) < 400
    assert mesh.is_watertight and mesh.is_volume and mesh.volume > 0 and np.isfinite(mesh.vertices).all()
    np.testing.assert_allclose(mesh.extents, dims, rtol=0, atol=1e-6)
    np.testing.assert_allclose(mesh.bounds[:, 2], [-dims[2], 0], rtol=0, atol=1e-6)
    pieces = mesh.split(only_watertight=False)
    assert sum(m.bounds[0, 2] == -dims[2] for m in pieces) == feet
    if preset == "riser_blocks":
        a, b = sorted(pieces, key=lambda m: m.centroid[1])
        assert a.bounds[1, 1] < b.bounds[0, 1]
    if preset == "robot_pedestal":
        assert sum(len(m.faces) == 8 for m in pieces) == 4


@pytest.mark.parametrize("z", [0., -750., -910.123456789, 122.854221])
@pytest.mark.parametrize("pads", [False, True])
def test_support_interfaces_even_below_nominal_floor(z, pads):
    p, geo, k = cell()
    k.model.base_matrix = pose([0, -1000, z])
    # Exercise a non-zero base mesh datum, including sub-micron STL precision.
    for mesh in k.collision_meshes[k.links[0]]:
        mesh.apply_translation((0., 0., -3.124561))
    result = build_stable_workcell(p, geo, kin=k, add_risers=pads)
    table = placed(p, ENV_TABLE)
    pedestal = placed(p, ENV_PEDESTAL)
    base_min = min(b.mesh.bounds[0, 2] for b in build_world(p, k.model, k, k.model.joint_zeros).robot_links
                   if b.key == "link:"+k.links[0])
    bottom = geo[p.parts[0].id].world_mesh(p.parts[0]).bounds[0, 2]
    top = bottom-60 if pads else bottom
    floor = min(top-750, base_min-60)
    assert result["floor_z"] == pytest.approx(floor, abs=1e-6)
    np.testing.assert_allclose(table.bounds[:, 2], [floor, top], rtol=0, atol=1e-6)
    np.testing.assert_allclose(pedestal.bounds[:, 2], [floor, base_min], rtol=0, atol=1e-6)
    if pads:
        np.testing.assert_allclose(placed(p, ENV_RISERS).bounds[:, 2], [top, bottom], rtol=0, atol=1e-6)
    if base_min-floor <= 80:
        assert len(pedestal.faces) == 12


def test_idempotent_updates_preserve_user_fixtures_and_static_mounts():
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    before = deepcopy(p.fixtures)
    mounts = cell_mounts(p)
    geo = {a.id: read_geometry(a) for a in p.parts}
    k = load_robot(p.robots[0], p.assets)
    build_stable_workcell(p, geo, kin=k)
    expected = deepcopy(p)
    build_stable_workcell(p, geo, kin=k)
    assert p == expected and cell_mounts(p) == mounts
    mount_platform_preset(p, geo, "table_standard", kin=k)
    mount_platform_preset(p, geo, "riser_blocks", kin=k)
    np.testing.assert_allclose(placed(p, ENV_TABLE).extents, [1500, 1200, 750])
    assert p.fixtures[:len(before)] == before
    assert all("table_adaptive" not in key for key in p.assets)
    build_stable_workcell(p, geo, kin=k, add_pedestal=False)
    assert not any("robot_pedestal" in key or "riser_blocks" in key for key in p.assets)
    assert len(p.fixtures) == len(before)+1
    p.parts[0].visible = False
    snapshot = deepcopy(p)
    with pytest.raises(WeldError, match="ERR_REFERENCE"):
        build_stable_workcell(p, geo)
    assert p == snapshot


@pytest.mark.parametrize("pads", [False, True])
def test_clear_full_program_and_round_trip(tmp_path, pads):
    p, geo, k = cell()
    build_stable_workcell(p, geo, kin=k, add_risers=pads)
    world = build_world(p, k.model, k, k.model.joint_zeros)
    interfaces = [("link:base_link", "fixture:"+ENV_PEDESTAL),
                  ("part:"+p.parts[0].id, "fixture:"+(ENV_RISERS if pads else ENV_TABLE))]
    hits = {h.pair for h in check_world(world, allowed_pairs=())}
    assert set(interfaces) <= hits and not check_world(world)
    solved = plan_program(p, k.model, k, p.welds)
    assert solved.status == "CLEAR" and solved.frames and not solved.report.code_counts
    p.programs.append(solved.program)
    path = tmp_path/"workcell.weldproj"
    save_project(p, path)
    restored = load_project(path)
    validate_project(restored)
    assert restored == p
    arm = restored.robots[0]
    after = plan_program(restored, arm, load_robot(arm, restored.assets), restored.welds, program=restored.programs[0])
    assert after.status == "CLEAR"
    np.testing.assert_allclose([f.joints_deg for f in solved.frames], [f.joints_deg for f in after.frames],
                               rtol=0, atol=1e-9)


@pytest.mark.parametrize("fixture,local", [
    (ENV_TABLE, [0, 0, -25]), (ENV_TABLE, [376, 276, -300]),
    (ENV_PEDESTAL, [0, 0, -280]), (ENV_RISERS, [0, 53, -30]),
])
def test_all_moving_links_and_torch_elements_report_hits(fixture, local):
    p, geo, k = cell()
    build_stable_workcell(p, geo, kin=k, add_risers=True)
    q = k.model.joint_zeros
    world = build_world(p, k.model, k, q)
    target = next(f for f in p.fixtures if f.id == fixture)
    assert len(world.torch) == 3
    for body in (*world.robot_links[2:7], *world.torch):
        # Place a known interior point of the support at a real moving-body vertex.
        target.placement = pose(body.mesh.vertices[0]-local)
        scan = scan_stations(p, k.model, k, [Station(world.tcp, joints_deg=q)], geometry=geo)
        assert scan.status == "COLLISION"
        assert any(d.code == PE_COLLISION and d.detail["pair"] == (body.key, "fixture:"+fixture)
                   for d in scan.samples[0].diagnostics), body.key


def test_f7_free_torch_table_and_user_fixture_are_physical():
    part, geo = import_part(TEE)
    p = Project(parts=[part])
    p.welds = detect_fillets(geo, part, .5, cell=p.cell)[:1]
    geometries = {part.id: geo}
    base = check_project(p, geometries)
    result = build_stable_workcell(p, geometries)
    assert check_project(p, geometries) == base
    table = result["table"]
    table.placement = pose((0, 0, 60))
    p.fixtures.append(Fixture("验证挡块", (), {"kind": "box", "size_mm": [50]*3}, pose((0, -30, 30))))
    report, = check_project(p, geometries).values()
    assert report.status == "COLLISION" and report.code_counts[PE_COLLISION]
    names = {h.split(" / ")[0] for s in report.samples for h in s.hits}
    assert {table.name, "验证挡块"} <= names


@pytest.fixture
def win(qtbot):
    w = MainWindow()
    qtbot.addWidget(w, before_close_func=lambda window: window.modified(False))
    w.setAttribute(Qt.WA_DontShowOnScreen)
    w.show()
    return w


def test_cad_auto_ground_static_actors_and_library_install(win, qtbot, tmp_path):
    win.add_part(TEE)
    part, = win.project.parts
    part.matrix = pose((25600, -3300, 38900))
    win.actions_by_key["stable_workcell"].trigger()
    table = placed(win.project, ENV_TABLE)
    np.testing.assert_allclose(table.bounds, [[-450, -350, -750], [450, 350, 0]], atol=1e-6, rtol=0)
    v = win.viewport
    assert v.floor_z == -750 and not v.floor_actor.pickable and not v.grid_actor.pickable
    assert not v.fixture_actors[ENV_TABLE].pickable and "统一地面" in win.log_box.toPlainText()
    assert win.tree.findItems("工作环境与夹具", Qt.MatchContains)
    lib = LibraryDialog(win, model_lib_root=tmp_path, component_root=tmp_path, robot_lib_root=tmp_path)
    qtbot.addWidget(lib)
    lib.setAttribute(Qt.WA_DontShowOnScreen)
    lib.show()
    root = lib.asset_tree.topLevelItem(0)
    assert "标准焊接工作平台与支撑" in root.text(0) and root.childCount() == len(PLATFORM_PRESETS) == 7
    assert [p.id for p in PLATFORM_PRESETS] == [
        "table_compact", "table_standard", "table_heavy", "table_adaptive", "riser_blocks",
        "robot_pedestal", "gantry_frame"]
    for text, idx in (("工作台", 1), ("平台", 2), ("垫块", 4), ("底座", 5)):
        lib.asset_search.setText(text)
        assert not root.child(idx).isHidden()
    lib.asset_search.clear()
    lib.asset_tree.setCurrentItem(root.child(1))
    assert not lib.asset_preview.pixmap().isNull() and "1500" in lib.asset_info.toPlainText()
    assert render_preset_thumbnail("table_standard") is render_preset_thumbnail("table_standard")
    lib.btn_platform_mount.click()
    np.testing.assert_allclose(placed(win.project, ENV_TABLE).extents, [1500, 1200, 750])


def test_cell_builder_atomic_preview_and_validation(win, qtbot):
    win.add_part(TEE)
    original = deepcopy(win.project)
    dialog = CellBuilderDialog(win)
    qtbot.addWidget(dialog)
    dialog.setAttribute(Qt.WA_DontShowOnScreen)
    dialog.show()
    dialog.platform_combo.setCurrentIndex(dialog.platform_combo.findData("table_heavy"))
    assert not dialog.platform_preview.pixmap().isNull()
    dialog.platform_add.click()
    dialog.platform_add.click()
    assert win.project == original and len(dialog.draft.fixtures) == 1
    pos = dialog.add_positioner()
    axes = pos.axes
    pos.axes = []
    with pytest.raises(WeldError):
        dialog.apply()
    assert win.project == original
    pos.axes = axes
    dialog.apply_button.click()
    np.testing.assert_allclose(placed(win.project, ENV_TABLE).extents, [2400, 1600, 650])
    assert len(win.project.positioners) == 1


def test_robot_view_red_collision_and_clear_reset(win, qtbot):
    p, _, _ = cell()
    win.set_project(p)
    win.setup_stable_workcell()
    v = win.viewport
    assert v.robot_mode and set(v.fixture_actors) == {ENV_TABLE, ENV_PEDESTAL}
    assert v.floor_z == pytest.approx(-762) and not v.grid_actor.pickable
    win.station.start()
    qtbot.waitUntil(lambda: win.station.solved is not None, timeout=30000)
    assert win.station.solved.status == "CLEAR"
    win.setup_stable_workcell()
    assert win.station.solved is None
    win.station.timer.stop()
    table = next(f for f in p.fixtures if f.id == ENV_TABLE)
    k = win.station.kin
    q = k.model.joint_zeros
    world = build_world(p, k.model, k, q)
    table.placement = pose(world.torch[0].mesh.vertices[0]+[0., 0., 25.])
    win.station.rebuild()
    report = scan_stations(p, k.model, k, [Station(world.tcp, joints_deg=q)])
    view = win.station.view
    view.update({b.key[5:]: b.matrix for b in world.robot_links}, world.tcp, {}, report.samples[0].diagnostics, None)
    assert v.fixture_actors[ENV_TABLE].prop.color.hex_rgb == RED
    assert view.actors["torch:喷嘴"][0].prop.color.hex_rgb == RED


def test_oversized_visible_assembly_ignores_hidden_part_and_extends_in_y():
    first, geometry = import_part(TEE)
    second, _ = import_part(TEE)
    hidden, _ = import_part(TEE)
    first.matrix = pose((90., 150., 12.))
    second.matrix = pose((90., 2050., 12.))
    hidden.matrix = pose((99999., 0., -8000.))
    hidden.visible = False
    project = Project(parts=[first, second, hidden])
    result = build_stable_workcell(project, {first.id: geometry, second.id: geometry})
    assert result["table"].holds == (first.id, second.id)
    table = placed(project, ENV_TABLE)
    np.testing.assert_allclose(table.bounds, [[-360., -195., -650.], [540., 2395., 0.]], atol=1e-6, rtol=0)
    assert sum(piece.bounds[0, 2] == -650 for piece in table.split()) == 6


def test_reserved_id_does_not_silence_a_custom_obstacle_or_overwrite_it():
    p, geo, k = cell()
    block = Fixture("机器人落地底座", (), {"kind": "box", "size_mm": [50]*3},
                    pose((0, -520, 0)), id=ENV_PEDESTAL)
    p.fixtures.append(block)
    world = build_world(p, k.model, k, k.model.joint_zeros)
    assert ("link:base_link", "fixture:"+block.id) in {h.pair for h in check_world(world)}
    snapshot = deepcopy(p)
    with pytest.raises(WeldError, match="ERR_REFERENCE"):
        build_stable_workcell(p, geo, kin=k)
    assert p == snapshot


def test_cell_builder_realigns_low_base_and_handles_risers(win, qtbot):
    p, _, _ = cell()
    win.set_project(p)
    dialog = CellBuilderDialog(win)
    qtbot.addWidget(dialog)
    dialog.setAttribute(Qt.WA_DontShowOnScreen)
    for preset in ("table_standard", "riser_blocks", "robot_pedestal"):
        dialog.platform_combo.setCurrentIndex(dialog.platform_combo.findData(preset))
        dialog.platform_add.click()
        assert not dialog.error.text()
    dialog.set_base((100., -1250., -990., 0., 0., 0.))
    dialog.apply()
    assert len(win.project.fixtures) == 3
    np.testing.assert_allclose(placed(win.project, ENV_TABLE).bounds[:, 2], [-1050, -72], atol=1e-6, rtol=0)
    np.testing.assert_allclose(placed(win.project, ENV_PEDESTAL).bounds[:, 2], [-1050, -990], atol=1e-6, rtol=0)
    assert win.viewport.floor_z == pytest.approx(-1050)
