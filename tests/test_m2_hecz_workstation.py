"""Offline component robots must pass the same planning and export gates as URDF."""
from dataclasses import replace
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
from PySide6.QtCore import Qt
import pytest

from weldstudio import EXAMPLES
from weldstudio.app.library_dialog import LibraryDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.app.viewport import RED
from weldstudio.cad.hecz import read_kinematics
from weldstudio.cad.importer import import_part
from weldstudio.collision.scene import StaticScene, build_world, check_world
from weldstudio.core.models import Fixture, PE_COLLISION, PE_NOT_CHECKED, Project, RobotModel, WeldError
from weldstudio.core.project_io import load_project, save_project
from weldstudio.correction import manual_correction
from weldstudio.export import export_program
from weldstudio.export.report import export_report
from weldstudio.robot import load_robot
from weldstudio.robot.hecz_kin import build_robot_kin
from weldstudio.robot.kinematics import fk
from weldstudio.robot.mount import component_station
from weldstudio.robot.robot_lib import iaii_cas_root
from weldstudio.robot.urdf_loader import load_urdf
from weldstudio.trajectory.optimize import optimize_torch_angles
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.program import make_program
from weldstudio.welds.detector import detect_fillets

ROOT = iaii_cas_root()/"components"
ABB = ROOT/"Robot/ABB/IRB2600-20_1.65.hecz"
FANUC = ROOT/"Robot/Fanuc/ARCMate120iD_M-20iD12L.hemz"
FLIP = ROOT/"Machine/FlipTable.hecz"
BAD = ROOT/"Robot/KUKA/KR120_R3500_press.hecz"
JOINT = EXAMPLES/"t_joint_assembly.step"


def _cell(path):
    part, geo = import_part(JOINT)
    project = Project(parts=[part])
    project.welds = detect_fillets(geo, part, .5, cell=project.cell)[:1]
    return component_station(project, path, path.read_bytes())


def _pose(x, y, z):
    matrix = np.eye(4)
    matrix[:3, 3] = (x, y, z)
    return tuple(matrix.ravel().tolist())


def _block(size, xyz):
    return Fixture("挡块", (), dict(kind="box", size_mm=[size]*3), _pose(*xyz), id="block")


def test_original_urdf_and_package_local_dispatch():
    project = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    model = project.robots[0]
    before = load_urdf(model, project.assets)
    after = load_robot(model, project.assets)
    assert after.model is model and after.links == before.links
    np.testing.assert_array_equal(fk(before, model.joint_zeros), fk(after, model.joint_zeros))
    for path, error in (("assets/robots/a.step", "ERR_ASSET_PATH"),
                        ("../outside.hecz", "ERR_ASSET_PATH"),
                        ("assets/robots/missing.hemz", "ERR_MISSING_ASSET")):
        with pytest.raises(WeldError, match=error):
            load_robot(replace(model, urdf_file=path), {})


@pytest.mark.parametrize("path,code", [(BAD, "ERR_PACKAGE"), (FLIP, "PE_CHAIN_UNSUPPORTED")])
def test_invalid_station_arm_rejected_before_replacement_and_on_reopen(iaii_assets, path, code, tmp_path):
    project, kin = _cell(ABB)
    package = tmp_path/"cell.weldproj"
    save_project(project, package)
    before = package.read_bytes()
    name = kin.model.urdf_file
    data = path.read_bytes()
    with pytest.raises(WeldError, match=code):
        component_station(project, path, data)
    project.assets[name] = data
    with pytest.raises(WeldError, match=code):
        load_robot(kin.model, project.assets)
    with pytest.raises(WeldError, match=code):
        save_project(project, package)
    assert package.read_bytes() == before

    # The outer checksum is deliberately correct. The inner component must still be checked.
    with ZipFile(package) as z:
        files = {key: z.read(key) for key in z.namelist()}
    doc = json.loads(files["robot.json"])
    assert doc["robot-schema"] == "weldstudio/robot/1"
    doc["assets"][0].update(size=len(data), sha256=sha256(data).hexdigest())
    files["robot.json"] = json.dumps(doc).encode()
    files[name] = data
    with ZipFile(package, "w") as z:
        for key, content in files.items():
            z.writestr(key, content)
    with pytest.raises(WeldError, match=code):
        load_project(package)


def test_flange_excludes_component_preview_tool_and_preserves_calibration(iaii_assets):
    info = read_kinematics(ABB)
    preview_tool = np.reshape(_pose(27, 12, 90), (4, 4))
    model = RobotModel("Cell A", "assets/robots/cell/robot.HECZ", _pose(10, 30, 200),
                       (5, 10, 20, 0, -12, 15), id="arm_A")
    project = Project(robots=[model], assets={model.urdf_file: ABB.read_bytes()})
    project.cell.tcp_matrix = _pose(-23, 4, 135)
    kin = load_robot(model, project.assets)
    assert kin.model is model
    modified = build_robot_kin(replace(info, tool_frame=preview_tool), model=model)
    assert modified.warnings == kin.warnings == info.warnings
    flange = fk(kin, model.joint_zeros)
    np.testing.assert_allclose(fk(modified, model.joint_zeros), flange)
    world = build_world(project, model, modified, model.joint_zeros)
    expected = np.reshape(model.base_matrix, (4, 4)) @ flange @ np.reshape(project.cell.tcp_matrix, (4, 4))
    np.testing.assert_allclose(world.tcp, expected)
    assert not np.allclose(world.tcp, expected @ preview_tool)
    for body in world.torch:
        np.testing.assert_allclose(body.matrix, expected)


@pytest.mark.parametrize("path", [ABB, FANUC], ids=["abb_hecz", "fanuc_hemz"])
def test_component_plan_optimization_cancellation_export_and_round_trip(iaii_assets, path, tmp_path):
    project, kin = _cell(path)
    model, = project.robots
    weld, = project.welds
    assert kin.model is model and model.urdf_file.endswith(path.suffix)
    assert model.urdf_file.startswith("assets/robots/") and project.assets[model.urdf_file] == path.read_bytes()
    assert len(model.joint_zeros) == kin.dof == 6
    scene = StaticScene(project, model, kin)
    assert not scene.missing_links
    assert all(tuple(sorted(("link:"+j.parent, "link:"+j.child))) in scene.allowed_pairs for j in kin.joints)
    assert ("link:link_6", "torch:枪体") in scene.allowed_pairs
    assert ("link:link_5", "torch:枪体") not in scene.allowed_pairs
    cancelled = plan_program(project, model, kin, [weld], static_scene=scene, cancel_check=lambda: True)
    assert cancelled.cancelled and all(PE_NOT_CHECKED in s.codes for s in cancelled.report.samples)
    conflict = plan_program(project, model, kin, [weld], static_scene=scene)
    assert conflict.status == "COLLISION" and conflict.report.code_counts[PE_COLLISION] > 0
    for rejected in (conflict, cancelled):
        with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
            export_program("fanuc_ls", project, rejected)
    best = optimize_torch_angles(project, model, kin, weld, static_scene=scene,
                                 work_angle_range=(45., 68.), travel_angle_range=(0., 0.), max_evaluations=5)
    assert best.feasible and best.work_angle_deg > 45 and weld.work_angle_deg == 45.
    weld.work_angle_deg, weld.travel_angle_deg = best.work_angle_deg, best.travel_angle_deg
    program = make_program(project, model, [weld])
    project.programs.append(program)
    clear = plan_program(project, model, kin, [weld], program=program, static_scene=scene)
    assert len(program.segments) == 5 and len(clear.frames) >= 40 and clear.status == "CLEAR"
    assert all(f.joints_deg and not f.diagnostics for f in clear.frames)
    assert b"/PROG" in export_program("fanuc_ls", project, clear).content
    for fmt in ("md", "csv", "json"):
        assert export_report(project, clear, fmt=fmt).content
    dest = tmp_path/"portable.weldproj"
    save_project(project, dest)
    reopened = load_project(dest)
    assert reopened.robots == [model] and reopened.programs == [program]
    assert reopened.assets == project.assets and reopened.cell == project.cell
    arm = reopened.robots[0]
    restored = load_robot(arm, reopened.assets)
    again = plan_program(reopened, arm, restored, reopened.welds, program=reopened.programs[0])
    assert again.status == "CLEAR"
    np.testing.assert_allclose([f.joints_deg for f in again.frames], [f.joints_deg for f in clear.frames],
                               rtol=0, atol=1e-7)


def test_nonadjacent_contacts_and_second_link_mesh_are_not_exempt(iaii_assets):
    project, kin = _cell(ABB)
    model = kin.model
    project.fixtures.append(_block(45, (96, -200, 152)))
    scene = StaticScene(project, model, kin)
    assert sum(len(ob.mesh.faces) for key, ob in scene.indices.items() if key.startswith("link:")) == 52988
    assert not check_world(build_world(project, model, kin, (0,)*6, static_scene=scene))
    folded = build_world(project, model, kin, (0, 135, 65, 0, 0, 0), static_scene=scene)
    contacts = {hit.pair for hit in check_world(folded)}
    assert {("link:base_link", "link:link_4"), ("link:base_link", "torch:枪体")} <= contacts
    solved = plan_program(project, model, kin, project.welds, static_scene=scene)
    frame = solved.frames[21]
    pairs = {d.detail["pair"] for d in frame.diagnostics if d.code == PE_COLLISION}
    hit = ("link:link_4", "fixture:block")
    assert hit in pairs and len(pairs) >= 4
    groups = kin.collision_meshes["link_4"]
    assert len(groups) > 1
    first_only = replace(kin, collision_meshes={**kin.collision_meshes, "link_4": groups[:1]})
    reduced = build_world(project, model, first_only, frame.joints_deg)
    assert {h.pair for h in check_world(reduced)} == pairs-{hit}
    missing = replace(kin, collision_meshes={**kin.collision_meshes, "link_4": ()})
    assert StaticScene(project, model, missing).missing_links == ["link_4"]


def test_abb_rrt_rechecks_actual_nozzle_obstacle(iaii_assets):
    project, kin = _cell(ABB)
    project.welds[0].work_angle_deg = 68.
    project.fixtures.append(_block(14, (-150, -25, 180)))
    scene = StaticScene(project, kin.model, kin)
    blocked = plan_program(project, kin.model, kin, project.welds, static_scene=scene, use_rrt=False)
    assert blocked.status == "COLLISION" and "喷嘴 / 挡块" in blocked.report.conflicts[0].hits
    routed = plan_program(project, kin.model, kin, project.welds, static_scene=scene,
                          use_rrt=True, rrt_max_iters=30)
    assert routed.transitions_rrt == (1,) and routed.status == "CLEAR"


@pytest.fixture
def window(qtbot):
    win = MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen)
    qtbot.addWidget(win, before_close_func=lambda w: w.modified(False))
    win.add_part(JOINT)
    win.detect()
    return win


def test_promote_preview_with_explicit_calibration_and_switch_back(iaii_assets, window):
    win = window
    win.add_part(ABB)
    part = win.hecz_preview.part
    assert part and win.actions_by_key["promote_arm"].isEnabled()
    win.properties.fields["promote_arm"].click()
    assert len(win.project.parts) == 1 and part.id not in win.geometry and win.hecz_preview.part is None
    assert not win.actions_by_key["promote_arm"].isEnabled()
    win.actions_by_key["generate_one"].trigger()
    old = win.project
    with pytest.raises(WeldError, match="ERR_PACKAGE"):
        win.set_workstation_robot_from_hecz(BAD)
    with pytest.raises(WeldError, match="PE_CHAIN_UNSUPPORTED"):
        win.set_workstation_robot_from_hecz(FLIP)
    with pytest.raises(WeldError, match="ERR_INVALID_MATRIX"):
        win.set_workstation_robot_from_hecz(ABB, tcp_matrix=np.zeros((4, 4)))
    assert win.project is old and win.station.program
    base, tcp = _pose(200, -950, -400), _pose(10, 0, 150)
    arm = win.set_workstation_robot_from_hecz(ABB, base_matrix=base, tcp_matrix=tcp)
    assert arm.model.base_matrix == base and win.project.cell.tcp_matrix == tcp
    assert arm.model.id == old.robots[0].id and not win.project.programs
    win.select("cell", None)
    win.properties.fields["base_X"].setValue(205.)
    assert arm.model.base_matrix[3] == win.station.view.base[0, 3] == 205.
    win.actions_by_key["switch_demo"].trigger()
    assert win.station.kin.model.urdf_file.endswith(".urdf") and len(win.project.welds) == 2


def test_library_scan_diagnostic_highlight_playback_correction_and_export(iaii_assets, window, qtbot, tmp_path):
    win = window
    win.project.fixtures.append(_block(45, (96, -200, 152)))
    dlg = LibraryDialog(win, component_root=ROOT, robot_lib_root=tmp_path, model_lib_root=tmp_path)
    dlg.setAttribute(Qt.WA_DontShowOnScreen)
    qtbot.addWidget(dlg)
    for path in (BAD, FLIP, FANUC, ABB):
        found = dlg.asset_tree.findItems(path.stem, Qt.MatchExactly | Qt.MatchRecursive)
        dlg.asset_tree.setCurrentItem(next(i for i in found if i.data(0, Qt.UserRole) == ("component", path)))
        assert dlg.btn_asset_robot.isEnabled() == (path in (ABB, FANUC))
    dlg.btn_asset_robot.click()
    station = win.station
    assert station.kin.model is win.project.robots[0] and not station.panel.preview
    win.actions_by_key["generate_one"].trigger()
    win.actions_by_key["scan"].trigger()
    assert station.busy
    qtbot.waitUntil(lambda: not station.busy, timeout=60000)
    assert station.solved.status == "COLLISION"
    row = station.rows.index(21)
    win.table.cellClicked.emit(row, 0)
    actors = station.view.actors["link:link_4"]
    assert len(actors) == len(station.kin.collision_meshes["link_4"]) > 1
    for actor in actors + station.view.actors["torch:枪体"]:
        assert not actor.mapper.scalar_visibility and actor.prop.color.hex_rgb.lower() == RED.lower()
    station.timeline.stop()
    for actor, mesh in zip(actors, station.kin.collision_meshes["link_4"], strict=True):
        assert actor.mapper.scalar_visibility
        np.testing.assert_array_equal(actor.mapper.dataset.cell_data["material"], mesh.visual.face_colors[:, :3])
    win.properties.fields["work_angle_deg"].setValue(68.)
    win.actions_by_key["scan"].trigger()
    qtbot.waitUntil(lambda: not station.busy, timeout=60000)
    assert station.solved.status == "CLEAR"
    station.timeline.seek(station.solved.duration_s/2)
    assert station.timeline.frame.phase == "weld"
    assert station.view.actors["link:link_4"][0] is actors[0]
    np.testing.assert_allclose(actors[0].user_matrix, station.timeline.frame.link_matrices["link_4"])
    station.timeline.play()
    assert station.timeline.timer.isActive()
    station.timeline.pause()
    win.apply_sensor_correction(manual_correction(dx_mm=.5))
    qtbot.waitUntil(lambda: not station.busy, timeout=60000)
    assert station.solved.status == "CLEAR" and station.solved.correction.method == "manual"
    assert win.export_robot_program(tmp_path/"M2ABB.ls").content
    assert win.export_process_report(tmp_path/"M2ABB.md").content
    win.actions_by_key["scan"].trigger()
    win.actions_by_key["cancel_scan"].trigger()
    qtbot.waitUntil(lambda: not station.busy, timeout=60000)
    assert station.solved.cancelled and PE_NOT_CHECKED in station.solved.report.code_counts
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        win.export_robot_program(tmp_path/"BLOCKED.ls")
