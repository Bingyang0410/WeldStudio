"""Physical positioning tests without an offline library or production CAD."""
from copy import deepcopy
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
import re
import subprocess
import sys
from zipfile import ZipFile

import pytest
from PySide6.QtCore import Qt
from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.collision.scene import StaticScene, build_world, check_world
from weldstudio.core.models import WeldError
from weldstudio.core.project_io import load_project, save_project, validate_project
from weldstudio.export import export_program
from weldstudio.export.report import export_report
from weldstudio.robot import load_robot
from weldstudio.trajectory.diagnostics import fully_clear
from weldstudio.trajectory.plan import plan_program, weld_targets
from weldstudio.trajectory.positioner_opt import optimize_positioner
from weldstudio.trajectory.program import make_program, cell_mounts
from weldstudio.welds.setups import activate_setup, create_custom_setup

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from weldstudio.app.workcell_wizard import _robot_source
from weldstudio.core.models import Fixture, Positioner, PositionerAxis, WeldPoint, WeldSeam, Workpiece


def pose(x=0., y=0., z=0., tilt=0.):
    m = np.eye(4)
    m[:3, 3] = x, y, z
    m[:3, :3] = Rotation.from_euler("y", tilt, degrees=True).as_matrix()
    return tuple(m.ravel().tolist())


def panel(single=False):
    p, kin = _robot_source("weld6_demo")
    axes = [PositionerAxis("revolute", pose(tilt=90), (-120., 120.), soft_limit=(-15., 100.))]
    if not single:
        axes.append(PositionerAxis("revolute", pose(tilt=-90), (-180., 180.), soft_limit=(-105., 105.)))
    pos = Positioner("turntable" if single else "positioner_2axis", pose(-110 if single else 0, z=-45),
                     axes=axes, id="ROT")
    p.positioners = [pos]
    # The demo block provides two orthogonal faces and a reliably located obstacle corner.
    mesh = trimesh.creation.box((112., 112., 110.)).apply_translation((0, 0, 87))
    part = Workpiece("试块", "stl", mesh.export(file_type="stl"), matrix=pose(z=-45))
    p.parts = [part]
    p.fixtures = [Fixture("夹具", (part.id,), dict(kind="box", size_mm=[140., 80., 32.]),
                          pose(-40 if single else 0, z=-29), id="CLAMP")]
    for name, mid, t, a in (("立缝", (56., 0., 42.), (0., 0., 1.), (1., 0., 0.)),
                            ("横缝", (0., 56., 49.), (1., 0., 0.), (0., 1., 0.))):
        points = [WeldPoint(tuple((np.array(mid)+dx*np.array(t)).tolist()), t) for dx in (-30, 30)]
        p.welds.append(WeldSeam(name, points, a, work_angle_deg=45., travel_angle_deg=0., part_id=part.id))
    if single:
        p.welds = p.welds[1:]
    return p, kin


def verify_axes(ext, text, solved):
    """Read the actual point records, including both representations in RAPID."""
    expected = np.array([f.positioner_joints["ROT"] for f in solved.frames])
    groups = {}
    if ext == "ls":
        for idx, block in re.findall(r"P\[(\d+)]\{(.*?)\};", text, re.S):
            axes = re.findall(r"J\d+ = ([+-]?[\d.]+) deg", block.split("GP2:")[1])
            groups[int(idx)] = list(map(float, axes))
    elif ext == "mod":
        for idx, block in re.findall(r"CONST (?:joint|rob)target [jp](\d+) := .*?,\[([^][]+)]\];", text):
            values = list(map(float, block.split(",")[:expected.shape[1]]))
            assert groups.setdefault(int(idx), values) == values
    elif ext == "jbi":
        for idx, block in re.findall(r"^EC(\d+)=(.*)$", text, re.M):
            groups[int(idx)+1] = list(map(float, block.split(",")))
    assert set(groups) == set(range(1, len(expected)+1)), (ext, len(groups), len(expected))
    actual = np.array([groups[i] for i in sorted(groups)])
    assert actual.shape == expected.shape
    error = float(abs(actual-expected).max())
    assert error < 1e-6
    return error


def test_pure_import():
    subprocess.run([sys.executable, "-c", "import sys, weldstudio.trajectory.positioner_opt\n"
                    "assert not any(m.startswith(('PySide6','vtk','pyvista')) for m in sys.modules)"], check=True)


@pytest.mark.parametrize("kind", ("empty", "carrier", "unmounted"))
def test_no_positioner(kind):
    p, k = panel()
    if kind == "empty":
        p.positioners.clear()
    elif kind == "carrier":
        p.positioners = [Positioner("linear_track", pose(), axes=[PositionerAxis("prismatic")],
                                    carries_robot=k.model.id)]
    else:
        p.fixtures.clear()
    before = deepcopy(p)
    r = optimize_positioner(p, k)
    assert not r.verified_clear and r.solved is None and "工件变位机" in r.message
    assert p == before


def test_turntable_limit_and_cancel():
    p, k = panel(True)
    axis = p.positioners[0].axes[0]
    axis.soft_limit = (-10., 85.25)
    a = optimize_positioner(p, k)
    b = optimize_positioner(p, k)
    assert a.weld_results == b.weld_results
    row, = a.weld_results
    assert row.after_angles_deg == (85.25,) and row.verified_clear and fully_clear(a.solved)
    assert (row.before_position, row.after_position) == ("PC/2G", "PB/2F")
    assert row.after_approach_z_deg == pytest.approx(4.75)
    axis.limit, axis.soft_limit = (-11., 85.25), (-100., 120.)
    assert optimize_positioner(p, k).weld_results == b.weld_results
    r = optimize_positioner(p, k, cancel_check=lambda: True)
    assert r.cancelled and not r.verified_clear and not r.program
    axis.soft_limit = (121., 150.)
    with pytest.raises(WeldError, match="交集"):
        optimize_positioner(p, k)


def test_reject_peak_and_all_blocked():
    p, k = panel()
    p.welds = p.welds[:1]
    p.fixtures.append(Fixture("挡块", (), dict(kind="box", size_mm=[1., 1., 1.]), pose(55.8, -141.8, 10.8)))
    result = optimize_positioner(p, k, max_candidates=5)
    row, = result.weld_results
    assert "PE_COLLISION" in row.rejected[0] and "(90.0, 90.0)" in row.rejected[0]
    assert row.after_angles_deg == (90., 85.) and row.after_position == "PB/2F"
    assert row.verified_clear and fully_clear(result.solved)
    p.fixtures[-1] = Fixture("全角封锁", (), dict(kind="box", size_mm=[6., 6., 6.]), pose(z=-45))
    before = deepcopy(p)
    failed = optimize_positioner(p, k, max_candidates=3)
    assert not failed.verified_clear and not failed.program and failed.attempts == 3 and p == before
    row, = failed.weld_results
    assert not row.verified_clear and row.after_angles_deg == row.before_angles_deg
    assert all("PE_COLLISION" in x for x in row.rejected)


def test_multi_weld_replay_and_physical_stations():
    p, k = panel()
    before = deepcopy(p)
    a = optimize_positioner(p, k.model, k)
    assert p == before and a.attempts == 3 and fully_clear(a.solved)
    assert [w.before_position for w in a.weld_results] == ["PF/3F", "PC/2G"]
    assert [w.after_angles_deg for w in a.weld_results] == [(90., 90.), (90., 0.)]
    assert all(w.after_position == "PB/2F" and w.after_approach_z_deg < 1e-6 for w in a.weld_results)
    p.programs = [a.program]
    archive = BytesIO()
    save_project(p, archive)
    restored = load_project(archive)
    assert p == restored
    arm = restored.robots[0]
    chain = load_robot(arm, restored.assets)
    solved = plan_program(restored, arm, chain, restored.welds, program=restored.programs[0], use_rrt=True)
    assert fully_clear(solved)
    assert [f.positioner_joints for f in a.solved.frames] == [f.positioner_joints for f in solved.frames]
    scene = StaticScene(restored, arm, chain, mounts=cell_mounts(restored))
    targets = {w.weld_id: w.after_angles_deg for w in a.weld_results}
    expected_tcp = {w.id: iter(weld_targets(restored, w)) for w in restored.welds}
    intermediate = set()
    for f in solved.frames:
        axes = f.positioner_joints
        q = axes["ROT"]
        world = build_world(restored, arm, chain, f.joints_deg, static_scene=scene, positioner_joints=axes)
        assert not check_world(world)
        platform, delta, issues = scene.placement(axes)
        assert not issues
        for body in world.parts+world.fixtures:
            np.testing.assert_allclose(body.matrix, delta["ROT"] @ scene.home[body.key], atol=1e-9)
        np.testing.assert_allclose(world.positioners[0].matrix, platform["ROT"], atol=1e-10)
        if f.phase in ("approach", "weld", "retract"):
            assert q == targets[f.weld_id]
        if f.phase == "weld":
            tcp = delta["ROT"] @ next(expected_tcp[f.weld_id])[1]
            np.testing.assert_allclose(f.tcp_matrix, tcp, atol=1e-4)
        if f.phase in ("transition", "park") and q not in (*targets.values(), (0., 0.)):
            intermediate.add(f.segment_index)
    assert intermediate == {1, 5, 9}
    assert solved.frames[-1].positioner_joints["ROT"] == (0., 0.)
    assert solved.frames[-1].joints_deg == arm.joint_zeros


@pytest.mark.parametrize("invalid", ("nan", "count", "axis", "limit", "phase"))
def test_invalid_or_omitted_target(invalid):
    p, k = panel()
    p.programs = [make_program(p, k.model, p.welds)]
    b = BytesIO()
    save_project(p, b)
    with ZipFile(b) as z:
        assert b"positioner_targets" not in z.read("program.json")
    assert load_project(b) == p
    s = p.programs[0].segments[0 if invalid == "phase" else 3]
    q = {"nan": (float("nan"), 1.), "count": (0.,), "limit": (101., 0.)}.get(invalid, (90., 0.))
    s.positioner_targets = {"absent" if invalid == "axis" else "ROT": q}
    with pytest.raises(WeldError):
        validate_project(p)


def test_nonzero_home_exports_and_setup_invalidation():
    p, k = panel()
    p.positioners[0].axes[1].home = 3.247
    first = create_custom_setup(p, "正面")
    other = create_custom_setup(p, "补焊")
    result = optimize_positioner(p, k)
    assert result.verified_clear
    p.programs = [result.program]
    assert result.weld_results[0].after_angles_deg == pytest.approx((90., 93.247), abs=1e-5)
    for plugin, ext in (("fanuc_ls", "ls"), ("abb_rapid", "mod"), ("yaskawa_inform", "jbi")):
        for mode in ("cartesian", "pulse" if ext == "jbi" else "joint"):
            file = export_program(plugin, p, result.solved, pose_mode=mode)
            assert first.id in file.filename
            verify_axes(ext, file.text, result.solved)
    for fmt in ("csv", "md", "json"):
        text = export_report(p, result.solved, fmt=fmt).text
        assert "PF/3F" in text and "PC/2G" in text and "PB/2F" in text
        if fmt == "md":
            assert "A1" in text and "A2" in text
        else:
            data = (json.loads(text)["welds"] if fmt == "json" else
                    [r for r in csv.DictReader(StringIO(text)) if r["phase"] == "weld"])
            for row, item in zip(data, result.weld_results, strict=True):
                angles = row["positioner_angles_deg"]
                assert tuple(json.loads(angles) if fmt == "csv" else angles) == item.after_angles_deg
    f = result.solved.frames[1]
    original = f.positioner_joints["ROT"]
    f.positioner_joints["ROT"] = (0., 0.)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("fanuc_ls", p, result.solved)
    f.positioner_joints["ROT"] = original
    activate_setup(p, other.id)
    assert not any(s.positioner_targets for program in p.programs for s in program.segments)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("fanuc_ls", p, result.solved)


def test_baseline_hashes():
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    arm = p.robots[0]
    solved = plan_program(p, arm, load_robot(arm, p.assets), p.welds, program=p.programs[0])
    expected = [
        "4044d68cf8948f094272ac746980e5199640ec058c2bb88df740dba635890d7a",
        "8da2060ecaa923437a9ce9ef39aa60cb4a1b45340419acfa3734e14d6c98b1b2",
        "591bb0b06ce8f5648c28e115a00187216b74259363d4d5141a28be87b73e5ba4",
        "809c9406c26d86a9c8fa161ebdeac52952be468f05bb49decabb24f279c21e73",
        "ed3c7e0639dca8e7e9918bdb9da6f2990db7d81d24844421752abea5bf9103c7",
        "50ddf252825f9ca0f985e96e0abf5331edd1fddad490e2c42ba52d7f6ee262c1",
        "c4ffc7a8db897a9995e74a7ea552576723671ef14476e652fb07e5ebef60f22d",
        "2895e08bbb6228b6d60d04b3b5e5c030cc96e450cc3d5a1c2b51a6f1efaf6f94",
        "53efd35328565df8ba781e47fcbbc27659b91fbdcb9c00814d1a067e9a4d98dc",
    ]
    files = [export_program(plugin, p, solved, pose_mode=mode)
             for plugin in ("fanuc_ls", "abb_rapid", "yaskawa_inform")
             for mode in ("cartesian", "pulse" if plugin == "yaskawa_inform" else "joint")]
    files.extend(export_report(p, solved, fmt=f) for f in ("md", "json", "csv"))
    assert [sha256(f.content).hexdigest() for f in files] == expected


def test_qt_worker_and_replay(qtbot):
    win = MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen)
    qtbot.addWidget(win, before_close_func=lambda obj: obj.modified(False))
    win.resize(1860, 1220)
    win.show()
    win.actions_by_key["optimize_positioner"].trigger()
    assert "无可用工件变位机" in win.log_box.toPlainText()
    p, k = panel()
    win.set_project(p, prepared_kin=k)
    win.select("welds_root", None)
    station = win.station
    assert not win.diagnostic_bar.positioner_button.isHidden()
    qtbot.mouseClick(win.properties.fields["optimize_positioner"], Qt.LeftButton)
    assert station.busy and station.jobs.jobs
    qtbot.waitUntil(lambda: not station.busy, timeout=60000)
    r = station.positioner_result
    assert r and r.verified_clear and r.solved is station.timeline.solved
    for item in r.weld_results:
        assert item.summary_zh in win.log_box.toPlainText()
        assert "CLEAR" in win.properties.fields["boat_"+item.weld_id].text()
    view = station.view
    for index in (1, 3, 5, 7, 9):
        samples = [f for f in r.solved.frames if f.segment_index == index]
        sample = samples[len(samples)//2]
        station.timeline.seek(sample.t_s)
        frame = station.timeline.frame
        assert "变位机 A1" in station.panel.clock.text() and "A2" in station.panel.clock.text()
        q = frame.positioner_joints["ROT"]
        rot = Rotation.from_euler("XZ", q, degrees=True).as_matrix()
        m = np.eye(4)
        m[:3, :3] = rot
        table = np.reshape(p.positioners[0].placement, (4, 4))
        delta = table @ m @ np.linalg.inv(table)
        np.testing.assert_allclose(view.actors["positioner:ROT"][0].user_matrix, table @ m, atol=1e-8)
        tilt = table.copy()
        tilt[:3, :3] = Rotation.from_euler("x", q[0], degrees=True).as_matrix()
        np.testing.assert_allclose(view.actors["positioner:ROT:tilt"][0].user_matrix, tilt, atol=1e-8)
        np.testing.assert_allclose(view.actors["part:"+p.parts[0].id][0].user_matrix, delta @ table, atol=1e-8)
        np.testing.assert_allclose(view.actors["torch:喷嘴"][0].user_matrix, frame.tcp_matrix, atol=1e-8)
        np.testing.assert_allclose(view.welds[0][1].user_matrix, delta, atol=1e-8)
        for link, matrix in frame.link_matrices.items():
            if "link:"+link in view.actors:
                np.testing.assert_allclose(view.actors["link:"+link][0].user_matrix, matrix, atol=1e-8)
    win.actions_by_key["scan"].trigger()
    qtbot.waitUntil(lambda: not station.busy, timeout=60000)
    assert fully_clear(station.solved)
    assert [f.positioner_joints for f in station.solved.frames] == [f.positioner_joints for f in r.solved.frames]
    win.diagnostic_bar.positioner_button.click()
    assert station.busy
    station.cancel()
    qtbot.waitUntil(lambda: not station.busy, timeout=60000)
    assert station.program == r.program and "已取消" in win.log_box.toPlainText()
