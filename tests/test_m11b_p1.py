"""M11b. All fixtures are local, generated demo cells. No production CAD or cached robots."""
from dataclasses import replace
from io import BytesIO
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from scripts.verify_m11b_p1_suite import audit_exports, benchmark_ik, benchmark_plan, demo_gantry
from weldstudio.collision import scene
from weldstudio.core.models import WeldError
from weldstudio.core.project_io import load_project, save_project
from weldstudio.export import export_program
from weldstudio.robot import kinematics as ik, limits
from weldstudio.robot.layout import carrier_tracking, bearing_surface
from weldstudio.trajectory.diagnostics import fully_clear
from weldstudio.trajectory.plan import plan_program, weld_targets
from weldstudio.welds.setups import activate_setup, auto_split_yaw180_setups, require_setup_scope


def test_dense_plate_batching_matches_reference(monkeypatch):
    import trimesh
    from weldstudio.collision.checker import Obstacle, reference_collision
    # One oblique triangle spans every leaf AABB. The last face alone
    # intersects in the positive case, after several subdivisions.
    target = Obstacle(trimesh.creation.icosphere(subdivisions=3, radius=1.))
    vertices = np.array([[-10., -10., -20.], [10., -10., 0.], [0., 10., 10.]])
    assert len(target.mesh.faces)*64 > 65536
    sizes = []
    original = target._surface.pairs

    def spy(lower, upper):
        sizes.append(len(lower))
        return original(lower, upper)

    monkeypatch.setattr(target._surface, "pairs", spy)
    for depth in (8., 0.):
        points = np.tile(vertices+[0., 0., 8.], (64, 1))
        points[-3:] = vertices+[0., 0., depth]
        tool = trimesh.Trimesh(points, np.arange(len(points)).reshape(-1, 3), process=False)
        with reference_collision():
            expected = target.contact(tool)
        actual = target.contact(tool)
        assert actual == expected
        assert (actual is None) == bool(depth)
    assert max(sizes) == 64 and min(sizes) < 64


def test_pure_import():
    subprocess.run([sys.executable, "-c", """
import sys
import weldstudio.robot.kinematics, weldstudio.robot.layout, weldstudio.trajectory.plan
import weldstudio.welds.setups, weldstudio.export.plugins.kuka_krl
assert not any(m.startswith(('PySide6', 'pyvista', 'vtk')) for m in sys.modules)
"""], check=True)


def test_dls_independent_recheck(monkeypatch):
    _, k, _ = demo_gantry()
    q = np.array(k.model.joint_zeros)
    goal = ik.fk(k, q+[.2, -.4, .2, .1, .5, .4])
    probes = []
    for mod, name in ((ik, "fk"), (ik, "residuals"), (ik, "_jumps"), (limits, "check_limits"),
                      (limits, "geometric_jacobian"), (limits, "check_singularity")):
        spy = Mock(wraps=getattr(mod, name))
        monkeypatch.setattr(mod, name, spy)
        probes.append(spy)
    sol = ik.solve_ik(k, goal, prev_q=q).solution
    assert sol.detail["solver"] == "dls" and 0 < sol.detail["iterations"] <= 10
    assert all(spy.called for spy in probes)
    assert not limits.check_limits(k, sol.q_deg) and not ik._jumps(k, q, sol.q_deg, 30.)
    mm, rad = ik.residuals(ik.fk(k, sol.q_deg), goal)
    assert mm < .1 and rad < .001
    with ik.dls_mode(False):
        assert "solver" not in ik.solve_ik(k, goal, prev_q=q).solution.detail
    assert ik.solve_ik(k, goal, prev_q=q).solution.detail["solver"] == "dls"


@pytest.mark.parametrize("why", ["jump", "limit", "singular", "budget", "recheck"])
def test_dls_fallback(why, monkeypatch):
    _, k, _ = demo_gantry()
    q = np.array(k.model.joint_zeros)
    delta = np.array([.1, -.3, .2, .1, .3, .2])
    options = {}
    if why == "jump":
        options["jump_deg"] = .01
    elif why == "limit":
        k = replace(k, active=(replace(k.active[0], upper=q[0]+.01), *k.active[1:]))
    elif why == "singular":
        q[4] = .1
        delta[4] = -.1
        assert limits.check_singularity(k, q+delta)
    elif why == "budget":
        options["optimizer_budget"] = 2
    goal = ik.fk(k, q+delta)
    if why == "recheck":
        real = ik.fk
        bad = goal.copy()
        bad[0, 3] += .2
        monkeypatch.setattr(ik, "fk", lambda *args: bad)
        assert ik._warm_dls(k, goal, q, 80, 30.) is None
        monkeypatch.setattr(ik, "fk", real)
        return
    slow = Mock(wraps=ik.ik_all)
    monkeypatch.setattr(ik, "ik_all", slow)
    ik.solve_ik(k, goal, prev_q=q, **options)
    assert slow.called
    np.testing.assert_array_equal(slow.call_args_list[0].args[2][0], q)


def test_conservative_envelopes():
    _, k, _ = demo_gantry()
    rng = np.random.default_rng(180)
    for _ in range(300):
        q = [rng.uniform(max(-360, j.lower), min(360, j.upper)) for j in k.active]
        goal = ik.fk(k, q)
        assert ik._sphere_gap(k, goal) < .1 and ik._wrist_gap(k, goal) < .1
    target = np.diag([1., -1., -1., 1.])
    target[2, 3] = k.reach_center_mm[2]+k.reach_mm-1.
    assert ik._sphere_gap(k, target) < 0 < ik._wrist_gap(k, target)
    rejected = ik.solve_ik(k, target)
    assert rejected.attempts == 0 and rejected.diagnostics[0].detail["reason"] == "outside_wrist_envelope"
    target[0, 3] = 1e4
    assert ik.solve_ik(k, target).attempts == 0


def test_300_station_comparison(monkeypatch):
    p, k, g = demo_gantry(1495.)
    single = benchmark_ik(k, n=32)
    assert single["dls_converged"] == 32
    # Compare solver work deterministically. Loaded CI clocks are not a safety criterion.
    calls = {True: 0, False: 0}
    fallback = ik.ik_all

    def counted(*args, **kw):
        calls[ik._DLS.get()] += 1
        return fallback(*args, **kw)

    monkeypatch.setattr(ik, "ik_all", counted)
    s, data = benchmark_plan(p, k, g, rounds=1)
    assert data["weld_stations"] == 300 and fully_clear(s)
    assert calls[False] >= 600 and calls[True] < calls[False]/4
    print(single, data)


def test_tracking_all_stations_and_four_exports(monkeypatch, tmp_path):
    p, k, g = demo_gantry()
    assert p.welds[0].length > 2*k.reach_mm
    track, = p.positioners
    track.axes[0] = replace(track.axes[0], soft_limit=(-1004., 1004.))
    checked = []
    real = scene.check_world

    def inspect(world, *args, **kwargs):
        assert world.positioners and world.robot_links and world.parts and world.torch and world.fixtures
        checked.append((world.tcp.tobytes(), world.positioners[0].matrix[0, 3]))
        return real(world, *args, **kwargs)

    monkeypatch.setattr(scene, "check_world", inspect)
    s = plan_program(p, k.model, k, p.welds, use_rrt=True)
    assert fully_clear(s) and len(s.checked_axes) == len(s.frames)
    frames = [f for f in s.frames if f.phase == "weld"]
    assert len({f.segment_index for f in frames}) == 1
    x = np.array([f.positioner_joints[track.id][0] for f in frames])
    assert x[0] == -1004 and x[-1] == 1004
    dx = np.diff(x)
    assert dx.min() > 0 and dx.max() <= 5.
    assert (dx/np.diff([f.t_s for f in frames])).max() <= 500.
    observed = dict(checked)
    np.testing.assert_allclose([observed[f.tcp_matrix.tobytes()] for f in frames], x, atol=1e-8)
    report = audit_exports(p, s, "SYNC", tmp_path)
    assert max(report["max_error_mm"].values()) < 1e-6 and len(list(tmp_path.iterdir())) == 5
    frames[7].positioner_joints[track.id] = (0.,)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("kuka_krl", p, s)


def test_comfortable_short_and_explicit_fixed():
    p, k, g = demo_gantry(120.)
    assert carrier_tracking(p, k, weld_targets(p, p.welds[0])) is None
    fixed = plan_program(p, k.model, k, p.welds)
    assert fully_clear(fixed) and not fixed.checked_axes
    p, k, g = demo_gantry(560.)
    uid = p.positioners[0].id
    assert carrier_tracking(p, k, weld_targets(p, p.welds[0])) is not None
    s = plan_program(p, k.model, k, p.welds, positioner_joints={uid: (10.,)}, use_rrt=False)
    assert {f.positioner_joints[uid] for f in s.frames if f.phase == "weld"} == {(10.,)}


def test_yaw_two_side_roundtrip_and_plan(tmp_path):
    p, k, g = demo_gantry(100., wide=True)
    a = auto_split_yaw180_setups(p, g, k, details=True)
    assert not a.uncovered and max(a.seating_errors_mm) < 1e-5
    assert [s.weld_ids for s in a.setups] == [[w.id] for w in p.welds]
    p.setups = a.setups
    original = np.array([[pt.xyz for pt in w.points] for w in p.welds])
    part, = p.parts
    for _ in range(10):
        for side in reversed(a.setups):
            activate_setup(p, side.id)
            assert abs(g[part.id].world_mesh(part).bounds[0, 2]-bearing_surface(p).top_z) < 1e-5
            expected = original if side.id == "YAW1" else original*[-1., -1., 1.]
            np.testing.assert_allclose([[pt.xyz for pt in w.points] for w in p.welds], expected, rtol=0, atol=1e-6)
    for item in p.setups:
        activate_setup(p, item.id)
        s = plan_program(p, k.model, k, [w for w in p.welds if w.enabled], use_rrt=True)
        assert fully_clear(s)
        p.programs = [s.program]
        audit_exports(p, s, "Y", tmp_path)
        buf = BytesIO()
        save_project(p, buf)
        restored = load_project(buf)
        assert restored.setups == p.setups and restored.active_setup_id == item.id
        assert restored.welds == p.welds
    assert len(list(tmp_path.iterdir())) == 10


def test_yaw_excludes_unreachable_and_rejects_bad_support():
    p, k, g = demo_gantry(100., wide=True)
    w = p.welds[-1]
    w.points = [replace(pt, xyz=(0., i, 5000.)) for i, pt in enumerate(w.points)]
    a = auto_split_yaw180_setups(p, g, k, details=True)
    assert set(a.uncovered) == {w.id} and "高度" in a.uncovered[w.id]
    p.setups = a.setups
    activate_setup(p, "YAW_PENDING")
    assert not any(w.enabled for w in p.welds)
    with pytest.raises(WeldError, match="仅供复核"):
        require_setup_scope(p)
    holder = bearing_surface(p).holder_fixture
    saved = holder.holds
    holder.holds = []
    with pytest.raises(WeldError, match="holds"):
        auto_split_yaw180_setups(p, g, k)
    holder.holds = saved
    m = np.reshape(p.parts[0].matrix, (4, 4)).copy()
    m[2, 3] -= .01
    p.parts[0].matrix = tuple(m.flat)
    with pytest.raises(WeldError, match="穿透"):
        auto_split_yaw180_setups(p, g, k)


def test_yaw_desktop(qtbot, tmp_path):
    from PySide6.QtCore import Qt
    from weldstudio.app.main_window import MainWindow
    win = MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen)
    qtbot.addWidget(win, before_close_func=lambda obj: obj.modified(False))
    win.resize(1860, 1220)
    win.show()
    p, k, g = demo_gantry(100., wide=True)
    win.set_project(p, prepared_geometry=g, prepared_kin=k)
    win.select("welds_root", None)
    win.actions_by_key["auto_split_yaw180"].trigger()
    assert len(p.setups) == 2
    qtbot.mouseClick(win.properties.fields["auto_split_yaw180"], Qt.LeftButton)
    assert "几何覆盖" in win.log_box.toPlainText()
    win.activateWindow()
    qtbot.wait(100)
    for index, item in enumerate(p.setups):
        win.setup_combo.setCurrentIndex(index)
        assert p.active_setup_id == item.id and not win.station.solved
        assert p.parts[0].matrix == item.part_matrices[p.parts[0].id]
        for w in p.welds:
            assert w.enabled == (w.id in item.weld_ids)
            np.testing.assert_allclose(win.viewport.weld_pick_points[w.id], [pt.xyz for pt in w.points])
        qtbot.keyClick(win, Qt.Key_F8)
        qtbot.waitUntil(lambda: not win.station.busy, timeout=60000)
        assert fully_clear(win.station.solved), win.log_box.toPlainText()
        win.export_robot_program(tmp_path/"JOB.src", "kuka_krl")
        assert all((tmp_path/f"JOB_{item.id}.{ext}").exists() for ext in ("src", "dat"))
