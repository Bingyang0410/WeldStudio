"""9c interlock tests. Only the bundled arm, synthetic welds and closed fixtures."""
from copy import deepcopy
from dataclasses import replace
import subprocess
import sys

import numpy as np
import pytest
from PySide6.QtCore import Qt

from weldstudio.app.main_window import MainWindow
from weldstudio.app.viewport import RED
from weldstudio.app.workcell_wizard import WorkcellSpec, prepare_workcell
from weldstudio.core.models import (
    ALL_PE_CODES, DUAL_PE_CODES, DUAL_PHASES, PHASES, PE_CODES, PE_ARM_INTERFERENCE,
    PE_SADDLE_GAP, PE_NOT_CHECKED, PE_COLLISION, SYNC_WAIT_PHASE, CollisionReport,
    CollisionSample, Diagnostic, Fixture, IDENTITY, WeldError, WeldPoint, WeldSeam,
)
from weldstudio.core.project_io import load_project, save_project
from weldstudio.trajectory.diagnostics import fully_clear
from weldstudio.trajectory.dual_plan import (
    evaluate_dual_timeline, plan_dual_program, verify_dual_spacetime,
)


def seam(x, y, z, sign=1, work=45., approach=(0., 0., 1.)):
    points = [WeldPoint((x+i*sign, y, z), (sign, 0., 0.)) for i in (-30, 30)]
    return WeldSeam(f"缝 {x} / {y}", points, tuple(approach/np.linalg.norm(approach)), work_angle_deg=work)


def cell(case, gap=None):
    mode = "dual_gantry_inverted" if case == "gantry" else "dual_floor_opposed"
    p, _, ks, _ = prepare_workcell(None, WorkcellSpec(layout_mode=mode, gantry_lateral_mm=-260.,
                                                     min_saddle_gap_mm=gap))
    if case == "gantry":
        p.welds = [seam(x, 0, 80, 1, 70, (0., -1., 1.)) for x in (-350, 350)]
    elif case == "center":
        p.welds = [seam(0, -4*s, 100, s) for s in (1, -1)]
    else:
        p.welds = [seam(x*s, -160*s, 180, s) for x in (0, 90) for s in (1, -1)]
    return p, ks


def test_pure_and_frozen():
    subprocess.run([sys.executable, "-c", "import sys, weldstudio.trajectory.dual_plan\n"
                    "assert not any(k.startswith(('PySide6','vtk','pyvista')) for k in sys.modules)"], check=True)
    assert PHASES == ("home", "approach", "weld", "retract", "transition", "park")
    assert PE_CODES == {"PE_COLLISION", "PE_JOINT_LIMIT", "PE_JOINT_FLIP", "PE_JOINT_WRAP",
                        "PE_IK_UNREACHABLE", "PE_IK_NO_CONVERGE", "PE_NOT_CHECKED", "PE_SINGULARITY",
                        "PE_CHAIN_UNSUPPORTED", "PE_URDF_INVALID"}
    assert ALL_PE_CODES == PE_CODES | DUAL_PE_CODES and DUAL_PHASES == (*PHASES, "sync_wait")
    for code in (PE_ARM_INTERFERENCE, PE_SADDLE_GAP):
        sample = CollisionSample(0, (0., 0., 0.), 0., IDENTITY, (), diagnostics=(Diagnostic(code, {}),))
        report = CollisionReport("", [sample])
        assert report.status == "COLLISION" and report.conflicts == [sample]


def assert_grid(d):
    assert d.sample_times_s[0] == 0. and d.sample_times_s[-1] == d.duration_s
    assert max(np.diff(d.sample_times_s)) <= .050000001
    assert {f.t_s for a in d.arm_trajectories.values() for f in a.frames} <= set(d.sample_times_s)


def test_parallel_four_roots_and_source():
    p, ks = cell("sides")
    source = deepcopy(p)
    d = plan_dual_program(p, ks)
    assert d.status == "CLEAR" and not d.conflicts and not d.sync_barriers
    assert d.speedup_ratio > 1.3 and d.min_clearance_mm > 0. and d.min_saddle_gap_mm is None
    assert_grid(d)
    for rid, arm in d.arm_trajectories.items():
        assert fully_clear(arm) and arm.frames[-1].phase == "park"
        pose = evaluate_dual_timeline(d, .4).arm_frames[rid]
        assert not np.allclose(pose.joints_deg, arm.frames[0].joints_deg)
    assert p == source and d.matches_source(p)
    p.welds[0].robot_id = d.robot_ids[0]
    assert not d.matches_source(p)
    with pytest.raises(WeldError, match="ERR_PROGRAM"):
        plan_dual_program(p, ks, welds=source.welds)


@pytest.fixture(scope="module")
def center():
    p, ks = cell("center")
    return p, plan_dual_program(p, ks, resolve_conflicts=False), plan_dual_program(p, ks)


def test_full_interference_trace(center):
    p, raw, _ = center
    assert raw.status == "COLLISION" and raw.min_clearance_mm == 0.
    assert_grid(raw)
    assert 1 < len({c.t_s for c in raw.conflicts}) < len(raw.sample_times_s)
    assert raw.code_counts[PE_ARM_INTERFERENCE] == len(raw.conflicts)
    c = next(c for c in raw.conflicts if c.point_mm and all(k.startswith("torch:") for k in c.pair))
    assert "Arm-1" in c.pair[0] and "Arm-2" in c.pair[1] and np.isfinite(c.point_mm).all()
    frame = evaluate_dual_timeline(raw, c.t_s)
    assert c in frame.conflicts and frame.status == "COLLISION"
    assert any(d.code == PE_ARM_INTERFERENCE and d.detail["pair"] == c.pair for d in frame.diagnostics)


def test_cancel_during_verification(center):
    p, raw, _ = center
    progress = []
    stopped = verify_dual_spacetime(p, raw.arm_trajectories,
                                    progress_cb=lambda n, total: progress.append(n),
                                    cancel_check=lambda: bool(progress and progress[-1] >= 33))
    assert stopped.cancelled and len(stopped.sample_times_s) == 33 < len(raw.sample_times_s)
    assert stopped.sample_times_s == raw.sample_times_s[:33]
    assert stopped.conflicts == tuple(c for c in raw.conflicts if c.t_s <= stopped.sample_times_s[-1])


def test_wait_and_safe_park(center):
    p, raw, d = center
    assert d.status == "CLEAR" and d.conflicts == () and not d.cancelled
    assert_grid(d)
    assert d.single_arm_reference_s == pytest.approx(sum(a.duration_s for a in raw.arm_trajectories.values()))
    assert d.speedup_ratio == pytest.approx(d.single_arm_reference_s/d.duration_s)
    assert all(fully_clear(a) for a in d.arm_trajectories.values())
    barrier, = d.sync_barriers
    assert barrier.sync_id == 1 and barrier.wait_start_s == 0. < barrier.wait_end_s
    assert barrier.after_weld_id and barrier.reason_zh
    a, b = d.robot_ids
    assert (barrier.releasing_robot_id, barrier.waiting_robot_id) == (a, b)
    for u in (.2, .5, 1.):
        f = evaluate_dual_timeline(d, u*barrier.wait_end_s).arm_frames[b]
        assert f.phase == SYNC_WAIT_PHASE and f.joints_deg == d.arm_trajectories[b].frames[0].joints_deg
    end = evaluate_dual_timeline(d, d.duration_s-.2).arm_frames[a]
    assert end.joints_deg == d.arm_trajectories[a].frames[-1].joints_deg
    again = verify_dual_spacetime(p, d.arm_trajectories)
    assert not again.conflicts and again.sample_times_s == d.sample_times_s


def test_late_conflict_returns_to_home_before_wait():
    p, ks = cell("center")
    p.welds[:0] = [seam(0, -160*s, 180, s) for s in (1, -1)]
    d = plan_dual_program(p, ks)
    assert d.status == "CLEAR" and not d.conflicts
    b, = d.sync_barriers
    assert b.wait_end_s > b.wait_start_s > 0.
    assert (b.before_weld_id, b.after_weld_id) == (p.welds[1].id, p.welds[-1].id)
    arm = d.arm_trajectories[b.waiting_robot_id]
    assert fully_clear(arm)
    assert [s.phase for s in arm.program.segments][5:8] == ["park", "sync_wait", "transition"]
    f = evaluate_dual_timeline(d, b.wait_start_s).arm_frames[b.waiting_robot_id]
    assert f.phase == "park" and f.joints_deg == arm.frames[0].joints_deg


def test_deadlock_transfer_never_breaks_manual_pin():
    p, ks = cell("gantry")
    p.welds = [seam(80, 0, 80, 1, 70, (0., -1., 1.))]
    w = p.welds[0]
    d = plan_dual_program(p, ks, strategy="makespan_balance")
    assert d.status == "CLEAR" and not d.conflicts and d.observed_min_saddle_gap_mm >= 750
    assert d.assignment.assignments[w.id] == p.robots[1].id and w.robot_id is None
    assert any("移交" in text for text in d.resolution_log)
    w.robot_id = p.robots[0].id
    unsafe = plan_dual_program(p, ks)
    assert unsafe.status == "COLLISION" and unsafe.assignment.assignments[w.id] == w.robot_id
    assert unsafe.code_counts[PE_SADDLE_GAP] and unsafe.code_counts[PE_ARM_INTERFERENCE]
    assert any(all(k.startswith("positioner:") for k in c.pair)
               for c in unsafe.conflicts if c.code == PE_ARM_INTERFERENCE)


def test_saddle_interlock_and_saved_margin(tmp_path):
    p, ks = cell("gantry", gap=850.)
    path = tmp_path/"gap.weldproj"
    save_project(p, path)
    p = load_project(path)
    raw = plan_dual_program(p, ks, resolve_conflicts=False)
    assert raw.status == "COLLISION" and raw.code_counts[PE_SADDLE_GAP] > 1
    assert raw.observed_min_saddle_gap_mm == pytest.approx(700.)
    assert raw.min_saddle_gap_mm == 850.
    assert all(c.gap_mm < c.min_gap_mm and c.code == PE_SADDLE_GAP for c in raw.conflicts)
    assert_grid(raw)
    d = plan_dual_program(p, ks)
    assert d.status == "CLEAR" and d.sync_barriers and not d.conflicts
    assert d.observed_min_saddle_gap_mm >= d.min_saddle_gap_mm
    frame = evaluate_dual_timeline(d, .3)
    assert len(frame.positioner_joints) == 2
    for pos in p.positioners:
        f = frame.arm_frames[pos.carries_robot]
        assert f.link_matrices["base_link"][0, 3] == pytest.approx(frame.positioner_joints[pos.id][0])


def test_idle_arm_checked_against_obstacle():
    p, ks = cell("sides")
    p.welds = p.welds[:1]
    d = plan_dual_program(p, ks)
    b = d.robot_ids[1]
    assert d.status == "CLEAR" and len(d.arm_trajectories[b].frames) == 1 and d.speedup_ratio == 1.
    home = evaluate_dual_timeline(d, 1.).arm_frames[b]
    pose = home.tcp_matrix.copy()
    pose[:3, 3] += 50*pose[:3, 2]
    p.fixtures.append(Fixture("障碍", (), dict(kind="box", size_mm=[80., 80., 80.]), tuple(pose.flat)))
    blocked = plan_dual_program(p, ks, use_rrt=False)
    assert blocked.status == "COLLISION" and PE_COLLISION in blocked.arm_trajectories[b].report.code_counts
    assert not blocked.sync_barriers and blocked.min_clearance_mm == 0.


def test_empty_partial_disabled_cancelled():
    p, ks = cell("sides")
    p.welds = [seam(2500, 0, 100), replace(p.welds[1], enabled=False)]
    with pytest.raises(WeldError, match="ERR_PROGRAM"):
        plan_dual_program(p, ks)
    p.welds.append(seam(0, -160, 180))
    partial = plan_dual_program(p, ks)
    assert partial.status == "NOT_CHECKED" and partial.code_counts[PE_NOT_CHECKED]
    assert partial.assignment.disabled_weld_ids == (p.welds[1].id,)
    cancelled = plan_dual_program(p, ks, cancel_check=lambda: True)
    assert cancelled.cancelled and cancelled.status == "NOT_CHECKED"
    assert not cancelled.sample_times_s


@pytest.fixture
def win(qtbot):
    w = MainWindow()
    qtbot.addWidget(w, before_close_func=lambda obj: obj.modified(False))
    w.setAttribute(Qt.WA_DontShowOnScreen)
    w.resize(1860, 1220)
    w.show()
    return w


def test_f8_worker_dual_playback(win, qtbot):
    p, ks = cell("sides")
    win.set_project(p)
    st = win.station
    win.activateWindow()
    qtbot.wait(100)
    qtbot.keyClick(win, Qt.Key_F8)
    assert st.busy and st.jobs.jobs and win.actions_by_key["cancel_scan"].isEnabled()
    qtbot.waitUntil(lambda: not st.busy, timeout=90000)
    assert st.dual_solved and st.dual_solved.status == "CLEAR", win.log_box.toPlainText()
    assert "提效" in st.panel.clock.text() and "×" in st.panel.clock.text()
    assert st.panel.strip.height() > 40 and not st.panel.strip.grab().isNull()
    assert all(win.program_root.child(i).childCount() > 2 for i in range(2))
    start = st.view.tcps
    st.panel.slider.setValue(25000)
    t = st.timeline.frame.t_s
    for rid, pose in st.view.tcps.items():
        assert not np.allclose(start[rid], pose)
        np.testing.assert_allclose(st.timeline.frame.arm_frames[rid].tcp_matrix, pose)
    st.panel.step.click()
    assert st.timeline.frame.t_s > t
    win.assign_welds_to_robot([p.welds[0]], p.robots[0].id)
    assert not st.dual_solved and not st.timeline.solved and not st.view.paths
    st.start()
    st.cancel()
    qtbot.waitUntil(lambda: not st.busy, timeout=30000)
    assert st.dual_solved is None and "取消" in win.summary.text()


def test_saddle_diagnostic_marks_both_carriages(win, qtbot):
    p, ks = cell("gantry")
    raw = plan_dual_program(p, ks, resolve_conflicts=False)
    win.set_project(p)
    st = win.station
    st.show_dual_result(raw)
    qtbot.wait(100)
    item = win.table.item(0, 0)
    assert item.text().strip() == PE_SADDLE_GAP
    qtbot.mouseClick(win.table.viewport(), Qt.LeftButton, pos=win.table.visualItemRect(item).center())
    assert "中心距不足" in win.diagnostic_bar.title.text()
    for track in p.positioners:
        actor = st.view.actors["positioner:"+track.id][0]
        assert actor.prop.color.hex_rgb == RED
        assert actor.user_matrix[0, 3] == pytest.approx(st.timeline.frame.positioner_joints[track.id][0])


def test_click_real_collision_and_wait_node(win, qtbot, center):
    p, raw, resolved = center
    win.set_project(deepcopy(p))
    st = win.station
    st.show_dual_result(raw)
    qtbot.wait(100)
    item = win.table.item(0, 0)
    assert item.text().strip() == PE_ARM_INTERFERENCE
    qtbot.mouseClick(win.table.viewport(), Qt.LeftButton, pos=win.table.visualItemRect(item).center())
    c = raw.conflicts[0]
    assert st.timeline.frame.t_s == c.t_s and "双臂互碰" in win.diagnostic_bar.title.text()
    for key in c.pair:
        assert st.view.actors[key][0].prop.color.hex_rgb == RED
    # Slider and wall clock values rarely hit a conflict timestamp exactly.
    late = raw.conflicts[len(raw.conflicts)//2]
    st.panel.slider.setValue(round(late.t_s/raw.duration_s*st.panel.slider.maximum()))
    assert st.timeline.frame.conflicts and st.timeline.frame.t_s in raw.sample_times_s
    st.show_dual_result(resolved)
    assert "CLEAR" in win.diagnostic_bar.badge.text()
    wait = win.program_root.child(1).child(1)
    assert "SyncWait" in wait.text(0)
    win.tree.setCurrentItem(wait)
    assert "SyncWait" in st.panel.joints.text()
    win.weld_items[p.welds[0].id].setCheckState(0, Qt.Unchecked)
    assert st.dual_solved is None and not win.program_root.child(1).childCount()
