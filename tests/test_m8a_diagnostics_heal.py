"""M8a checks use the shipped six-axis cell and real collision/IK scans."""
from copy import deepcopy
from dataclasses import replace
from time import sleep

import numpy as np
import pytest
from PySide6.QtCore import Qt, QThread
from PySide6.QtWidgets import QApplication

from scripts.verify_m8a_diagnostics import scenario
from weldstudio.app import scan_worker
from weldstudio.app.main_window import MainWindow
from weldstudio.core.models import (CollisionReport, CorrectionResult, Diagnostic, IDENTITY, PE_COLLISION,
                                    PE_IK_UNREACHABLE, PE_IK_NO_CONVERGE, PE_JOINT_FLIP, PE_JOINT_LIMIT,
                                    PE_JOINT_WRAP, PE_NOT_CHECKED, PE_SINGULARITY)
from weldstudio.core.project_io import load_project, save_project, validate_project
from weldstudio.robot.layout import bearing_surface
from weldstudio.robot.platforms import ENV_TABLE, ENV_PEDESTAL, ENV_RISERS
from weldstudio.trajectory import diagnostics
from weldstudio.trajectory.diagnostics import auto_heal_plan, diagnose_plan, fully_clear
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.program import make_program


@pytest.fixture(scope="module")
def clear_plan():
    p, k, _, _ = scenario("optimize_angles")
    p.welds[0].work_angle_deg = 68.
    solved = plan_program(p, k.model, k, p.welds, program=p.programs[0])
    assert fully_clear(solved)
    return p, k, solved


def with_event(solved, code, **details):
    event = Diagnostic(code, details)
    samples = solved.report.samples.copy()
    frames = list(solved.frames)
    samples[-1] = replace(samples[-1], diagnostics=(event,))
    report = CollisionReport(solved.program.id, samples)
    frames[-1] = replace(frames[-1], diagnostics=(event,), status=report.status)
    return replace(solved, frames=tuple(frames), report=report)


@pytest.mark.parametrize("pair,category,action", [
    (("part:work", "torch:喷嘴"), "torch_part_collision", "flip_weld"),
    (("link:J4", "fixture:"+ENV_TABLE), "table_collision", "add_risers"),
    (("fixture:"+ENV_RISERS, "torch:鹅颈"), "table_collision", "rotate_part_z90"),
    (("link:waist", "link:wrist"), "self_or_pedestal_collision", "recompute_station"),
    (("fixture:"+ENV_PEDESTAL, "link:wrist"), "self_or_pedestal_collision", "recompute_station"),
    (("torch:枪体", "fixture:clamp"), "fixture_collision", "optimize_angles"),
])
def test_contact_category_and_action(clear_plan, pair, category, action):
    p, k, solved = clear_plan
    result = diagnose_plan(p, with_event(solved, PE_COLLISION, pair=pair), k)
    assert result.status == "COLLISION" and result.issues[0].category == category
    assert result.issues[0].pair == pair and result.affected_weld_ids == (p.welds[0].id,)
    assert result.recommended_actions[0] == "auto_heal" and action in result.recommended_actions
    assert result.headline_zh in result.station_summaries[len(solved.frames)-1]
    assert result.advice_zh and "通过" not in result.headline_zh


@pytest.mark.parametrize("code,detail,axis", [
    (PE_JOINT_LIMIT, dict(joint="J2", q=-81., limit=[-60., 145.]), "J2"),
    (PE_JOINT_FLIP, dict(joint="J5", delta_deg=65.), "J5"),
    (PE_JOINT_WRAP, dict(joint="J6", wrap_total=380.), "J6"),
    (PE_SINGULARITY, dict(type="wrist", joint_direction=[0., .1, 0., -.8, .1, 0.]), "J4"),
])
def test_axis_number_and_warnings(clear_plan, code, detail, axis):
    p, k, s = clear_plan
    result = with_event(s, code, **detail)
    diag = diagnose_plan(p, result, k)
    assert not fully_clear(result) and diag.issues[0].category == "kinematic_warning"
    assert axis in diag.headline_zh and "optimize_angles" in diag.recommended_actions


@pytest.mark.parametrize("code,local", [(PE_IK_UNREACHABLE, True), (PE_IK_NO_CONVERGE, False)])
def test_distance_from_shoulder_not_solver_residual(clear_plan, code, local):
    p, k, s = clear_plan
    point = np.array(k.reach_center_mm)+[k.reach_mm+123.45, 0, 0]
    world = np.reshape(k.model.base_matrix, (4, 4)) @ np.r_[point, 1.]
    target = dict(target_mm=point) if local else dict(target_tcp_mm=world[:3])
    diag = diagnose_plan(p, with_event(s, code, residual_mm=900., **target), k)
    assert diag.issues[0].category == "unreachable"
    assert diag.issues[0].overreach_mm == pytest.approx(123.45)
    assert "超出约 123.5 mm" in diag.headline_zh and "recompute_station" in diag.recommended_actions
    inside = diagnose_plan(p, with_event(s, code, target_mm=k.reach_center_mm), k)
    assert "超出约" not in inside.headline_zh


def test_clear_preflight_and_unchecked_guard(clear_plan, monkeypatch):
    p, k, s = clear_plan
    assert not fully_clear(replace(s, cancelled=True))
    assert not fully_clear(replace(s, frames=s.frames[:-1]))
    diag = diagnose_plan(p, with_event(s, PE_NOT_CHECKED, reason="cancelled"), k)
    assert diag.issues[0].category == "cancelled" and "取消" in diag.headline_zh
    monkeypatch.setattr(diagnostics, "plan_program", lambda *a, **kw: pytest.fail("clear preflight must return"))
    a = auto_heal_plan(p, k.model, k, solved=s)
    assert a.healed and not a.changed and not a.cancelled and a.solved is s
    assert a.diagnosis.status == "CLEAR" and not a.diagnosis.issues and not a.diagnosis.recommended_actions
    assert "可导出机器人程序与工艺报表" in a.diagnosis.summary_zh


@pytest.mark.parametrize("case,step", [("optimize_angles", 1), ("flip_and_optimize", 2),
                                        ("add_risers", 3), ("recompute_station", 3)])
def test_real_ladder_and_source_isolation(case, step, tmp_path, monkeypatch):
    p, k, g, limits = scenario(case)
    before = deepcopy(p)
    calls, progress = [], []

    def verify(project, model, arm, welds, **options):
        assert project is not p and arm.model is model and model is not k.model
        assert options["use_rrt"] is True and options["joint_limits"] == limits
        calls.append(plan_program(project, model, arm, welds, **options))
        return calls[-1]

    monkeypatch.setattr(diagnostics, "plan_program", verify)
    result = auto_heal_plan(p, k.model, k, geometry=g, joint_limits=limits,
                            progress_cb=lambda *event: progress.append(event))
    assert result.healed and result.changed and not result.cancelled
    assert p == before and k.model == before.robots[0]
    assert result.solved is calls[-1] and fully_clear(result.solved)
    assert not fully_clear(calls[0]) and not result.solved.report.code_counts
    stages = result.attempts
    assert [s.step for s in stages] == list(range(step+1))
    assert all(not a.accepted for a in stages[:-1])
    assert stages[-1].action == case and stages[-1].accepted
    assert stages[-1].after_conflicts == stages[-1].after_issues == 0
    assert stages[-1].before_issues > 0 and all(x.elapsed_s >= 0 for x in stages)
    assert progress[0][1:] == (0, 3) and progress[-1][1:] == (step, 3)
    candidate = result.candidate_project
    assert candidate.programs == before.programs
    assert result.solved.matches_source(candidate, candidate.robots[0])
    validate_project(candidate)
    path = tmp_path/(case+".weldproj")
    save_project(candidate, path)
    assert load_project(path) == candidate
    if case == "optimize_angles":
        assert p.welds[0].work_angle_deg == 45. != candidate.welds[0].work_angle_deg
        assert stages[-1].before_conflicts == 12
    if case == "flip_and_optimize":
        assert candidate.welds[0].points[0].xyz == p.welds[0].points[-1].xyz
        assert candidate.welds[0].work_angle_deg != p.welds[0].work_angle_deg
        for f in result.solved.frames:
            assert -30 <= f.joints_deg[3] <= 30 and -76 <= f.joints_deg[5] <= 360
    if case == "add_risers":
        old = bearing_surface(p)
        support = bearing_surface(candidate)
        assert support.holder_fixture.id == ENV_RISERS and support.top_z == old.top_z
        assert support.holder_fixture.holds == (p.parts[0].id,)
        table = next(f for f in candidate.fixtures if f.id == ENV_TABLE)
        assert not table.holds and table.placement[11] == old.top_z-60.
        assert any(e.category == "table_collision" for e in diagnose_plan(p, calls[0], k).issues)
    if case == "recompute_station":
        assert PE_IK_UNREACHABLE in calls[0].report.code_counts
        assert candidate.robots[0].base_matrix != p.robots[0].base_matrix
        assert any(f.id == ENV_PEDESTAL for f in candidate.fixtures)


def test_fixed_correction_blocks_unreachable_layout():
    p, k, g, _ = scenario("recompute_station")
    original = deepcopy(p)
    correction = CorrectionResult(IDENTITY, "manual", 1.)
    a = auto_heal_plan(p, k.model, k, geometry=g, correction=correction)
    assert not a.healed and not a.changed and a.candidate_project is None
    assert "不可达" in a.summary_zh and "固定纠偏" in a.summary_zh and p == original
    assert all(t.step < 3 and not t.accepted for t in a.attempts)


def test_partial_improvement_never_adopted():
    p, k, g, _ = scenario("optimize_angles")
    far = deepcopy(p.welds[0])
    far.id, far.name = "far", "远侧"
    for pt in far.points:
        pt.xyz = (pt.xyz[0]+5000., *pt.xyz[1:])
    p.welds.append(far)
    p.programs[:] = [make_program(p, k.model, p.welds)]
    original = deepcopy(p)
    # Selecting just W001 must never drop the unreachable run from verification.
    result = auto_heal_plan(p, k.model, k, [p.welds[0]], geometry=g, correction=CorrectionResult(IDENTITY, "manual", 1.))
    assert not result.healed and result.candidate_project is None and not result.changed
    assert "部分改善" in result.summary_zh and "不可达" in result.summary_zh
    assert result.best_partial and not result.best_partial.accepted
    assert result.best_partial.after_conflicts == 0 < result.best_partial.before_conflicts
    assert result.best_partial.after_issues > 0 and p == original


def test_cancel_during_search_is_latched():
    p, k, g, _ = scenario("optimize_angles")
    before = deepcopy(p)
    events = []

    def stop():
        return bool(events and "枪姿 1/" in events[-1])

    a = auto_heal_plan(p, k.model, k, geometry=g, cancel_check=stop,
                       progress_cb=lambda label, i, total: events.append(label))
    assert a.cancelled and not a.healed and not a.changed and "取消" in a.summary_zh
    assert a.attempts[-1].step == 1 and a.candidate_project is None and before == p


@pytest.fixture
def win(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("WELDSTUDIO_COMPONENT_DIR", str(tmp_path/"empty"))
    w = MainWindow()
    w.setAttribute(Qt.WA_DontShowOnScreen)
    qtbot.addWidget(w, before_close_func=lambda x: x.modified(False))
    w.resize(1700, 1080)
    w.show()
    p, _, _, _ = scenario("optimize_angles")
    w.set_project(p, tmp_path/"原文件.weldproj")
    return w


def wait_worker(win, qtbot):
    def finished():
        sleep(.01)
        return not win.station.busy and not win.station.jobs.jobs

    qtbot.waitUntil(finished, timeout=90000)


def test_ui_locate_and_worker_adoption(win, qtbot, monkeypatch):
    worker_threads, progress = [], []
    heal = scan_worker.auto_heal_plan

    def observed(*args, **kwargs):
        worker_threads.append(QThread.currentThread() != QApplication.instance().thread())
        return heal(*args, **kwargs)

    monkeypatch.setattr(scan_worker, "auto_heal_plan", observed)
    station, bar = win.station, win.diagnostic_bar
    station.jobs.heal_progress.connect(lambda v, text, i, n: progress.append(text))
    win.select("cell", None)
    previous, path = win.project, win.path
    station.start()
    wait_worker(win, qtbot)
    assert bar.isVisible() and "干涉" in bar.title.text() and "F9" in bar.advice.text()
    assert len(bar.buttons) == 6 and not bar.buttons["add_risers"].isEnabled()
    row = next(i for i, e in enumerate(station.diagnosis.issues) if e.category == "torch_part_collision")
    item = win.table.item(row, 0)
    win.table.scrollToItem(item)
    QApplication.processEvents()
    qtbot.mouseClick(win.table.viewport(), Qt.LeftButton, pos=win.table.visualItemRect(item).center())
    assert station.timeline.frame.index == station.rows[row]
    assert win.active() is previous.welds[0] and f"#{station.rows[row]:03}" in bar.title.text()
    assert "焊枪" in bar.title.text() and "接触点" in bar.details.text()
    qtbot.mouseClick(bar.buttons["auto_heal"], Qt.LeftButton)
    assert station.busy and station.healing and not bar.buttons["auto_heal"].isEnabled()
    wait_worker(win, qtbot)
    assert worker_threads == [True] and any("枪姿" in label for label in progress)
    assert station.last_heal and station.last_heal.healed, win.log_box.toPlainText()
    assert station.solved is station.timeline.solved and fully_clear(station.solved)
    assert win.project is not previous and win.path == path and win.dirty
    assert previous.welds[0].work_angle_deg == 45 and win.active() is win.project.welds[0]
    assert win.properties.fields["work_angle_deg"].value() == win.active().work_angle_deg
    assert "CLEAR" in bar.title.text() and "可导出" in bar.advice.text()
    assert "干涉站 12 → 0" in win.log_box.toPlainText()
    assert win.table.rowCount() == 5 and all(win.table.item(i, 0).text().strip() == "CLEAR" for i in range(5))
    station.locate(3)
    assert "该站检查通过" in bar.title.text() and win.active().name == "W001"


def test_ui_quick_controls_and_cancel(win, qtbot):
    win.station.start()
    wait_worker(win, qtbot)
    saved = deepcopy(win.project)
    win.start_auto_heal()
    win.actions_by_key["cancel_scan"].trigger()
    wait_worker(win, qtbot)
    assert saved == win.project and not win.dirty and "取消" in win.diagnostic_bar.title.text()
    win.diagnostic_bar.buttons["flip_weld"].click()
    win.station.timer.stop()
    assert saved.welds[0].points[-1].xyz == win.active().points[0].xyz
    assert win.station.solved is None and win.dirty
    p, _, _, _ = scenario("add_risers")
    win.set_project(p)
    win.station.start()
    wait_worker(win, qtbot)
    assert win.diagnostic_bar.buttons["add_risers"].isEnabled()
    win.diagnostic_bar.buttons["add_risers"].click()
    win.station.timer.stop()
    assert bearing_surface(p).holder_fixture.id == ENV_RISERS
    win.apply_diagnostic_action("rotate_part_z90")
    win.station.timer.stop()
    assert win.properties.fields["Rz"].value() == 90.
    win.apply_diagnostic_action("recompute_station")
    win.station.timer.stop()
    assert win.station.solved is None and win.viewport.floor_z < -60.


def test_ui_stale_worker_is_discarded(win, qtbot):
    p, _, _, _ = scenario("recompute_station")
    win.set_project(p)
    win.start_auto_heal()
    p.name = "试算期间修改的名称"
    saved = deepcopy(p)
    wait_worker(win, qtbot)
    assert win.project == saved and not win.station.solved and "丢弃" in win.diagnostic_bar.badge.text()


def test_ui_unsolved_no_program_no_change(win, qtbot):
    p, _, _, _ = scenario("recompute_station")
    p.programs.clear()
    win.set_project(p)
    win.correction = CorrectionResult(IDENTITY, "manual", 1.)
    before = deepcopy(p)
    win.start_auto_heal()
    wait_worker(win, qtbot)
    assert win.project == before and not win.dirty and not win.project.programs
    assert "固定纠偏" in win.diagnostic_bar.title.text()
    assert win.station.last_heal and win.station.last_heal.candidate_project is None


def test_stale_clear_is_rechecked_instead_of_reused(clear_plan):
    original, k, solved = clear_plan
    p = deepcopy(original)
    p.welds[0].work_angle_deg = 45.
    stages = []
    result = auto_heal_plan(p, p.robots[0], k, solved=solved,
                            progress_cb=lambda label, n, total: stages.append(n),
                            cancel_check=lambda: 1 in stages)
    assert result.cancelled and not result.healed and not result.changed
    assert result.attempts[0].status == "COLLISION" and result.attempts[0].after_conflicts == 12
    assert p.welds[0].work_angle_deg == 45. and original.welds[0].work_angle_deg == 68.


def test_ui_station_change_and_correction_lock(win, qtbot):
    p, k, _, _ = scenario("recompute_station")
    win.set_project(p)
    win.station.limits = {"J2": (-145., 150.)}
    win.start_auto_heal()
    wait_worker(win, qtbot)
    assert win.station.last_heal.healed and fully_clear(win.station.solved)
    assert win.station.last_heal.attempts[-1].action == "recompute_station"
    assert win.station.kin.model is win.project.robots[0]
    assert win.station.limits == {"J2": (-145., 150.)}
    assert win.station.kin.model.base_matrix != k.model.base_matrix
    np.testing.assert_allclose(win.station.view.base, win.station.solved.base)
    win.correction = CorrectionResult(IDENTITY, "manual", 1.)
    before = deepcopy(win.project)
    with pytest.raises(ValueError, match="纠偏"):
        win.apply_diagnostic_action("recompute_station")
    assert win.project == before
