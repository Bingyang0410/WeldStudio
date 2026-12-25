"""Small, reproducible physical cases for the 8a desktop verification."""
from copy import deepcopy
from dataclasses import asdict
import json
import os
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from weldstudio import EXAMPLES
from weldstudio.cad.importer import read_geometry
from weldstudio.core.models import CorrectionResult, IDENTITY
from weldstudio.core.project_io import load_project
from weldstudio.robot import load_robot
from weldstudio.robot.layout import place_robot_relative_to_table
from weldstudio.robot.platforms import build_stable_workcell
from weldstudio.trajectory.diagnostics import auto_heal_plan, diagnose_plan, fully_clear
from weldstudio.trajectory.plan import plan_program

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"


def scenario(case):
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    k = load_robot(p.robots[0], p.assets)
    g = {q.id: read_geometry(q) for q in p.parts}
    w = p.welds[0]
    limits = {}
    if case in ("optimize_angles", "flip_and_optimize"):
        w.work_angle_deg = 45.
        if case == "flip_and_optimize":
            limits = {"J4": (-30., 30.), "J6": (-76., 360.)}
    else:
        p.fixtures.clear()
        p.positioners.clear()
        if case == "add_risers":
            # A low seam along the lower front edge. Even the upper work-angle
            # bound leaves the nozzle rim below the plate's bottom surface.
            for q, x in zip(w.points, (-40., 40.), strict=True):
                q.xyz = (x, -95., -12.)
            tilt = np.deg2rad(23.)
            w.approach_dir = (0., -float(np.cos(tilt)), -float(np.sin(tilt)))
            w.work_angle_deg = 80.
            m = np.reshape(k.model.base_matrix, (4, 4)).copy()
            m[:3, 3] = (0., -740., -100.)
            k.model.base_matrix = tuple(m.ravel().tolist())
            build_stable_workcell(p, g, kin=k, table_preset="table_compact")
        elif case == "recompute_station":
            place_robot_relative_to_table(p, g, k, clearance_mm=1700., anchor=(0., 0., -12.))
        else:
            raise ValueError(case)
    return p, k, g, limits


def verify_case(case):
    p, k, geometry, limits = scenario(case)
    original = deepcopy(p)
    before = plan_program(p, k.model, k, p.welds, program=p.programs[0], joint_limits=limits, use_rrt=True)
    diagnosis = diagnose_plan(p, before, k)
    start = perf_counter()
    result = auto_heal_plan(p, k.model, k, solved=before, geometry=geometry, joint_limits=limits)
    elapsed = perf_counter()-start
    assert p == original and result.changed and result.healed and fully_clear(result.solved)
    assert result.attempts[-1].action == case and result.attempts[-1].accepted
    candidate = result.candidate_project
    assert result.solved.matches_source(candidate, candidate.robots[0])
    print(case, before.status, "->", result.solved.status, round(elapsed, 3), flush=True)
    return dict(before=before.status, before_codes=before.report.code_counts,
                before_stations=len(before.frames), before_conflicts=len(before.report.conflicts),
                max_overreach_mm=max((i.overreach_mm or 0. for i in diagnosis.issues), default=0.),
                categories=sorted({e.category for e in diagnosis.issues}), diagnosis=diagnosis.summary_zh,
                after=result.solved.status, after_codes=result.solved.report.code_counts,
                stations=len(result.solved.frames), conflicts=len(result.solved.report.conflicts),
                original_unchanged=p == original, attempts=[asdict(a) for a in result.attempts],
                work_angle_deg=candidate.welds[0].work_angle_deg, travel_angle_deg=candidate.welds[0].travel_angle_deg,
                flipped=candidate.welds[0].points[0].xyz == p.welds[0].points[-1].xyz,
                base_matrix=candidate.robots[0].base_matrix, fixtures=[f.id for f in candidate.fixtures],
                seconds=elapsed)


def verify_rejections():
    p, k, geometry, _ = scenario("recompute_station")
    before = deepcopy(p)
    fixed = auto_heal_plan(p, k.model, k, geometry=geometry, correction=CorrectionResult(IDENTITY, "manual", 1.))
    progress = []
    stopped = auto_heal_plan(p, k.model, k, geometry=geometry,
                             progress_cb=lambda title, step, total: progress.append(title),
                             cancel_check=lambda: bool(progress and "枪姿 1/" in progress[-1]))
    assert not fixed.cancelled and stopped.cancelled and p == before
    assert all(not result.healed and not result.changed and result.candidate_project is None
               for result in (fixed, stopped))
    return dict(original_unchanged=p == before, correction_locked=fixed.summary_zh,
                cancelled=stopped.cancelled, cancel_summary=stopped.summary_zh)


def desktop():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from weldstudio.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    win.resize(1860, 1220)
    win.show()

    def wait_scan():
        end = perf_counter()+150
        while win.station.busy:
            app.processEvents()
            sleep(.01)
            if perf_counter() > end:
                win.station.cancel()
                raise TimeoutError(win.log_box.toPlainText())
        app.processEvents()

    try:
        p, k, geometry, _ = scenario("optimize_angles")
        p.fixtures.clear()
        p.positioners.clear()
        build_stable_workcell(p, geometry, kin=k, table_preset="table_compact")
        win.set_project(p)
        # Use the normal view toggles to expose the red torch and its contact point.
        win.actions_by_key["show_frames"].setChecked(False)
        win.actions_by_key["show_reach"].setChecked(False)
        win.actions_by_key["scan"].trigger()
        wait_scan()
        station = win.station
        assert station.solved.status == "COLLISION"
        before = len(station.solved.report.conflicts)
        win.resizeDocks([win.left, win.right], [280, 346], Qt.Horizontal)
        win.resizeDocks([win.bottom], [430], Qt.Vertical)
        app.processEvents()
        row = len(station.rows)//2
        item = win.table.item(row, 0)
        win.table.scrollToItem(item, win.table.ScrollHint.PositionAtCenter)
        app.processEvents()
        QTest.mouseClick(win.table.viewport(), Qt.LeftButton, pos=win.table.visualItemRect(item).center())
        index = station.rows[row]
        bar = win.diagnostic_bar
        headline = bar.title.text()
        assert f"#{index:03}" in headline and "焊枪" in headline and win.active()
        assert len(bar.buttons) == 6 and all(b.isEnabled() and b.isVisible() for b in bar.buttons.values())
        view = win.viewport
        view.fit_workcell(station.view.world_points(), (-2.8, -1.65, 1.65))
        view.renderer.ResetCameraClippingRange()
        view.render()
        QTest.qWait(350)
        shot = win.grab()
        assert (shot.width(), shot.height()) == (1860, 1220)
        name = "01_m8a_diagnostic_bar_and_autoheal.png"
        assert shot.save(str(OUT/name))
        bar.buttons["auto_heal"].click()
        assert station.healing
        wait_scan()
        assert station.last_heal and station.last_heal.healed, win.log_box.toPlainText()
        assert fully_clear(station.solved) and station.timeline.solved is station.solved
        assert all(win.table.item(i, 0).text().strip() == "CLEAR" for i in range(win.table.rowCount()))
        return dict(image=name, size=[shot.width(), shot.height()], station=index, station_text=headline,
                    before_conflicts=before, status=station.solved.status, stations=len(station.solved.frames),
                    after_conflicts=len(station.solved.report.conflicts), badge=bar.badge.text(),
                    attempts=[asdict(a) for a in station.last_heal.attempts])
    finally:
        win.modified(False)
        win.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"desktop": desktop()}
    for case in ("optimize_angles", "flip_and_optimize", "add_risers", "recompute_station"):
        report[case] = verify_case(case)
    report["rejections"] = verify_rejections()
    path = OUT/"verify_m8a_diagnostics.json"
    path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf8")
    print(path)


if __name__ == "__main__":
    main()
