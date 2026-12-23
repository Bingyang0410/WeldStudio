"""Measure the archived rigs independently against static CAD and capture Qt playback."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from weldstudio.cad.hecz import read_kinematics, read_mesh
from weldstudio.core.models import WeldError
from weldstudio.robot.hecz_kin import build_robot_kin
from weldstudio.robot.kinematics import fk, link_transforms, residuals, solve_ik
from weldstudio.robot.robot_lib import default_layout_assets, iaii_cas_root
from weldstudio.trajectory.hecz_demo import generate_demo
from weldstudio.trajectory.playback import evaluate_timeline

ROOT = iaii_cas_root()
ROBOTS = ROOT/"components"/"Robot"
ABB = ROBOTS/"ABB/IRB2600-20_1.65.hecz"
FANUC = ROBOTS/"Fanuc/ARCMate120iD_M-20iD12L.hemz"
KUKA = ROBOTS/"KUKA/KR100-2_HA.hecz"
BAD = ROBOTS/"KUKA/KR120_R3500_press.hecz"
OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"


def measure(path):
    start = perf_counter()
    row = dict(path=path.relative_to(ROOT).as_posix())
    try:
        info = read_kinematics(path)
        if info is None:
            row.update(status="static")
            return row
        kin = build_robot_kin(info)
        frames = link_transforms(kin, info.joint_values)
        static = read_mesh(path)
        worst = 0.
        count = 0
        for group in info.link_meshes:
            transform = frames[group.link]
            v = group.mesh.vertices @ transform[:3, :3].T + transform[:3, 3]
            assert count == group.first_vertex
            errors = np.linalg.norm(v-static.vertices[count:count+len(v)], axis=1)
            assert np.isfinite(errors).all()
            worst = max(worst, float(errors.max()))
            count += len(v)
        row.update(robot_type=info.robot_type, dof=kin.dof, frame_chain=len(info.frame_chain),
                   warnings=info.warnings, auxiliary_joints=info.auxiliary_joints,
                   joints=[dict(name=j.name, kind=j.kind, axis=j.axis.tolist(), lower=j.lower,
                                upper=j.upper, value=j.joint_value, max_velocity=j.max_velocity)
                           for j in info.joints],
                   reset=info.reset_joints, mesh_groups=len(info.link_meshes), vertices=count,
                   flange_mm=frames["tool_flange"][:3, 3].tolist(), max_error_mm=worst)
        assert count == len(static.vertices) and worst < 1e-5
        if path in (ABB, FANUC, KUKA):
            q = np.array(info.joint_values) + [12., 7., -9., 14., 20., -10.]
            target = fk(kin, q)
            seed = q + [2., -3., 3., -2., 4., -5.]
            solution = solve_ik(kin, target, seeds_deg=[seed], retry=False).solution
            assert solution and solution.within_limits
            mm, rad = residuals(fk(kin, solution.q_deg), target)
            row.update(ik_error_mm=mm, ik_error_rad=rad, ik_seed=seed.tolist(), ik_q=solution.q_deg)
            assert mm < .1 and rad < .001 and kin.dof == 6
        if path == ABB:
            assert info.robot_type == "Six456Cross"
            assert [(j.lower, j.upper) for j in info.joints] == [
                (-180, 180), (-95, 155), (-180, 75), (-400, 400), (-120, 120), (-400, 400)]
        row.update(status="OK", previews={})
        for mode in ("joint", "ik"):
            try:
                demo = generate_demo(kin, info, np.eye(4), info.joint_values, mode)
                poses = np.asarray([f.joints_deg for f in demo.frames])
                times = np.array([f.t_s for f in demo.frames])
                speeds = np.abs(np.diff(poses, axis=0))/np.diff(times)[:, None]
                assert np.all(poses >= [j.lower for j in info.active])
                assert np.all(poses <= [j.upper for j in info.active])
                assert np.all(speeds <= np.array([j.max_velocity for j in info.active])+1e-7)
                frame = evaluate_timeline(demo, .41*demo.duration_s)
                assert np.isfinite(frame.tcp_matrix).all() and demo.status == "NOT_CHECKED"
                row["previews"][mode] = dict(frames=len(times), duration_s=demo.duration_s,
                                              peak_speeds=speeds.max(0).tolist())
            except (WeldError, AssertionError, ValueError) as exc:
                row["previews"][mode] = dict(error=repr(exc))
                print(path.name, mode, repr(exc), flush=True)
    except WeldError as exc:
        row.update(status=exc.code, detail=exc.detail)
    except Exception as exc:  # Record unexpected failures, then fail the batch.
        row.update(status="ERROR", detail=repr(exc))
    finally:
        row.update(duration_s=round(perf_counter()-start, 5))
    return row


def batch():
    paths = sorted(p for p in ROBOTS.rglob("*") if p.suffix.lower() in {".hecz", ".hemz"})
    rows = []
    for path in paths:
        row = measure(path)
        rows.append(row)
        if row["status"] != "OK":
            print(row, flush=True)
    flip = measure(ROOT/"components/Machine/FlipTable.hecz")
    layout = measure(default_layout_assets()["archive"])
    valid = [r for r in rows if r["status"] == "OK"]
    failed = [r["path"] for r in rows if r["status"] != "OK"]
    previews = {mode: sum("frames" in r["previews"][mode] for r in valid) for mode in ("joint", "ik")}
    summary = dict(total=len(rows), assembled=len(valid), previews_ok=previews,
                   dof=Counter(r["dof"] for r in valid),
                   robot_types=Counter(r["robot_type"] for r in valid),
                   max_error_mm=max((r["max_error_mm"] for r in valid), default=None),
                   missing_frame_chain=sum(not r["frame_chain"] for r in valid),
                   auxiliary=sum(bool(r["auxiliary_joints"]) for r in valid),
                   zero_velocity=sum(any(j["max_velocity"] == 0 for j in r["joints"]) for r in valid),
                   warnings=sum(bool(r["warnings"]) for r in valid), failed=failed,
                   duration_s=round(sum(r["duration_s"] for r in rows), 4))
    print(summary, flush=True)
    result = dict(summary=summary, robots=rows, flip_table=flip, default_layout=layout)
    (OUT/"verify_hecz_kinematics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    assert len(valid) == 162 and failed == [BAD.relative_to(ROOT).as_posix()]
    assert set(previews.values()) == {162}
    assert rows[paths.index(BAD)]["status"] == "ERR_PACKAGE"
    assert flip["status"] == "static" and layout["status"] == "OK"


def capture():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from weldstudio.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    win = MainWindow()

    def save(filename):
        win.viewport.render()
        app.processEvents()
        image = win.grab()
        assert (image.width(), image.height()) == (1860, 1220) and image.save(str(OUT/filename))
        print(filename, image.size(), flush=True)

    try:
        win.resize(1860, 1220)
        win.show()
        win.resizeDocks([win.left, win.right], [264, 346], Qt.Horizontal)
        win.resizeDocks([win.bottom], [214], Qt.Vertical)
        app.processEvents()
        win.add_part(ABB)
        preview = win.hecz_preview
        app.processEvents()
        win.viewport.orient()
        q = [-18, 24, -12, 32, 34, -28]
        for value, slider in zip(q, preview.panel.sliders):
            slider.setValue(value*100)
        assert np.allclose(q, preview.q)
        QTest.qWait(200)
        save("01_hecz_robot_posed_sliders.png")
        preview.panel.reset.click()
        solved = win.generate_hecz_demo("ik")
        win.seek_hecz_demo(solved.duration_s*.41)
        timeline = win.timeline_panel.timeline
        timeline.play()
        QTest.qWait(170)
        assert timeline.timer.isActive() and preview.path and timeline.frame.t_s > solved.duration_s*.41
        save("02_hecz_robot_trajectory_playback.png")
        timeline.stop()
    finally:
        win.modified(False)
        win.close()
        app.processEvents()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--screens-only", action="store_true")
    mode.add_argument("--batch-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.screens_only:
        batch()
    if not args.batch_only:
        capture()
