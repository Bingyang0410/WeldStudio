"""Exercise M3 with stock demo data, real Qt controls, worker jobs and saved files."""
import json
import os
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from weldstudio.app.cell_builder import CellBuilderDialog
from weldstudio.app.correction_dialog import CorrectionDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.core.models import WeldError
from weldstudio.core.project_io import load_project, save_project
from weldstudio.correction import manual_correction, sample_cad_point_cloud
from weldstudio.correction.common import matrix
from weldstudio.robot.kinematics import residuals

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"


def wait(job):
    deadline = monotonic()+120
    while job.busy:
        QApplication.processEvents()
        sleep(.01)
        if monotonic() > deadline:
            raise TimeoutError("后台任务超时")


def scan(win, status="CLEAR"):
    win.actions_by_key["scan"].trigger()
    wait(win.station)
    solved = win.station.solved
    assert solved and solved.status == status, win.log_box.toPlainText()
    return dict(status=solved.status, segments=len(solved.program.segments), stations=len(solved.frames),
                codes=solved.report.code_counts, conflicts=len(solved.report.conflicts))


def capture(win, filename):
    win.viewport.render()
    QTest.qWait(250)
    image = win.grab()
    assert (image.width(), image.height()) == (1860, 1220)
    assert image.save(str(OUT/filename))
    return filename


def fresh(win):
    win.modified(False)
    win.demo_robot()
    win.resizeDocks([win.bottom], [292], Qt.Vertical)
    QApplication.processEvents()
    win.viewport.orient()


def roundtrip(win, name):
    dest = OUT/name
    save_project(win.project, dest)
    assert load_project(dest) == win.project
    return dest.name


def weld_pose(win, pass_index=0):
    frames = [f for f in win.station.solved.frames if f.phase == "weld" and f.segment_index == 3+4*pass_index]
    win.station.timeline.seek(frames[len(frames)//2].t_s)


def passes(win):
    fresh(win)
    win.resizeDocks([win.bottom], [258], Qt.Vertical)
    setting = win.project.settings[0]
    win.select("setting", setting)
    win.properties.pass_editor.example.click()
    assert [spec.name for spec in setting.passes] == ["Root", "Fill", "Cap"]
    record = scan(win)
    assert record["segments"] == 13
    win.viewport.orient()
    weld_pose(win, 1)
    record["image"] = capture(win, "01_m3_multipass_editor.png")
    record["package"] = roundtrip(win, "M3PASS.weldproj")
    ls = win.export_robot_program(OUT/"M3PASS.ls").text
    assert ls.count("Arc Start") == ls.count("Arc End") == 3
    record["arc_pairs"] = ls.count("Arc Start")
    record["passes"] = [s.name for s in setting.passes]
    for i, name in enumerate(record["passes"], 1):
        assert f"PASS {i} {name}".upper() in ls.upper()
    for fmt in ("md", "json", "csv"):
        report = win.export_process_report(OUT/("M3PASS."+fmt)).text
        assert all(name in report for name in record["passes"])
    return record


def cell_and_edit(win):
    fresh(win)
    config = CellBuilderDialog(win)
    config.positioners.remove.click()
    config.add_positioner(name="回转工作台", identifier="B1", placement=(0., 0., -40., 0., 0., 0.))
    config.axis_rows[0][2].setValue(-175.)
    config.axis_rows[0][3].setValue(175.)
    config.base_boxes[0].setValue(1.)
    config.tcp_boxes[0].setValue(-13.)
    block = config.add_fixture(name="侧向挡块", size_mm=(30., 30., 30.), placement=(0., -43., 46., 0., 0., 0.))
    config.apply_button.click()
    collision = scan(win, "COLLISION")
    pairs = [d.detail["names"] for f in win.station.solved.frames for d in f.diagnostics
             if d.code == "PE_COLLISION" and "fixture:"+block.id in d.detail["pair"]]
    assert pairs
    config = CellBuilderDialog(win)
    config.fixtures.list.setCurrentRow(2)
    config.fixture_boxes[0].setValue(240.)
    config.apply_button.click()
    assert win.station.solved is None
    cell = dict(collision=collision, fixture_contacts=pairs, moved=scan(win),
                package=roundtrip(win, "M3CELL.weldproj"), base=win.project.robots[0].base_matrix,
                tcp=win.project.cell.tcp_matrix, platform=win.project.positioners[0].id)
    first, second = win.split_selected_weld(120.)
    trimmed = win.trim_selected_weld(10., 10.)
    assert (first.length, second.length, trimmed.length) == (120., 180., 100.)
    edits = dict(split_mm=[first.length, second.length], trimmed_mm=trimmed.length, split_plan=scan(win))
    weld_pose(win)
    edits["image"] = capture(win, "02_m3_cell_builder_and_weld_edit.png")
    try:
        win.join_selected_welds(second)
    except WeldError as exc:
        assert exc.code == "ERR_WELD_EDIT"
        edits["default_gap_rejected"] = True
    else:
        raise AssertionError("10 mm gap must exceed default 5 mm")
    joined = win.join_selected_welds(second, max_gap_mm=10., name="W001")
    assert joined.length == 290.
    assert joined.points[0].xyz == (-140., -5., 0.) and joined.points[-1].xyz == (150., -5., 0.)
    edits.update(joined_mm=joined.length, endpoints=[joined.points[0].xyz, joined.points[-1].xyz],
                 joined_plan=scan(win), package=roundtrip(win, "M3JOIN.weldproj"))
    return cell, edits


def files(points):
    n = len(points)
    ply, pcd, xyz = [OUT/("M3_scan."+ext) for ext in ("ply", "pcd", "xyz")]
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
              "property float x\nproperty float y\nproperty float z\nend_header\n")
    ply.write_bytes(header.encode()+points.astype("<f4").tobytes())
    header = (f"VERSION .7\nFIELDS x y z\nSIZE 8 8 8\nTYPE F F F\nCOUNT 1 1 1\n"
              f"WIDTH {n}\nHEIGHT 1\nPOINTS {n}\nDATA binary\n")
    pcd.write_bytes(header.encode()+points.astype("<f8").tobytes())
    np.savetxt(xyz, points/1000., delimiter=";", header="metres")
    return [(xyz, "m"), (ply, "mm"), (pcd, "mm")]


def clouds(win):
    fresh(win)
    part = win.project.parts[0]
    truth = manual_correction(6., -4., 3., 1.5, -1., 2.).offset_matrix
    points = sample_cad_point_cloud(part, win.geometry[part.id], true_offset_matrix=truth,
                                    n_points=1500, noise_mm=.02, seed=24001)
    results = {}
    for path, unit in files(points):
        dialog = CorrectionDialog(win)
        dialog.load_cloud_file(path, unit)
        dialog.preview_button.click()
        wait(dialog)
        detail = dialog.detail
        assert detail and detail.converged, dialog.metrics.text()
        offset = detail.result.offset_matrix
        mm, rad = residuals(matrix(offset), matrix(truth))
        assert mm < .1 and np.degrees(rad) < .1
        rec = dict(unit=unit, count=len(dialog.cloud), offset=offset, translation_error_mm=mm,
                   rotation_error_deg=float(np.degrees(rad)), converged=detail.converged,
                   rms_mm=detail.rms_mm, inlier_ratio=detail.inlier_ratio, confidence=detail.result.confidence)
        if path.suffix == ".pcd":
            weld_pose(win)
            # Host the live dialog as a child so QWidget.grab captures only our own widgets.
            dialog.setWindowFlags(Qt.Widget)
            dialog.setAutoFillBackground(True)
            dialog.setStyleSheet("CorrectionDialog {background:white; border:1px solid #b3c8da;}")
            win.resizeDocks([win.right], [675], Qt.Horizontal)
            QApplication.processEvents()
            win.viewport.orient()
            dialog.setGeometry(win.right.geometry().adjusted(0, 37, 0, 0))
            dialog.show()
            dialog.raise_()
            rec["image"] = capture(win, "03_m3_icp_external_cloud.png")
        dialog.apply_button.click()
        wait(win.station)
        solved = win.station.solved
        assert solved and solved.correction == detail.result and solved.status == "CLEAR", win.log_box.toPlainText()
        rec.update(status=solved.status, stations=len(solved.frames))
        results[path.name] = rec
    return dict(source="synthetic CAD samples written to external files", truth=truth, noise_mm=.02,
                files=results)


def main():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    app = QApplication.instance() or QApplication([])
    OUT.mkdir(parents=True, exist_ok=True)
    win = MainWindow()
    win.resize(1860, 1220)
    win.move(win.screen().availableGeometry().center()-QPoint(930, 610))
    win.show()
    QTest.qWait(180)
    try:
        data = dict(multipass=passes(win))
        data["cell"], data["edits"] = cell_and_edit(win)
        data["icp"] = clouds(win)
        report = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        (OUT/"verify_m3_ui_closure.json").write_text(report+"\n", encoding="utf-8")
        print(report)
    finally:
        win.modified(False)
        win.close()
        app.processEvents()


if __name__ == "__main__":
    main()
