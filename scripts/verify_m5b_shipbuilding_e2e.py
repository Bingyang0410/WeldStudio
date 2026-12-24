"""Read two authorized production STEP files in memory. Never save a project or CAD copy."""
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from weldstudio.app.main_window import MainWindow
from weldstudio.robot.mount import torch_mount

if __package__:
    from .verify_m2_hecz_workstation import ABB, accuracy, summary
    from .verify_m4_postprocessors import verify_file
else:
    from verify_m2_hecz_workstation import ABB, accuracy, summary
    from verify_m4_postprocessors import verify_file

ROOT = Path(r"E:\Welding Software\组立数模汇总\数模汇总")
OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"
BK, FR = "1-BK3Q.STEP", "9-FR345A.STEP"


def centroid(geometry):
    moment = np.zeros(3)
    volume = 0.
    for solid in geometry.solids:
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, props)
        volume += props.Mass()
        moment += props.Mass()*np.asarray(props.CentreOfMass().Coord())
    assert volume > 0.
    return moment/volume


def prepare(win, path):
    start = perf_counter()
    win.add_part(path)
    loaded = perf_counter()
    part, = win.project.parts
    geo = win.geometry[part.id]
    center = centroid(geo)
    original = geo.world_mesh(part).bounds
    t = perf_counter()
    result = win.center_and_ground_parts()
    grounded = perf_counter()
    lo, hi = geo.world_mesh(part).bounds
    errors = np.r_[(lo[:2]+hi[:2])/2, lo[2]]
    assert np.max(abs(errors)) <= 1e-6
    np.testing.assert_allclose(result.before_bounds, original, atol=1e-6, rtol=0)
    np.testing.assert_allclose(result.after_bounds, [lo, hi], atol=1e-6, rtol=0)
    t6 = perf_counter()
    win.actions_by_key["detect"].trigger()
    elapsed = perf_counter()-t6
    welds = win.project.welds
    lengths = [w.length for w in welds]
    if path.name == BK:
        assert len(welds) == 4 and sum(abs(v-428.156) < .001 for v in lengths) == 2
        selected, = [w for w in welds if w.length > 400 and w.approach_dir[2] > 0]
    else:
        assert len(welds) == 24
        selected, = [w for w in welds if w.length > 1600 and w.approach_dir[1] < 0]
    win.select("weld", selected)
    return dict(file=path.name, import_s=loaded-start, original_centroid_mm=center.tolist(),
                centroid_offset_mm=float(np.linalg.norm(center)), grounding_s=grounded-t,
                grounding=asdict(result), measured_center_xy_min_z_mm=errors.tolist(),
                max_ground_error_mm=float(np.max(abs(errors))), f6=len(welds), f6_s=elapsed,
                weld_lengths_mm=lengths, selected=selected.name, length_mm=selected.length,
                endpoints_mm=[p.xyz for p in (selected.points[0], selected.points[-1])],
                work_angle_deg=selected.work_angle_deg, travel_angle_deg=selected.travel_angle_deg)


def mount_and_scan(win, bk):
    # The mount helper seeds Home from the first root. Keep every other seam and
    # the entire collision geometry, generating a program only for the selected root.
    welds = win.project.welds
    welds.insert(0, welds.pop(welds.index(win.active())))
    base = np.eye(4)
    base[:3, 3] = [100., -1040., 0.] if bk else [900., -800., 1450.]
    if bk:
        base[:2, :2] = [[0., -1.], [1., 0.]]
    else:
        # Elevated base facing the long vertical seam in the XY plane.
        dx, dy = np.subtract(welds[0].points[0].xyz[:2], base[:2, 3])
        x, y = np.array([dx, dy])/np.hypot(dx, dy)
        base[:2, :2] = [[x, -y], [y, x]]
    kin = win.set_workstation_robot_from_hecz(ABB, base_matrix=base)
    project = win.project
    assert win.active().id == welds[0].id and project.cell.tcp_matrix == torch_mount(project.cell)
    assert len(project.welds) == len(welds)
    win.actions_by_key["generate_one"].trigger()
    station = win.station
    assert [s.weld_id for s in station.program.segments if s.phase == "weld"] == [win.active().id]
    start = perf_counter()
    win.actions_by_key["scan"].trigger()
    while station.busy:
        QApplication.processEvents()
        sleep(.01)
        if perf_counter()-start > 300:
            station.cancel()
            raise TimeoutError(win.log_box.toPlainText())
    elapsed = perf_counter()-start
    solved = station.solved
    assert solved and solved.status == "CLEAR", win.log_box.toPlainText()
    assert all(f.status == "CLEAR" and not f.diagnostics for f in solved.frames)
    assert win.table.rowCount() == 5 and all(win.table.item(i, 0).text().strip() == "CLEAR" for i in range(5))
    return dict(**summary(solved), **accuracy(project, solved), elapsed_s=elapsed,
                robot=kin.model.name, component=ABB.name, base=kin.model.base_matrix,
                tcp=project.cell.tcp_matrix, home_deg=kin.model.joint_zeros)


def export_and_verify(win):
    programs, reports = {}, {}
    for plugin, filename in [("abb_rapid", "abb.mod"), ("fanuc_ls", "fanuc.ls"),
                             ("yaskawa_inform", "yaskawa.jbi")]:
        dest = OUT/("M5b_1BK3Q_"+filename)
        result = win.export_robot_program(dest, plugin, program_name="M5B1BK3Q")
        metrics = verify_file(dest, result, win.project, win.station.solved)
        assert metrics["arc_pairs"] == 1 and metrics["max_matrix_err"] <= 1e-6
        programs[dest.name] = metrics
    for fmt in ("md", "json", "csv"):
        dest = OUT/f"M5b_1BK3Q_report.{fmt}"
        result = win.export_process_report(dest)
        assert result.content and result.content == dest.read_bytes()
        if fmt == "json":
            report = json.loads(result.content)
            assert report["source_status"] == "CLEAR" and not report["unsafe"]
            assert report["point_count"] == len(win.station.solved.frames)
            assert len(report["welds"]) == 1 and len(report["segments"]) == 5
        reports[dest.name] = dest.stat().st_size
    return dict(programs=programs, report_bytes=reports)


def capture(win, bk):
    v = win.viewport
    if bk:
        name = "01_m5b_1bk3q_abb_irb2600_clear.png"
        win.resizeDocks([win.bottom], [300], Qt.Vertical)
        frames = [f for f in win.station.solved.frames if f.phase == "weld"]
        win.station.timeline.seek(frames[len(frames)//2].t_s)
        assert win.station.timeline.frame.phase == "weld"
        points = []
        for group in win.station.view.actors.values():
            for actor in group:
                m = actor.user_matrix
                points.append(actor.mapper.dataset.points @ m[:3, :3].T + m[:3, 3])
        direction, up = [-3.2, -1.9, 1.55], [0., 0., 1.]
    else:
        name = "02_m5b_9fr345a_grounded_seams.png"
        win.select("part", win.project.parts[0])
        win.resizeDocks([win.bottom], [210], Qt.Vertical)
        win.tabs.setCurrentWidget(win.log_box)
        points = [data.points for _, data, _ in v.parts.values()]
        direction, up = [1., -.86, .55], [0., 1., -.7]
    QApplication.processEvents()
    direction = np.array(direction)/np.linalg.norm(direction)
    right = np.cross(up, direction)
    right /= np.linalg.norm(right)
    basis = np.column_stack([right, np.cross(direction, right), direction])
    projected = np.vstack(points) @ basis
    center = basis @ ((projected.min(0)+projected.max(0))/2)
    width, height, _ = np.ptp(projected, axis=0)
    v.camera_position = (center+direction*6000, center, up)
    v.camera.parallel_projection = True
    v.camera.parallel_scale = .55*max(height, width*v.height()/v.width())
    v.renderer.ResetCameraClippingRange()
    v.render()
    QTest.qWait(220)
    image = win.grab()
    assert (image.width(), image.height()) == (1860, 1220), image.size()
    if not image.save(str(OUT/name)):
        raise OSError(name)
    return name


def measure(path):
    bk = path.name == BK
    win = MainWindow()
    win.resize(1860, 1220)
    win.show()
    try:
        row = prepare(win, path)
        digest = sha256(win.project.parts[0].data).digest()
        if not bk:
            row["image"] = capture(win, bk)
            win.select("weld", next(w for w in win.project.welds if w.name == row["selected"]))
        row["f8"] = mount_and_scan(win, bk)
        if bk:
            row["image"] = capture(win, bk)
            row.update(export_and_verify(win))
        assert digest == sha256(path.read_bytes()).digest()
        row["source_unchanged"] = True
        print(path.name, row["f6"], row["length_mm"], row["f8"], flush=True)
        return row
    finally:
        win.modified(False)
        win.close()
        QApplication.processEvents()


def main():
    if not ROOT.is_dir() or not ABB.is_file():
        raise SystemExit("未找到授权数模目录或本地 ABB IRB 2600 组件，无法执行实测。")
    files = []
    for name in (BK, FR):
        paths = [p for p in ROOT.rglob(name) if p.is_file() and p.resolve().is_relative_to(ROOT.resolve())]
        if len(paths) != 1:
            raise SystemExit(f"授权目录中应有唯一的 {name}，实际发现 {len(paths)} 份。")
        files.append(paths[0])
    OUT.mkdir(exist_ok=True, parents=True)
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    report = dict(scope="F8 on one selected seam per assembly, default torch, offline simulation only",
                  files=[measure(path) for path in files])
    dest = OUT/"verify_m5b_shipbuilding_e2e.json"
    dest.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
