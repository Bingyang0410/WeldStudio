"""Real Qt/VTK wizard, saved template and complete two-seam F8 verification."""
from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.collision.scene import _fixture_mesh
from weldstudio.core.project_io import load_project, save_project
from weldstudio.robot.layout import SIDES, assess_table_and_parts_reach, bearing_surface, place_robot_relative_to_table
from weldstudio.robot.platforms import ENV_TABLE, ENV_PEDESTAL
from weldstudio.robot.robot_lib import iaii_cas_root

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"
ABB = iaii_cas_root()/"components"/"Robot"/"ABB"/"IRB2600-20_1.65.hecz"
TEE = EXAMPLES/"t_joint_assembly.step"


def capture(widget, filename):
    QApplication.processEvents()
    QTest.qWait(250)
    image = widget.grab()
    assert (image.width(), image.height()) == (1860, 1220), image.size()
    if not image.save(str(OUT/filename)):
        raise OSError(filename)
    print(filename, flush=True)
    return filename


def orientations(project, kin, preset):
    measurements = {}
    for side in SIDES:
        r = place_robot_relative_to_table(project, {}, kin, side=side, table_preset=preset)
        base = np.reshape(r["base_matrix"], (4, 4))
        offset = base[:2, 3]
        error = float(np.linalg.norm(base[:2, 0]+offset/np.linalg.norm(offset)))
        bounds = {f.id: _fixture_mesh(f, project.assets).apply_transform(np.reshape(f.placement, (4, 4))).bounds
                  for f in project.fixtures}
        table, pedestal = bounds[ENV_TABLE], bounds[ENV_PEDESTAL]
        floor_error = float(abs(table[0, 2]-pedestal[0, 2]))
        clearance = float(np.maximum(table[0]-pedestal[1], pedestal[0]-table[1])[:2].max())
        assert error < 1e-12 and floor_error == 0. and clearance > 0.
        measurements[side] = dict(base_xyz_mm=offset.tolist()+[float(base[2, 3])],
                                  heading_error=error, floor_error_mm=floor_error,
                                  pedestal_clearance_mm=clearance, floor_z_mm=r["floor_z"])
    return measurements


def frame(win):
    win.resizeDocks([win.left, win.right], [284, 345], Qt.Horizontal)
    win.resizeDocks([win.bottom], [395 if win.station.solved else 218], Qt.Vertical)
    QApplication.processEvents()
    view = win.viewport
    points = win.station.view.world_points()
    if not win.station.solved:
        points = np.vstack([points, view.reach_actors[0].mapper.dataset.points])
    view.fit_workcell(points, (-3.5, -1.85, 1.8))
    view.renderer.ResetCameraClippingRange()
    view.render()


def verify(win):
    wizard = win.open_workcell_wizard()
    wizard.resize(1860, 1220)
    if ABB.is_file():
        wizard.robot_search.setText("IRB2600-20_1.65")
        idx = wizard.robot_combo.findData(str(ABB))
        if idx < 0:
            raise ValueError("已安装 ABB 未列入向导")
        wizard.robot_combo.setCurrentIndex(idx)
        wizard.table_combo.setCurrentIndex(wizard.table_combo.findData("table_standard"))
    assert wizard.draft, wizard.error.text()
    preset = wizard.spec().table_preset
    layout = wizard.draft[3]
    images = [capture(wizard, "01_m7_workcell_wizard_dialog.png")]
    wizard.create_button.click()
    QApplication.processEvents()
    project, kin = win.project, win.station.kin
    assert not project.parts and not project.welds and not project.programs and kin
    frame(win)
    images.append(capture(win, "02_m7_empty_workcell_frames_and_reach.png"))
    with TemporaryDirectory(dir=OUT) as tmp:
        path = Path(tmp)/"empty.weldproj"
        save_project(project, path)
        restored = load_project(path)
        assert project == restored
        win.set_project(restored, str(path))
        cases = orientations(project, kin, preset)
        assert win.viewport.frame_actors and len(win.viewport.reach_actors) == 4
        win.add_part(TEE)
        part, = win.project.parts
        surface = bearing_surface(win.project)
        alignments = {}
        for action in ("center_on_table", "snap_to_table", "rotate_z"):
            win.properties.fields[action].click()
            lo, hi = win.geometry[part.id].world_mesh(part).bounds
            error = abs(float(lo[2]-surface.top_z))
            xy = float(np.linalg.norm((lo+hi)[:2]/2-surface.center_xy))
            assert error <= 1e-6 and xy <= 1e-6 and part.id in surface.holder_fixture.holds
            alignments[action] = dict(contact_error_mm=error, center_error_mm=xy, matrix=part.matrix)
        np.testing.assert_allclose(np.reshape(part.matrix, (4, 4))[:2, :2], [[0., -1.], [1., 0.]])
        assessment = assess_table_and_parts_reach(win.project, win.geometry, win.station.kin)
        win.actions_by_key["detect"].trigger()
        assert len(win.project.welds) == 2
        start = perf_counter()
        win.actions_by_key["scan"].trigger()
        while win.station.busy:
            QApplication.processEvents()
            sleep(.01)
            if perf_counter()-start > 180:
                win.station.cancel()
                raise TimeoutError(win.log_box.toPlainText())
        elapsed = perf_counter()-start
        solved = win.station.solved
        assert solved, win.log_box.toPlainText()
        print(solved.status, solved.report.code_counts, flush=True)
        assert solved.status == "CLEAR" and all(f.status == "CLEAR" and not f.diagnostics for f in solved.frames)
        assert win.table.rowCount() == 9 and all(win.table.item(i, 0).text().strip() == "CLEAR" for i in range(9))
        win.select("part", part)
        weld = [f for f in solved.frames if f.phase == "weld"]
        win.station.timeline.seek(weld[len(weld)//4].t_s)
        frame(win)
        images.append(capture(win, "03_m7_template_reused_part_snapped_clear.png"))
        return dict(robot=kin.model.name, template_equal=True, template_parts=0, template_welds=0,
                    table=preset, table_dimensions_mm=layout["table_dims_mm"], positions=cases,
                    floor_z_mm=layout["floor_z"], pedestal=layout["pedestal"],
                    bearing_z_mm=surface.top_z, operations=alignments,
                    reach=asdict(assessment["envelope"]), assessment=assessment["parts"][part.id],
                    disclaimer=assessment["disclaimer"], images=images, cad=TEE.name,
                    f8=dict(seams=len(win.project.welds), segments=win.table.rowCount(), status=solved.status,
                            lengths_mm=[w.length for w in win.project.welds],
                            stickout_clearance_mm=win.project.cell.stickout_clearance_mm,
                            work_angle_deg=win.project.cell.work_angle_deg, travel_angle_deg=win.project.cell.travel_angle_deg,
                            stations=len(solved.frames), seconds=elapsed, conflicts=len(solved.report.conflicts),
                            code_counts=solved.report.code_counts, rrt_segments=solved.transitions_rrt))


def main():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    OUT.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    win.resize(1860, 1220)
    win.show()
    try:
        report = verify(win)
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        (OUT/"verify_m7_workcell_wizard.json").write_text(text+"\n", encoding="utf8")
        print(text)
    finally:
        win.modified(False)
        win.close()


if __name__ == "__main__":
    main()
