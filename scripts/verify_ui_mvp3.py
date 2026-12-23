"""Drive real Qt/VTK widgets and capture the main window at native pixel size."""
import os
from pathlib import Path
from time import monotonic, sleep

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from weldstudio import EXAMPLES
from weldstudio.app.correction_dialog import CorrectionDialog
from weldstudio.app.main_window import MainWindow

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"


def capture():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.resize(1860, 1220)
    win.show()
    OUT.mkdir(parents=True, exist_ok=True)
    station = win.station

    def wait_for(condition):
        deadline = monotonic()+60
        while not condition():
            app.processEvents()
            sleep(.012)
            if monotonic() > deadline:
                raise RuntimeError(win.log_box.toPlainText())

    def save(name):
        app.processEvents()
        win.viewport.render()
        QTest.qWait(180)
        image = win.grab()
        if (image.width(), image.height()) != (1860, 1220):
            raise RuntimeError(f"Unexpected window size {image.size()}")
        if not image.save(str(OUT/name)):
            raise OSError(name)
        print(name, image.size())

    def inspect_weld():
        solved = station.solved
        assert solved and solved.status == "CLEAR", win.log_box.toPlainText()
        frames = [f for f in solved.frames if f.phase == "weld"]
        station.timeline.seek(frames[len(frames)//2].t_s)

    try:
        win.import_xcaf_assembly(EXAMPLES/"pipe_plate_assembly.step")
        win.actions_by_key["show_torch"].trigger()
        win.actions_by_key["advanced"].trigger()
        assert len(win.project.welds) == 1 and len(win.project.parts) == 2
        win.viewport.orient()
        save("01_mvp3_pipe_plate_curved_seam.png")

        win.modified(False)
        win.demo_robot()
        win.actions_by_key["show_torch"].trigger()
        win.properties.fields["work_angle_deg"].setValue(45.)
        wait_for(lambda: station.solved is not None)
        assert station.solved.status == "COLLISION"
        win.actions_by_key["optimize"].trigger()
        wait_for(lambda: not station.busy)
        assert station.last_optimization.feasible
        inspect_weld()
        win.resizeDocks([win.bottom], [300], Qt.Vertical)
        save("02_mvp3_angle_opt_and_rrt_clear.png")

        win.modified(False)
        win.demo_robot()
        dialog = CorrectionDialog(win)
        dialog.show()
        dialog.mode.setCurrentIndex(dialog.mode.findData("icp"))
        for box, value in zip(dialog.inputs, [8., -6., 4., 2.5, -3., 5.]):
            box.setValue(value)
        dialog.preview_button.click()
        wait_for(lambda: not dialog.busy)
        assert dialog.preview_result and dialog.detail.converged, dialog.metrics.text()
        dialog.apply_button.click()
        wait_for(lambda: not station.busy)
        inspect_weld()
        assert station.solved.correction.method == "icp"
        win.export_robot_program(OUT/"ICP3D.ls")
        win.export_process_report(OUT/"ICP3D.md")
        win.resizeDocks([win.bottom], [322], Qt.Vertical)
        app.processEvents()
        win.properties.verticalScrollBar().setValue(win.properties.verticalScrollBar().maximum())
        save("03_mvp3_correction_and_export.png")
    finally:
        win.modified(False)
        win.close()
        app.processEvents()


if __name__ == "__main__":
    capture()
