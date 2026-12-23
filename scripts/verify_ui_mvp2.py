"""Drive the actual Qt controls, including a table click, and grab native windows."""
from pathlib import Path
from time import monotonic, sleep

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QAbstractItemView

from weldstudio.app.main_window import MainWindow
from weldstudio.core.models import PE_COLLISION, PE_JOINT_LIMIT

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp2_verification"


def capture():
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.resize(1860, 1220)
    win.show()
    OUT.mkdir(parents=True, exist_ok=True)
    station = win.station
    timeline = station.timeline

    def wait_for(test, timeout=12.):
        deadline = monotonic()+timeout
        while not test():
            app.processEvents()
            sleep(.012)
            if monotonic() > deadline:
                raise RuntimeError(win.log_box.toPlainText())

    def save(name):
        win.viewport.render()
        app.processEvents()
        QTest.qWait(120)
        image = win.grab()
        if not image.save(str(OUT/name)):
            raise OSError(name)
        print(name, image.width(), image.height())

    try:
        win.actions_by_key["demo_robot"].trigger()
        assert station.kin and len(station.program.segments) == 5
        save("01_mvp2_robot_cell_assembly.png")
        win.actions_by_key["generate"].trigger()
        win.actions_by_key["scan"].trigger()
        wait_for(lambda: not station.busy)
        assert station.solved.status == "CLEAR"
        win.timeline_panel.slider.setValue(40000)
        win.timeline_panel.play.click()
        wait_for(lambda: timeline.frame.t_s > 10.55)
        assert timeline.timer.isActive() and timeline.frame.phase == "weld"
        save("02_mvp2_timeline_playback.png")
        win.timeline_panel.pause.click()
        win.properties.fields["work_angle_deg"].setValue(45.)
        win.properties.fields["j2_lower"].setValue(-45.)
        wait_for(lambda: station.solved is not None)
        report = station.solved.report
        sample = next(s for s in report.samples if PE_JOINT_LIMIT in s.codes and
                      s.codes.count(PE_COLLISION) >= 5)
        row = next(i for i, idx in enumerate(station.rows)
                   if idx == sample.index and win.table.item(i, 0).text().strip() == PE_COLLISION)
        item = win.table.item(row, 0)
        win.resizeDocks([win.bottom], [374], Qt.Vertical)
        app.processEvents()
        win.table.scrollToItem(item, QAbstractItemView.PositionAtCenter)
        app.processEvents()
        QTest.mouseClick(win.table.viewport(), Qt.LeftButton, pos=win.table.visualItemRect(item).center())
        assert timeline.frame.index == sample.index and timeline.frame.status == "COLLISION"
        save("03_mvp2_pe_diagnostics.png")
    finally:
        win.modified(False)
        win.close()
        app.processEvents()


if __name__ == "__main__":
    capture()
