"""Drive the native controls and save unmodified Qt window captures."""
from pathlib import Path
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow


def capture():
    folder = Path(__file__).resolve().parents[1]/"outputs"/"mvp1_verification"
    folder.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.resize(1680, 1060)
    window.show()

    def save(name):
        app.processEvents()
        window.viewport.render()
        QTest.qWait(350)
        path = folder/name
        if not window.grab().save(str(path)):
            raise RuntimeError(path)
        print(path, window.viewport.size())

    try:
        QTest.qWait(200)
        window.add_part(EXAMPLES/"t_joint_assembly.step")
        window.actions_by_key["detect"].trigger()
        assert len(window.project.welds) == 2
        save("01_mvp1_mainwindow_autowelds.png")
        window.actions_by_key["check"].trigger()
        assert [r.status for r in window.reports.values()] == ["COLLISION", "CLEAR"]
        save("02_mvp1_collision_highlight.png")
        window.properties.fields["work_angle_deg"].setValue(68)
        assert not window.reports
        window.actions_by_key["check"].trigger()
        assert all(r.status == "CLEAR" for r in window.reports.values())
        window.viewport.orient("end")
        window.view_mode.setCurrentIndex(3)
        save("03_mvp1_adjusted_clear.png")
    finally:
        window.modified(False)
        window.close()
        app.processEvents()


if __name__ == "__main__":
    capture()
