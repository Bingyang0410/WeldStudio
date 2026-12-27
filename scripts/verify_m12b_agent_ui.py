"""Exercise the actual embedded console and grab both live application windows."""
from hashlib import sha256
import json
from pathlib import Path

from PySide6.QtCore import QEventLoop, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from verify_m12a_agent_engine import dual, zhongke
from weldstudio.agents import load_run
from weldstudio.app.main_window import MainWindow


OUT = Path(__file__).resolve().parents[1]/"outputs"
VERIFY = OUT/"mvp3_verification"


def capture(win, scene, node, direction, file):
    p, geometry, _ = scene
    win.set_agent_mode(False)
    win.set_project(p, prepared_geometry=geometry)
    win.set_agent_mode(True)
    ui = win.agent_workspace
    ui.base_dir = OUT/"agent_runs"
    for key in ("show_reach", "show_frames"):
        win.actions_by_key[key].setChecked(False)
    loop = QEventLoop()
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    ui.run_finished.connect(loop.quit)
    timer.start(180000)
    ui.start_run({"target_brand": "kuka_krl"})
    loop.exec()
    timer.stop()
    ui.run_finished.disconnect(loop.quit)
    if ui.worker or not ui.linked or ui.run.status != "completed":
        raise RuntimeError("未获得通过全检的轨迹\n"+win.log_box.toPlainText()[-600:])
    run = ui.run
    assert run == load_run(run.run_id, ui.base_dir)
    assert win.project is p and win.station.timeline.solved.status == "CLEAR"
    assert ui.progress.value() == 9
    QTest.mouseClick(ui.topology.cards[node], Qt.LeftButton)
    if node == "08":
        key = run.lineage[0].weld_id
        canvas = ui.charts.canvas
        QTest.mouseClick(canvas, Qt.LeftButton, pos=canvas.tiles[key].center())
        assert win.active().id == canvas.selected_id == key
    QTest.qWait(250)
    v = win.viewport
    v.camera.up = (0., 0., 1.)
    v.fit_workcell(win.station.view.world_points(), direction)
    v.renderer.ResetCameraClippingRange()
    v.render()
    QTest.qWait(500)
    assert win.windowHandle().isExposed()
    picture = win.grab()
    assert (picture.width(), picture.height()) == (1860, 1220)
    dest = VERIFY/file
    if not picture.save(str(dest)):
        raise OSError(dest)
    print(run.run_id, run.workstation_kind, run.summary, dest, flush=True)
    return dict(run_id=run.run_id, workstation=run.workstation_kind, node=node, summary=run.summary,
                plan=run.steps["07"].metrics, status={k: s.status.value for k, s in run.steps.items()},
                timing={k: s.timing.to_dict() for k, s in run.steps.items()},
                exports=[a.to_dict() for a in run.steps["08"].outputs if a.kind in ("report", "program")],
                lineage=[r.to_dict() for r in run.lineage], frame_time_s=win.station.timeline.frame.t_s,
                screenshot=str(dest), size_px=[picture.width(), picture.height()],
                sha256=sha256(dest.read_bytes()).hexdigest(), limitations=run.safety_disclaimers)


def main():
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    VERIFY.mkdir(parents=True, exist_ok=True)
    win = MainWindow()
    try:
        win.resize(1860, 1220)
        win.show()
        QTest.qWait(300)
        results = [
            capture(win, dual(), "08", (1.6, -3.8, 2.1), "01_m12b_agent_console_dual_arm.png"),
            capture(win, zhongke(True), "06", (1.6, 3.8, 2.2), "01b_m12b_agent_console_zhongke_charts.png"),
        ]
        assert [r["summary"]["program_count"] for r in results] == [4, 2]
        report = VERIFY/"verify_m12b_agent_ui.json"
        report.write_text(json.dumps({"cases": results}, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                          encoding="utf-8")
        print(report)
    finally:
        win.dirty = False
        win.close()
        app.processEvents()


if __name__ == "__main__":
    main()
