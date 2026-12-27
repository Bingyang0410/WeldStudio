"""Exercise the desktop creation dialog, review gate and safe publication on real CAD."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import QEventLoop, QPoint, QTimer, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from weldstudio.agents import load_run
from weldstudio.app.agent_workspace import RunDialog
from weldstudio.app.main_window import MainWindow


SOURCE = Path(r"E:\Welding Software\组立数模汇总\数模汇总\1：3缩小版真实组立件\1-BK3Q.STEP")
OUT = Path(__file__).resolve().parents[1]/"outputs"
VERIFY = OUT/"mvp3_verification"
RUNS = OUT/"agent_runs"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def snapshot(w, label, *, dialog=None):
    QTest.qWait(420)
    assert w.windowHandle().isExposed()
    # A native modal has its own window handle. Render just these two live Qt surfaces,
    # never capture the user's desktop or other applications covering this window.
    image = w.grab()
    if dialog is not None:
        offset = w.mapFromGlobal(dialog.mapToGlobal(QPoint(0, 0)))
        dialog.render(image, offset)
    size = [image.width(), image.height()]
    path = VERIFY/(label+".png")
    assert size == [1860, 1220] and image.save(str(path))
    return dict(name=path.name, size_px=size, sha256=digest(path),
                capture="Qt MainWindow.grab + RunDialog.render" if dialog else "Qt MainWindow.grab")


def until(check, seconds=180):
    if check():
        return
    loop, poll, deadline = QEventLoop(), QTimer(), QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    poll.timeout.connect(lambda: loop.quit() if check() else None)
    poll.start(60)
    deadline.start(seconds*1000)
    loop.exec()
    poll.stop()
    deadline.stop()
    if not check():
        raise TimeoutError("工单未在规定时间内进入预期状态")


def exercise(w, before):
    ui = w.agent_workspace
    ui.base_dir = RUNS
    w.resize(1860, 1220)
    w.show()
    w.move(w.screen().availableGeometry().center()-w.rect().center())
    w.set_agent_mode(True)
    for key in ("show_reach", "show_frames"):
        w.actions_by_key[key].setChecked(False)
    w.raise_()
    w.activateWindow()
    QTest.qWait(300)
    pictures, stages, subevents, errors = [], [], [], []

    def event(e):
        if e["type"] == "stage_preview":
            stages.append(dict(stage=e["stage"], enabled=[a.name for a in e["project"].welds if a.enabled]))
        elif e["type"] == "step_subprogress":
            subevents.append(dict(node=e["agent_id"], **e["substep"]))
        elif e["type"] == "step_finished":
            print(e["agent_id"], e["status"], e["summary"], flush=True)

    def create():
        d = QApplication.activeModalWidget()
        try:
            assert isinstance(d, RunDialog)
            d.station.setCurrentIndex(d.station.findData("zhongke_v1"))
            d.set_cad(SOURCE)
            d.title.setText("船舶组立件 1-BK3Q · 双侧长缝复核")
            assert d.options().execution_mode == "gates" and d.lay.isChecked() and d.detect.isChecked()
            d.raise_()
            d.activateWindow()
            pictures.append(snapshot(w, "01_m12_5_custom_run_dialog", dialog=d))
            d.start.click()
            assert d.submitted, d.error.text()
        except Exception as exc:
            errors.append(exc)
            d.reject()

    ui.event_received.connect(event)
    QTimer.singleShot(200, create)
    ui.full_new.click()
    if errors:
        raise errors[0]
    panel = ui.review
    until(lambda: panel.gate == "weld_review" or ui.worker is None)
    assert panel.gate == "weld_review", w.log_box.toPlainText()
    assert sha256(w.project.parts[0].data).hexdigest() == before
    assert not w.project.welds and len(w.viewport.weld_actors) == 4
    assert ui.run.status == "awaiting_review"
    assert sum(r["end_wrap"] for r in panel.rows) == 2
    panel.table.setCurrentCell(1, 1)
    ui.preview.fit_candidates()
    pictures.append(snapshot(w, "02_m12_5_weld_review_gate"))
    QTest.mouseClick(panel.remove_wraps, Qt.LeftButton)
    ids = panel.decision["enabled_weld_ids"]
    assert [r["name"] for r in panel.rows if r["weld_id"] in ids] == ["W002", "W003"]
    QTest.mouseClick(panel.confirm, Qt.LeftButton)
    until(lambda: ui.worker is None, 300)
    run = ui.run
    assert run and run == load_run(run.run_id, RUNS), w.log_box.toPlainText()
    assert ui.linked and run.summary["plan_status"] == "CLEAR", (run.summary, w.log_box.toPlainText())
    assert run.reviews[0]["enabled_weld_ids"] == ids and run.reviews[0]["after_count"] == 2
    assert ui.progress.value() == 12 and run.profile == "full_12"
    assert run.node("solve").metrics["collision_count"] == 0
    assert run.node("solve").metrics["enabled_ids"] == run.node("sequence").metrics["order"]
    for key in ("laser", "recommend", "thermal"):
        assert set(run.node(key).metrics["by_weld"]) == set(ids)
    assert set(run.node("assign").metrics["assignments"]) == set(ids)
    assert {r.weld_id for r in run.lineage if r.exported_files} == set(ids)
    canvas = ui.charts.canvas
    QTest.mouseClick(canvas, Qt.LeftButton, pos=canvas.tiles[ids[0]].center())
    assert w.station.timeline.frame.phase == "weld"
    v = w.viewport
    v.camera.up = (0., 0., 1.)
    v.fit_workcell(w.station.view.world_points(), (1.6, 3.8, 2.2))
    v.renderer.ResetCameraClippingRange()
    v.render()
    pictures.append(snapshot(w, "03_m12_5_confirmed_clear_matrix"))
    programs = [a.to_dict() for a in run.node("publish").outputs if a.kind == "program"]
    assert {Path(a["path"]).suffix for a in programs} == {".src", ".dat"}
    assert all(a["sha256"] == digest(RUNS/run.run_id/a["path"]) for a in programs)
    return dict(run_id=run.run_id, title=run.title, execution_mode=run.execution_mode,
                workstation=run.workstation_kind, brand=run.target_brand, status=run.status.value,
                summary=run.summary, reviews=run.reviews, planning=run.node("solve").metrics,
                candidates=run.node("identify").metrics["candidates"], stage_previews=stages,
                approved_welds=[dict(name=a.name, range_mm=[0., a.length]) for a in w.project.welds if a.enabled],
                steps={k: dict(name=s.name, status=s.status.value, timing=s.timing.to_dict(),
                               substeps=[u.to_dict() for u in s.substeps]) for k, s in run.steps.items()},
                substep_events=len(subevents), programs=programs, lineage=[r.to_dict() for r in run.lineage],
                screenshots=pictures, safety_disclaimers=run.safety_disclaimers)


def main():
    VERIFY.mkdir(exist_ok=True, parents=True)
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    before = digest(SOURCE)
    try:
        with TemporaryDirectory(dir=VERIFY) as tmp:
            w = MainWindow(llm_config_path=Path(tmp)/"offline.json")
            try:
                report = exercise(w, before)
            finally:
                w.dirty = False
                w.close()
                app.processEvents()
    finally:
        after = digest(SOURCE)
        print("STEP SHA-256", before, after, flush=True)
        assert before == after
    report.update(source=SOURCE.name, sha256_before=before, sha256_after=after)
    (VERIFY/"verify_m12_5_hitl.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(report["run_id"], report["summary"])


if __name__ == "__main__":
    main()
