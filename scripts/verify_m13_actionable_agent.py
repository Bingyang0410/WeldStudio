"""True Qt windows and read-only external geometry. Never copy source STEP files."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from verify_m12_5_hitl import SOURCE, RUNS, VERIFY, digest, snapshot, until
from weldstudio.agents import load_run
from weldstudio.app.main_window import MainWindow


def exercise(w):
    ui, helper = w.agent_workspace, w.copilot
    ui.base_dir = RUNS
    pictures = {}
    w.resize(1860, 1220)
    w.show()
    w.set_agent_mode(True)
    for key in ("show_reach", "show_frames"):
        w.actions_by_key[key].setChecked(False)
    QTest.qWait(250)

    def ask(text):
        helper.input.setText(text)
        QTest.mouseClick(helper.submit, Qt.LeftButton)
        until(lambda: helper.worker is None, 30)
        assert helper.last and helper.last.action_card
        return helper.last.action_card

    helper.entry.click()
    launch = ask(f"用中科 1.0 标准焊接工作站导入 {SOURCE}，新建 12 节点工单导出 KUKA，"
                 "识缝后停下来确认，工单名为1-BK3Q · 双侧长缝复验与包角筛选")
    assert launch.confirm.isEnabled() and not ui.worker, launch.details.text()
    assert launch.plan.actions[0].params["cad_path"] == str(SOURCE)
    launch.confirm.click()
    assert launch.result.ok and ui.worker, launch.result.error
    panel = ui.review
    until(lambda: panel.gate == "weld_review" or not ui.worker)
    assert panel.gate == "weld_review" and len(w.viewport.weld_actors) == 4
    original = [r["name"] for r in panel.rows]
    assert original == ["W001", "W002", "W003", "W004"]
    panel.delete_wraps.click()
    assert len(panel.rows) == len(w.viewport.weld_pick_points) == 2
    panel.undo.click()
    assert len(panel.rows) == len(w.viewport.weld_pick_points) == 4
    staged = ask("禁用 W001")
    assert staged.confirm.isEnabled() and panel.rows[0]["enabled"]
    staged.confirm.click()
    assert staged.result.ok and not panel.rows[0]["enabled"] and staged.undo.isVisible()
    card = ask("把 W002 工作角改为 50 度、行走角改为 10 度")
    assert card.confirm.isEnabled() and panel.rows[1]["work_angle_deg"] == 45.
    helper.scroll_latest()
    pictures["copilot"] = snapshot(w, "02_m13_copilot_action_card")
    card.cancel.click()
    staged.undo.click()
    assert panel.rows[0]["enabled"] and staged.result.ok
    helper.entry.click()
    panel.table.setCurrentCell(1, 1)
    ui.preview.fit_candidates()
    panel.command.setText("删除所有端面包角并继续")
    QTest.mouseClick(panel.parse, Qt.LeftButton)
    card = panel.card
    assert card.confirm.isEnabled() and len(panel.rows) == 4 and len(w.viewport.weld_actors) == 4
    assert all(name in card.details.text() for name in ("W001", "W004"))
    plan = card.plan.to_dict()
    pictures["preview"] = snapshot(w, "01_m13_weld_review_command_preview")
    QTest.mouseClick(card.confirm, Qt.LeftButton)
    assert card.result.ok, card.result.error
    assert len(panel.rows) == len(w.viewport.weld_actors) == 2
    until(lambda: ui.worker is None, 300)
    run = ui.run
    assert run and run == load_run(run.run_id, RUNS) and ui.linked, w.log_box.toPlainText()
    assert run.status == "completed" and run.summary["plan_status"] == "CLEAR"
    assert ui.progress.value() == 12 and run.node("solve").metrics["collision_count"] == 0
    assert run.reviews[0]["deleted_count"] == 2
    assert [r["name"] for r in run.reviews[0]["deleted"]] == ["W001", "W004"]
    names = [x.name for x in w.project.welds]
    assert sorted(names) == ["W002", "W003"]
    ids = {x.id for x in w.project.welds}
    assert ids == {r.weld_id for r in run.lineage} == set(run.node("solve").metrics["enabled_ids"])
    for k in ("laser", "recommend", "thermal"):
        assert set(run.node(k).metrics["by_weld"]) == ids
    assert ids == set(run.node("assign").metrics["assignments"]) == set(run.node("sequence").metrics["order"])
    assert all(s.weld_id in ids | {None} for pg in w.project.programs for s in pg.segments)
    programs = [a.to_dict() for a in run.node("publish").outputs if a.kind == "program"]
    assert {Path(a["path"]).suffix for a in programs} == {".src", ".dat"}
    for item in programs:
        f = RUNS/run.run_id/item["path"]
        assert digest(f) == item["sha256"] and not any(key in f.read_bytes() for key in (b"W001", b"W004"))
    canvas = ui.charts.canvas
    assert len(canvas.tiles) == 2
    QTest.mouseClick(canvas, Qt.LeftButton, pos=canvas.tiles[run.lineage[0].weld_id].center())
    assert w.station.timeline.frame.phase == "weld" and "已删除 2 条" in ui.left.detail.toPlainText()
    v = w.viewport
    v.camera.up = (0., 0., 1.)
    v.fit_workcell(w.station.view.world_points(), (1.6, 3.8, 2.2))
    v.renderer.ResetCameraClippingRange()
    v.render()
    pictures["matrix"] = snapshot(w, "03_m13_deleted_endwraps_clear_matrix")
    return dict(run_id=run.run_id, title=run.title, workstation=run.workstation_kind, brand=run.target_brand,
                launch_receipt=launch.result.receipt_lines, before=original, after=names, mode=helper.config.mode, action_plan=plan,
                copilot_receipt=staged.result.receipt_lines, undo_verified=True, status=run.status.value,
                steps={k: dict(status=s.status.value, timing=s.timing.to_dict()) for k, s in run.steps.items()},
                summary=run.summary, reviews=run.reviews, planning=run.node("solve").metrics,
                welds=[dict(name=a.name, range_mm=[0., a.length]) for a in w.project.welds],
                programs=programs, lineage=[r.to_dict() for r in run.lineage], screenshots=pictures,
                safety_disclaimers=run.safety_disclaimers)


def main():
    VERIFY.mkdir(exist_ok=True, parents=True)
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    before = digest(SOURCE)
    try:
        with TemporaryDirectory(dir=VERIFY) as tmp:
            w = MainWindow(llm_config_path=Path(tmp)/"offline.json")
            try:
                report = exercise(w)
            finally:
                w.dirty = False
                w.close()
                app.processEvents()
    finally:
        after = digest(SOURCE)
        print("STEP SHA-256", before, after, flush=True)
        assert before == after
    report.update(source=SOURCE.name, sha256_before=before, sha256_after=after)
    (VERIFY/"verify_m13_actionable_agent.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(report["run_id"], report["summary"], report["reviews"][0]["summary"])


if __name__ == "__main__":
    main()
