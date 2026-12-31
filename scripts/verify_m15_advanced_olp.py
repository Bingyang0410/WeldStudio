"""M15 offline acceptance on the repository workcell, no production CAD or controller I/O."""
import json
from pathlib import Path
from time import monotonic, sleep

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from weldstudio import EXAMPLES
from weldstudio.agents.commands import OfflineCommandParser
from weldstudio.app.main_window import MainWindow
from weldstudio.app.correction_dialog import CorrectionDialog
from weldstudio.core.project_io import load_project, save_project
from weldstudio.export import export_program
from weldstudio.sensing import plan_weld_probe, sensing_block
from weldstudio.trajectory.diagnostics import fully_clear
from weldstudio.trajectory.plan import plan_program

OUT = Path(__file__).resolve().parents[1]/"outputs/mvp3_verification/m15_advanced_olp"
BRANDS = ("fanuc_ls", "abb_rapid", "yaskawa_inform", "kuka_krl")


def wait_for(check):
    deadline = monotonic()+45
    while not check():
        if monotonic() > deadline:
            raise RuntimeError("工作站验证等待超时")
        QApplication.processEvents()
        sleep(.01)


def cell():
    return load_project(EXAMPLES/"demo_mvp2_cell.weldproj")


def show(window, project):
    window.set_project(project)
    window.show()
    QTest.qWait(200)
    assert window.windowHandle().isExposed()
    for action in ("show_frames", "show_reach"):
        window.actions_by_key[action].setChecked(False)
    window.actions_by_key["show_paths"].setChecked(True)
    window.resizeDocks([window.left, window.right], [290, 460], Qt.Horizontal)
    window.resizeDocks([window.bottom], [305], Qt.Vertical)
    window.select("weld", project.welds[0])
    window.viewport.fit_workcell(window.station.view.world_points(), (1.6, -4., 2.1))
    window.viewport.renderer.ResetCameraClippingRange()


def command(window, text):
    print("command", text, flush=True)
    session = window.copilot.session
    plan = session.prepare(OfflineCommandParser().parse(text))
    assert not plan.blocked_reasons, plan.blocked_reasons
    result = session.execute(plan)
    assert result.ok, result.error
    wait_for(lambda: not window.teach_pendant.busy)
    return plan.preview_lines


def shot(window, key, data):
    window.viewport.render()
    QTest.qWait(350)
    screen = window.grab()
    assert (screen.width(), screen.height()) == (1860, 1220), screen.size()
    assert screen.save(str(OUT/(key+".png")))
    data.update(image=key+".png", pixels=[screen.width(), screen.height()])
    (OUT/(key+".json")).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    print(key, "OK", flush=True)
    return data


def outputs(key, project, solved, token=None):
    assert fully_clear(solved) and solved.matches_source(project, project.robots[0])
    folder = OUT/key
    folder.mkdir(exist_ok=True)
    results = {}
    for brand in BRANDS:
        result = export_program(brand, project, solved, program_name="WSM15")
        text = "".join(f.text for f in result.files)
        if token:
            assert token in text, (token, brand)
        for f in result.files:
            assert b"\n" not in f.content.replace(b"\r\n", b"")
            (folder/f.filename).write_bytes(f.content)
        results[brand] = dict(files=[f.filename for f in result.files], bytes=sum(len(f.content) for f in result.files),
                              sensing=text.count("SENSE_POINT"), coord=text.count("COORD_POINT"),
                              sample=next((s.strip() for s in text.splitlines() if token and token in s), None))
    return dict(status=solved.status, frames=len(solved.frames), duration_s=solved.duration_s,
                checked=solved.planning_details["checked_frames"], brands=results)


def plan(win, **kwargs):
    p = win.project
    return plan_program(p, p.robots[0], win.station.kin, p.welds, program=p.programs[0], **kwargs)


def weave(win):
    p = cell()
    p.welds[0].points[1].xyz = (-110., -5., 0.)
    show(win, p)
    preview = command(win, "weave W001 1 on 0.3 1.5 0.2 zigzag")
    native, sampled = plan(win), plan(win, weave_strategy="sampled")
    data = dict(command=preview, native=outputs("native", p, native, "shape zigzag"),
                sampled=outputs("sampled", p, sampled, "SOFTWARE WEAVE"),
                holds=sum(f.dwell_s > 0 for f in sampled.frames))
    # Inspect a larger envelope separately from release. It must fail F8.
    command(win, "weave W001 1 on 4 1.5 0.2 zigzag")
    blocked = plan(win, weave_strategy="sampled")
    assert blocked.status == "COLLISION"
    data.update(preview_amplitude_mm=4, blocked=blocked.report.code_counts)
    win.station.show_result(blocked)
    win.select("setting", next(s for s in p.settings if s.name == p.welds[0].settings["weld_process"]))
    table = win.properties.pass_editor.table
    table.horizontalScrollBar().setValue(table.horizontalScrollBar().maximum())
    win.viewport.camera_position = [(200, -700, 520), (0, 0, 0), (0, 0, 1)]
    win.viewport.focus_weld(p.welds[0])
    win.viewport.camera.parallel_scale *= 1.35
    data["actors"] = len(win.viewport.weave_actors)
    assert data["actors"] >= 2
    return shot(win, "01_m15a_weave", data)


def sense(win):
    p = cell()
    # Use one project and one seam from metrology through the UI-triggered F8.
    w = p.welds[0]
    w.points[1].xyz = (-120., -5., 0.)
    w.sensing = sensing_block(plan_weld_probe(w, count=3))
    show(win, p)
    win.actions_by_key["show_robot"].setChecked(False)
    dialog = CorrectionDialog(win)
    dialog.setWindowFlags(Qt.Widget)
    dialog.setAutoFillBackground(True)
    dialog.setStyleSheet("QDialog { background: #f8fbff; border: 2px solid #6089ad; }")
    dialog.tabs.setCurrentIndex(1)
    dialog.resize(570, 485)
    dialog.move(win.width()-585, 148)
    dialog.show()
    dialog.raise_()
    probe = dialog.plan_sensing()
    dialog.solve_sensing()
    wait_for(lambda: not dialog.busy)
    result = dialog.sense_result
    assert result and result.detail.rms_mm < .3, dialog.sense_info.text()
    win.viewport.camera_position = [(-560, -720, 360), (-65, 5, 20), (0, 0, 1)]
    win.viewport.camera.parallel_scale = 146
    win.viewport.renderer.ResetCameraClippingRange()
    data = dict(rms_mm=result.detail.rms_mm, hits=result.detail.hit_count, count=len(result.measurements),
                confidence=result.correction.confidence, offset=result.correction.offset_matrix,
                measured_targets=len(probe.contact_points), rank=result.detail.rank)
    shot(win, "02_m15b_sensing", data)
    win.actions_by_key["show_robot"].setChecked(True)
    dialog.apply_sense.click()
    wait_for(lambda: not win.station.busy)
    solved = win.station.solved
    assert solved and win.correction and win.correction == result.correction, win.summary.text()
    data.update(outputs("sensing", p, solved, "SENSE WELD"))
    assert all(row["sensing"] == 3 for row in data["brands"].values())
    data.update(exported_search_targets=len(w.sensing["points"]), applied_by="CorrectionDialog → F8")
    (OUT/"02_m15b_sensing.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    return data


def teach(win):
    p = cell()
    show(win, p)
    win.right.hide()
    pendant = win.teach_pendant
    print("opening pendant", flush=True)
    pendant.show()
    QTest.qWait(150)
    wait_for(lambda: not pendant.busy)
    assert pendant.checked, pendant.state_label.text()
    pendant.frame.setCurrentIndex(1)
    data = dict(jog=command(win, "jog robot tcp 10"), record=command(win, "record home robot"))
    assert p.programs[0].home_joints == pendant.current_joints
    command(win, "jog robot J1 2")
    command(win, "record point Via01")
    assert p.programs[0].segments[1].joints == pendant.current_joints
    save_project(p, OUT/"teach.weldproj")
    assert load_project(OUT/"teach.weldproj").programs == p.programs
    verified = plan(win)
    data.update(pendant=pendant.pendant_state(), verified=outputs("teach", p, verified))
    shot(win, "03_m15c_pendant", data)
    pendant.hide()
    win.right.show()
    return data


def coordination(win):
    p = cell()
    show(win, p)
    preview = command(win, "coord W001 A1 0 45 scurve 0.8")
    solved = plan(win)
    data = outputs("coord", p, solved, "SOFTWARE COORDINATION")
    frames = [f for f in solved.frames if f.phase == "weld"]
    xyz = [f.tcp_matrix[:3, 3] for f in frames]
    angles = [f.positioner_joints["A1"][0] for f in frames]
    data.update(command=preview, weld_samples=len(frames), start=angles[0], end=angles[-1],
                max_tcp_mm=float(np.linalg.norm(np.diff(xyz, axis=0), axis=1).max()),
                max_angle_deg=float(np.abs(np.diff(angles)).max()))
    assert data["max_tcp_mm"] <= 2 and data["max_angle_deg"] <= 1
    assert all(row["coord"] == len(frames) for row in data["brands"].values())
    win.select("weld", p.welds[0])
    win.station.show_result(solved)
    win.station.timeline.seek(frames[len(frames)*3//4].t_s)
    win.viewport.fit_workcell(win.station.view.world_points(), (1.6, -4., 2.1))
    return shot(win, "04_m15d_coordination", data)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    app = QApplication.instance() or QApplication([])
    win = MainWindow(llm_config_path=OUT/"offline.json")
    win.resize(1860, 1220)
    report = dict(source="examples/demo_mvp2_cell.weldproj",
                  scope="离线仿真，不替代控制器验证、实机标定和安全验收")
    try:
        for phase in (weave, sense, teach, coordination):
            print("starting", phase.__name__, flush=True)
            report[phase.__name__] = phase(win)
        (OUT/"verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    finally:
        win.modified(False)
        win.close()
        app.processEvents()


if __name__ == "__main__":
    main()
