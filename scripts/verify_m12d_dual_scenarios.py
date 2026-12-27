"""Real desktop 12-node verification. Read external CAD only in memory, verify all source hashes."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from verify_m12a_agent_engine import beam
from verify_m12c_copilot import wait_for
from weldstudio import EXAMPLES
from weldstudio.agents import load_run, run_workflow
from weldstudio.agents.llm import LLMConfig
from weldstudio.app.main_window import MainWindow
from weldstudio.cad.importer import import_part
from weldstudio.core.models import Project, WeldPoint, uid
from weldstudio.core.project_io import load_project
from weldstudio.core.standard_scenes import build_standard_scene
from weldstudio.robot import load_robot
from weldstudio.robot.layout import auto_lay_flat_on_table, place_dual_gantry_workcell
from weldstudio.robot.mount import torch_mount
from weldstudio.welds.detector import detect_fillets


OUT = Path(__file__).resolve().parents[1]/"outputs"
VERIFY = OUT/"mvp3_verification"
RUNS = OUT/"agent_runs"
SOURCE = Path(r"E:\Welding Software\组立数模汇总\数模汇总\1：3缩小版真实组立件")


def ship(key, scene, selected):
    path = SOURCE/(key+".STEP")
    before = sha256(path.read_bytes()).hexdigest()
    try:
        part, geo = import_part(path)
        assert sha256(part.data).hexdigest() == before
        project, geometry = Project(parts=[part]), {part.id: geo}
        auto_lay_flat_on_table(project, geometry)
        project.welds = detect_fillets(geo, part)
        cell = build_standard_scene(scene, project, geometry, robot_source="zhongke_kr70_r2100")
        p = cell["project"]
        for w in p.welds:
            w.enabled = w.name == selected
        assert sum(w.enabled for w in p.welds) == 1
        return p, geometry
    finally:
        assert before == sha256(path.read_bytes()).hexdigest()


def dual_beam(*, conflict=False):
    p, g = beam(2600., 80., 8., (-850., 850.), -1., 70.)
    offset = 150. if conflict else 80.
    for weld, mid in zip(p.welds, (-850., 850.)):
        weld.points = [WeldPoint((mid+x, -4., 80.), (1., 0., 0.)) for x in (-offset, offset)]
    template = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    arm, = template.robots
    p.robots, p.assets = [arm, replace(arm, id=uid())], template.assets
    p.cell.stickout_clearance_mm = 28.
    p.cell.tcp_matrix = torch_mount(p.cell)
    chains = [load_robot(r, p.assets) for r in p.robots]
    place_dual_gantry_workcell(p, g, chains, table_preset="table_adaptive", gantry_lateral_mm=-264. if conflict else -280.)
    return p, g


def source_hashes():
    return {f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(SOURCE.glob("*.STEP"))}


def audit(run, *, blocked=False):
    assert run.profile == "full_12" and len(run.steps) == 12
    assert run == load_run(run.run_id, RUNS)
    steps = run.steps
    assert steps["03"].status == "skipped"
    assert all(steps[k].status == "completed" and "离线" in steps[k].metrics["disclaimer"]
               for k in ("02", "05", "09"))
    a, b = steps["07"].metrics, steps["08"].metrics
    assert a["merged"] and b["merged"] and a["merge_thread"] == b["merge_thread"]
    assert a["worker_thread"] != b["worker_thread"] and run.summary["post_barrier_overlap_ms"] > 0
    assert steps["05"].metrics["reconstructed"] == len(b["by_weld"])
    thermal = steps["09"].metrics["by_weld"]
    assert thermal.keys() == b["by_weld"].keys()
    for value in thermal.values():
        for spec in value["passes"]:
            expected = .8*spec["voltage_v"]*spec["current_a"]/(1000*spec["speed_mm_s"])
            assert abs(spec["heat_input_kj_mm"]-expected) < 1e-12
    plan = steps["10"].metrics
    programs = [item for item in steps["11"].outputs if item.kind == "program"]
    folder = RUNS/run.run_id
    if blocked:
        assert steps["10"].status == "failed" and steps["11"].status == "blocked"
        assert plan["code_counts"]["PE_COLLISION"] > 0 and not programs and not steps["11"].outputs
        assert not any(p.suffix != ".json" for p in (folder/"artifacts").iterdir())
        assert all(row.verdict == "异常" and not row.exported_files for row in run.lineage)
    else:
        assert run.status == "completed" and plan["plan_status"] == "CLEAR" and not plan["collision_count"]
        assert len(programs) == (4 if run.workstation_kind == "dual_gantry_inverted" else 2)
        assert {p.path for p in programs} == {f for row in run.lineage for f in row.exported_files}
        for ref in programs:
            assert sha256((folder/ref.path).read_bytes()).hexdigest() == ref.sha256
        for row in run.lineage:
            if row.weld_id in thermal:
                assert row.groove_angle_deg is not None and row.penetration_mm > 0
                assert {Path(s).suffix for s in row.exported_files} == {".src", ".dat"}
                assert row.verdict == "复检"
            else:
                assert not row.exported_files
    print(run.workstation_kind, run.run_id, run.summary, flush=True)
    return dict(run_id=run.run_id, workstation_kind=run.workstation_kind, profile=run.profile,
                target_brand=run.target_brand, status=run.status.value, summary=run.summary,
                steps={k: dict(name=s.name, timing=s.timing.to_dict(), status=s.status.value,
                               summary=s.summary, warnings=s.warnings, error=s.error) for k, s in steps.items()},
                parts=steps["01"].metrics, coarse_scan=steps["02"].metrics, semantics=steps["04"].metrics,
                laser_ransac=steps["05"].metrics, assignment=a, processes=b, thermal=steps["09"].metrics,
                planning=plan, programs=[a.to_dict() for a in programs],
                lineage=[w.to_dict() for w in run.lineage], safety_disclaimers=run.safety_disclaimers)


def grab(w, code, direction, name):
    ui, panel = w.agent_workspace, w.copilot
    QTest.mouseClick(ui.topology.cards[code], Qt.LeftButton)
    assert ui.code == code
    if code == "05":
        assert ui.charts.weld_combo.count() > 0
    if code == "11":
        canvas = ui.charts.canvas
        key = ui.run.lineage[0].weld_id
        QTest.mouseClick(canvas, Qt.LeftButton, pos=canvas.tiles[key].center())
        assert w.active().id == key
    if code == "09":
        panel.entry.click()
        wait_for(panel.replied, lambda: panel.ask("请汇总 12 节点工单的坡口重建、热输入和熔深校核结果"))
        assert "RANSAC" in panel.last.content.text() and "热输入告警" in panel.last.content.text()
        panel.last.toggle.click()
    QTest.qWait(300)
    v = w.viewport
    v.camera.up = (0., 0., 1.)
    v.fit_workcell(w.station.view.world_points(), direction)
    v.renderer.ResetCameraClippingRange()
    v.render()
    QTest.qWait(500)
    assert w.windowHandle().isExposed() and not ui.flow.horizontalScrollBar().maximum()
    pix = w.grab()
    size = [pix.width(), pix.height()]
    assert size == [1860, 1220]
    dest = VERIFY/name
    if not pix.save(str(dest)):
        raise OSError(dest)
    data = dict(file=str(dest), size_px=size, node=code, run_id=ui.run.run_id,
                sha256=sha256(dest.read_bytes()).hexdigest(), frame_s=w.station.timeline.frame.t_s)
    if code == "09":
        data["copilot"] = dict(mode=panel.config.mode, context=panel.context())
        panel.entry.click()
    return data


def execute(w, scene, source, scope):
    p, g = scene
    ui = w.agent_workspace
    w.set_agent_mode(False)
    w.set_project(p, prepared_geometry=g)
    w.set_agent_mode(True)
    for key in ("show_reach", "show_frames"):
        w.actions_by_key[key].setChecked(False)
    options = dict(profile="full_12", target_brand="kuka_krl", setup_mode="keep")
    wait_for(ui.run_finished, lambda: ui.start_run(options), 240000)
    assert ui.linked and w.station.timeline.solved.status == "CLEAR"
    assert ui.progress.value() == 12 and "12/12" in ui.progress_label.text()
    case = audit(ui.run)
    case.update(source=source, scope=scope, enabled_welds=[
        dict(name=w.name, length_mm=w.length, range_mm=[0., w.length], endpoints_mm=[w.points[0].xyz, w.points[-1].xyz])
        for w in p.welds if w.enabled])
    return case


def main():
    VERIFY.mkdir(parents=True, exist_ok=True)
    before = source_hashes()
    assert {"1-BK3Q.STEP", "3-FR33.STEP"} <= before.keys()
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    scenes, pictures = [], []
    try:
        with TemporaryDirectory(dir=VERIFY) as tmp:
            w = MainWindow(llm_config_path=Path(tmp)/"user.json")
            try:
                w.agent_workspace.base_dir = RUNS
                w.copilot.configure(LLMConfig())
                w.resize(1860, 1220)
                w.show()
                QTest.qWait(250)
                scenes.append(execute(w, ship("1-BK3Q", "zhongke_v1", "W002"), "1-BK3Q.STEP",
                                      "标准台，完整实体，启用代表缝 W002 全长。其余焊缝不在规划范围。"))
                pictures.append(grab(w, "05", (1.6, 3.8, 2.2), "03_m12d_zhongke_12nodes_ransac.png"))
                scenes.append(execute(w, ship("3-FR33", "zhongke_v1_large", "W003"), "3-FR33.STEP",
                                      "大型地轨，完整实体，启用代表缝 W003 全长。其余焊缝不在规划范围。"))
                pictures.append(grab(w, "09", (1.6, 3.8, 2.2), "03c_m12d_thermal_and_copilot.png"))
                scenes.append(execute(w, dual_beam(), "合成对称 T 型加筋梁",
                                      "梁长 2600 mm，双臂倒挂龙门，横向安装 -280 mm，中心 ±850 mm，各验证 160 mm。"))
                pictures.append(grab(w, "11", (1.6, -3.8, 2.1), "03b_m12d_dual_arm_12nodes_matrix.png"))
            finally:
                w.dirty = False
                w.close()
                app.processEvents()
        diagnostics = []
        result = run_workflow(*dual_beam(conflict=True), profile="full_12", options={"target_brand": "kuka_krl"},
                              base_dir=RUNS, on_workspace=lambda p, solved: diagnostics.append(solved))
        negative = audit(result, blocked=True)
        negative.update(scope="同长合成对称梁，横向安装 -264 mm，两条各 300 mm，碰撞阻断，不生成程序。",
                        contacts=sorted({hit for a in diagnostics[0].arm_trajectories.values()
                                         for sample in a.report.samples for hit in sample.hits}))
    finally:
        after = source_hashes()
        assert before == after, "STEP 源文件校验不一致"
    report = dict(source_dir=str(SOURCE), sha256_before=before, sha256_after=after,
                  loaded_files=["1-BK3Q.STEP", "3-FR33.STEP"], runs=scenes, negative=negative, screenshots=pictures,
                  boundary="离线仿真 / 经验估算。无外部扫描点云，配准跳过。未验证现场标定、连续扫掠、实际装夹及控制器联锁。"
                           "参考带不构成船级社验收限值，非实测金相熔深，须按现场 WPS 工艺评定复验，严禁直接上机。")
    dest = VERIFY/"verify_m12d_dual_scenarios.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(dest, flush=True)


if __name__ == "__main__":
    main()
