"""Self-contained offline DAQ checks. No installed workcells or external models."""
from copy import deepcopy
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from weldstudio import EXAMPLES
from weldstudio.core.models import Fixture, PassSpec, Project, WeldError, WeldPoint, WeldSeam
from weldstudio.core.project_io import load_project, verify_project_daq_links
from weldstudio.daq.align import compute_wps_snapshot_sha256
from weldstudio.daq.chunk_codec import (encode_rgb8_zlib, encode_telemetry_block, encode_thermal_u16_zlib)
from weldstudio.daq.closed_loop import (analyze_run, close_run, confirm_and_apply_suggestion, defer_suggestion,
                                        load_analysis, reject_suggestion)
from weldstudio.daq.contracts import (DAQ_SIMULATION_DISCLAIMER, FrameRecord, RunSeal, SegmentAnchor, new_run_id)
from weldstudio.daq.dashboard import (health_color, render_thermal_pseudocolor_rgb8, replay_frame, split_hint)
from weldstudio.daq.sim_sources import DEFAULT_CONFIGS
from weldstudio.daq.store import RunStore
from weldstudio.trajectory.program import process_for


def cell():
    return load_project(EXAMPLES/"demo_mvp2_cell.weldproj")


def dual():
    from weldstudio.app.workcell_wizard import WorkcellSpec, prepare_workcell
    p, _, _, _ = prepare_workcell(None, WorkcellSpec(layout_mode="dual_floor_opposed"))
    for d in (1, -1):
        points = [WeldPoint((d*i, -160*d, 180.), (d, 0., 0.)) for i in (-30., 30.)]
        p.welds.append(WeldSeam("左缝" if d == 1 else "右缝", points))
    return p


def obstruct(p):
    matrix = np.eye(4)
    matrix[:3, 3] = p.welds[0].points[0].xyz
    p.fixtures.append(Fixture("焊缝障碍", (), dict(kind="box", size_mm=[150., 150., 150.]), tuple(matrix.flat)))


def captured(tmp_path, p, *, partial=False, values=(180., 20., 10.), index=0, attach=True):
    w = p.welds[0]
    proc = process_for(p, w)
    anchor = SegmentAnchor(p.ensure_project_id(), "default", w.id, index, w.length, 12., 0, True)
    store, rid = RunStore(tmp_path), new_run_id()
    store.open_run(rid, anchor.primary_key(rid), active_setup_id_null=True,
                   wps_snapshot_sha256=compute_wps_snapshot_sha256(proc))
    rgb, thermal, sensor = DEFAULT_CONFIGS
    rows = np.zeros((1000, 10))
    rows[:, :3] = values
    rows[:, 9] = 1.
    for i in range(2):
        for cfg, raw, shape in (
                (rgb, encode_rgb8_zlib(np.full((4, 8, 3), i, dtype="u1")), (4, 8, 3)),
                (thermal, encode_thermal_u16_zlib([[25., 1600.+i]], *thermal.scale_offset), (1, 2)),
                (sensor, encode_telemetry_block(rows), None)):
            f = FrameRecord(cfg.source_id, i*10**9, None, 12.*i, "arc_anchor", cfg.encoding, raw)
            store.write_chunk(rid, cfg, i, [f], shape=shape)
    seal = RunSeal(*store.finalize(rid, flags=("PARTIAL",) if partial else ()))
    if attach:
        p.attach_daq_run(seal)
    return store, rid


@pytest.mark.parametrize("minimal", [True, False])
def test_daq_clean_import(minimal):
    src = Path(__file__).resolve().parents[1]/"src"
    script = """
import importlib,pkgutil,sys,weldstudio.daq.contracts
if sys.flags.no_site:
    assert not {k.split('.')[0] for k in sys.modules}-sys.stdlib_module_names-{'__main__','weldstudio'}
else:
    for m in pkgutil.walk_packages(weldstudio.daq.__path__, 'weldstudio.daq.'):
        importlib.import_module(m.name)
    assert {'weldstudio.daq.closed_loop','weldstudio.daq.dashboard'} <= sys.modules.keys()
assert not {'PySide6','shiboken6','vtk','vtkmodules','pyvista','OCP'} & sys.modules.keys()
print(weldstudio.daq.__file__)
"""
    result = subprocess.check_output([sys.executable, *(["-S"] if minimal else []), "-c", script],
                                     env={**os.environ, "PYTHONPATH": str(src)}, text=True)
    assert Path(result.strip()).is_relative_to(src)


def test_review_history_evidence_and_close(tmp_path):
    p = cell()
    store, rid = captured(tmp_path, p, partial=True)
    assert load_analysis(store, rid).manifest.run_state == "COLLECTED"
    a = analyze_run(p, store, rid)
    assert a == load_analysis(store, rid)
    assert [r["run_state"] for r in a.audit] == ["ANALYZED", "PROPOSED"]
    assert all(r["simulated"] and r["disclaimer"] == DAQ_SIMULATION_DISCLAIMER for r in a.audit)
    assert a.simulated and a.disclaimer == DAQ_SIMULATION_DISCLAIMER and "PARTIAL" in a.metrics["confidence"]
    assert a.metrics["thermal_peak_c"] == 1601. and a.metrics["molten_pool_frames"] == 2
    assert a.metrics["channels"]["current_a"] == dict(min=180., max=180., mean=180., windows=2, delta=20.)
    assert len(a.suggestions) == 3
    for s in a.suggestions:
        assert s.simulated and s.state == "proposed" and s.wps_snapshot_sha256 == a.manifest.wps_snapshot_sha256
        assert len(s.evidence_refs) == 2 and all(r.offset_range and store.read_chunk(r) for r in s.evidence_refs)
    with pytest.raises(WeldError):
        confirm_and_apply_suggestion(p, store, rid, ["current_a", "speed_mm_s"])
    defer_suggestion(p, store, rid, "current_a")
    with pytest.raises(WeldError):
        close_run(p, store, rid)
    reject_suggestion(p, store, rid, "voltage_v")
    reject_suggestion(p, store, rid, "speed_mm_s")
    result = close_run(p, store, rid)
    assert [s.state for s in result.suggestions] == ["stale", "rejected", "rejected"]
    assert result.manifest.run_state == "CLOSED" and not verify_project_daq_links(p, tmp_path)
    assert analyze_run(p, store, rid) == result
    with pytest.raises(WeldError, match="ERR_DAQ_STALE"):
        confirm_and_apply_suggestion(p, store, rid, "current_a")


def test_no_drift(tmp_path):
    p = cell()
    store, rid = captured(tmp_path, p, values=(160., 22., 12.))
    a = analyze_run(p, store, rid)
    assert not a.suggestions and a.manifest.run_state == "CLOSED"
    assert not verify_project_daq_links(p, tmp_path)


@pytest.mark.parametrize("before_analysis", [True, False])
def test_stale_never_revives(tmp_path, before_analysis):
    p = cell()
    store, rid = captured(tmp_path, p)
    if not before_analysis:
        analyze_run(p, store, rid)
        defer_suggestion(p, store, rid, "speed_mm_s")
    proc = process_for(p, p.welds[0])
    proc.arc_start_s += 1.
    with pytest.raises(WeldError, match="ERR_DAQ_STALE"):
        analyze_run(p, store, rid)
    a = load_analysis(store, rid)
    assert "STALE" in a.manifest.flags and all(s.state == "stale" for s in a.suggestions)
    proc.arc_start_s = .3
    with pytest.raises(WeldError, match="ERR_DAQ_STALE"):
        confirm_and_apply_suggestion(p, store, rid, "current_a")
    assert not verify_project_daq_links(p, tmp_path)


def test_pass_binding_and_untrusted_suggestion(tmp_path):
    p = cell()
    process_for(p, p.welds[0]).passes = (PassSpec("层一"), PassSpec("层二", current_a=172.))
    store, rid = captured(tmp_path, p, index=1)
    a = analyze_run(p, store, rid)
    assert a.suggestions[0].current_value == 172.
    path = tmp_path/rid/"closed_loop.json"
    doc = json.loads(path.read_bytes())
    doc["suggestions"][0]["proposed_value"] = 600.
    path.write_text(json.dumps(doc), encoding="utf8")
    with pytest.raises(WeldError, match="禁止回写"):
        confirm_and_apply_suggestion(p, store, rid, "current_a")
    assert not (tmp_path/rid/"rollback").exists()


@pytest.mark.parametrize("pair", [False, True])
def test_actual_planning_and_shared_process(tmp_path, pair, monkeypatch):
    import weldstudio.export.ir as ir
    p = dual() if pair else cell()
    if pair:
        monkeypatch.setattr(ir, "require_current_source", lambda *args: pytest.fail("dual called single gate"))
    else:
        p.welds.append(replace(p.welds[0], id="other", name="共享", enabled=False))
    original = deepcopy(process_for(p, p.welds[1]))
    store, rid = captured(tmp_path, p)
    analyze_run(p, store, rid)
    result = confirm_and_apply_suggestion(p, store, rid, "current_a")
    assert result.suggestions[0].state == "applied", result.audit[-1]
    assert [s.state for s in result.suggestions[1:]] == ["stale", "stale"]
    assert result.manifest.run_state == "CLOSED" and "NEEDS_REVIEW" not in result.manifest.flags
    record = result.audit[-1]
    assert record["status"] == "CLEAR" and record["frames"] > 0
    assert record["branch"] == ("dual" if pair else "single")
    assert "DAQ-" in process_for(p, p.welds[0]).name
    assert process_for(p, p.welds[0]).current_a == 152.
    assert process_for(p, p.welds[1]) == original
    assert not verify_project_daq_links(p, tmp_path)
    assert (tmp_path/rid/record["rollback_file"]).is_file()
    if not pair:
        step = next(s for s in p.programs[0].segments if s.phase == "weld")
        assert step.process == record["process"]


@pytest.mark.parametrize("branch", ["single", "dual", "none"])
def test_real_obstacle_or_no_robot_rolls_back(tmp_path, branch):
    p = dual() if branch == "dual" else cell()
    if branch == "none":
        p = Project(welds=p.welds)
    else:
        obstruct(p)
    store, rid = captured(tmp_path, p, attach=False)
    analyze_run(p, store, rid)
    before = deepcopy(p)
    a = confirm_and_apply_suggestion(p, store, rid, "speed_mm_s")
    assert a.suggestions[-1].state == "blocked" and "NEEDS_REVIEW" in a.manifest.flags
    assert a.audit[-1]["branch"] == branch and p == before
    assert ("无机器人" if branch == "none" else "ERR_EXPORT_UNSAFE") in a.audit[-1]["error"]
    path = tmp_path/rid/a.audit[-1]["rollback_file"]
    snapshot = json.loads(path.read_bytes())
    raw = json.dumps(snapshot["project"], ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    assert sha256(raw).hexdigest() == snapshot["sha256"] == a.audit[-1]["rollback_sha256"]
    with pytest.raises(WeldError, match="ERR_DAQ_REVIEW"):
        confirm_and_apply_suggestion(p, store, rid, "current_a")
    assert len(list(path.parent.iterdir())) == 1


def test_dashboard_thermal_history(tmp_path):
    temp = np.array([[30., 500., 1600.]])
    rgb, stats = render_thermal_pseudocolor_rgb8(temp, vmin=100., vmax=200.)
    assert stats == (30., 1600., temp.mean()) and rgb.dtype == np.uint8
    assert not np.array_equal(rgb[0, 0], rgb[0, 1]) and temp[0, 0] == 30
    p = cell()
    store, rid = captured(tmp_path, p)
    frame = replay_frame(store, rid)
    assert frame.simulated and frame.disclaimer == DAQ_SIMULATION_DISCLAIMER
    assert frame.sources["thermal"]["max_c"] == 1601.
    assert replay_frame(store, rid, 0).sources["thermal"]["max_c"] == 1600.
    assert len(frame.sources["sensors"]["envelope"]) == 2
    json.dumps(asdict(frame))
    assert [health_color(s) for s in ("running", "degraded", "error")] == ["green", "yellow", "red"]
    assert not split_hint(.01, 20) and split_hint(.011, 20) and split_hint(0, 19.9)


def panel_for(qtbot, project, store, guard=None):
    from weldstudio.app.daq_panel import DaqPanel
    from weldstudio.daq.sim_sources import SimulatedMoltenPoolSource, SimulatedThermalSource
    panel = DaqPanel(project, store=store, guard=guard)
    panel.pipeline.sources.update(molten_pool=SimulatedMoltenPoolSource(shape=(32, 48)),
                                  thermal=SimulatedThermalSource(shape=(24, 32)))
    qtbot.addWidget(panel)
    panel.resize(1620, 990)
    panel.show()
    return panel


def buttons(panel, row):
    from PySide6.QtWidgets import QPushButton
    return panel.table.cellWidget(row, 5).findChildren(QPushButton)


def test_panel_single_actions_and_stale(qtbot, tmp_path):
    from PySide6.QtWidgets import QPushButton
    p = cell()
    store, rid = captured(tmp_path, p)
    panel = panel_for(qtbot, p, store)
    assert panel.badge.isVisible() and DAQ_SIMULATION_DISCLAIMER in panel.badge.text()
    assert panel.timer.isActive() and panel.timer.interval() >= 34
    assert not any("全部" in b.text() or "批量" in b.text() for b in panel.findChildren(QPushButton))
    panel.analyze_button.click()
    qtbot.waitUntil(lambda: not panel.busy)
    assert panel.table.rowCount() == 3
    buttons(panel, 2)[2].click()
    qtbot.waitUntil(lambda: not panel.busy)
    assert panel.result.suggestions[2].state == "deferred"
    buttons(panel, 1)[1].click()
    qtbot.waitUntil(lambda: not panel.busy)
    assert panel.result.suggestions[1].state == "rejected"
    process_for(p, p.welds[0]).current_a += 1.
    qtbot.waitUntil(lambda: "STALE" in panel.result.manifest.flags)
    assert all(not buttons(panel, i)[0].isEnabled() for i in range(3))
    assert "禁止豁免" in panel.notice.text()
    assert [s.state for s in load_analysis(store, rid).suggestions] == ["stale", "rejected", "stale"]


@pytest.mark.parametrize("blocked", [True, False])
def test_panel_plan_commit_or_revert(qtbot, tmp_path, blocked):
    p = cell()
    if blocked:
        obstruct(p)
    store, rid = captured(tmp_path, p)
    analyze_run(p, store, rid)
    panel = panel_for(qtbot, p, store)
    buttons(panel, 0)[0].click()
    assert panel.busy and not panel.table.isEnabled()
    qtbot.waitUntil(lambda: not panel.busy, timeout=60000)
    assert not buttons(panel, 1)[0].isEnabled()
    assert not verify_project_daq_links(p, tmp_path)
    if blocked:
        assert "自动回滚" in panel.notice.text() and "NEEDS_REVIEW" in panel.status.text()
    else:
        assert "applied" in panel.notice.text() and "DAQ-" in panel.target.currentText()


def test_panel_guard_recovery_and_live_close(qtbot, tmp_path):
    from types import SimpleNamespace
    from weldstudio.daq.guard import DiskGuard, MIN_FREE_BYTES
    disk = SimpleNamespace(free=MIN_FREE_BYTES, used=10)
    guard = DiskGuard(tmp_path, quota_bytes=100, used_bytes=lambda _: disk.used, disk_usage=lambda _: disk)
    p = cell()
    panel = panel_for(qtbot, p, RunStore(tmp_path), guard)
    panel.start_button.click()
    qtbot.waitUntil(lambda: panel.live and panel.frame is not None and
                    all(panel.frame.sources[k].get("rgb8_hex") for k in ("thermal", "molten_pool")), timeout=8000)
    assert panel.frame.simulated and panel.graphics["sensors"].rows
    panel.channel.setCurrentIndex(1)
    assert panel.graphics["sensors"].channel == 1
    disk.used = 80
    panel.pipeline.supervise_once()
    qtbot.waitUntil(lambda: "告警" in panel.disk_label.text())
    assert panel.quota.value() == 80
    disk.used = 95
    panel.pipeline.supervise_once()
    qtbot.waitUntil(lambda: panel.resume_button.isEnabled())
    assert "停写" in panel.disk_label.text()
    disk.used = 5
    disk.free -= 1
    panel.resume_button.click()
    assert guard.stopped
    disk.free += 1
    panel.resume_button.click()
    assert not guard.stopped
    panel.close()
    assert not panel.timer.isActive() and not panel.worker and not panel.pipeline.run_id
    assert not panel.pipeline._supervisor.is_alive()
    assert not any(lane.worker.is_alive() or lane.producer.is_alive() for lane in panel.pipeline.channels.values())
    assert p.daq_runs and not verify_project_daq_links(p, tmp_path)


def test_panel_requires_explicit_delete_twice(qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    p = cell()
    store, rid = captured(tmp_path, p)
    panel = panel_for(qtbot, p, store)
    assert not panel.delete_button.isEnabled()
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.No)
    panel.delete_check.setChecked(True)
    panel.delete_button.click()
    assert (tmp_path/rid).is_dir()
    monkeypatch.setattr(QMessageBox, "question", lambda *a: QMessageBox.Yes)
    panel.delete_button.click()
    assert not (tmp_path/rid).exists() and not p.daq_runs


def test_reusable_main_window_and_close_while_starting(qtbot, tmp_path):
    from weldstudio.app.main_window import MainWindow
    from weldstudio.daq.sim_sources import SimulatedMoltenPoolSource
    win = MainWindow(llm_config_path=tmp_path/"offline.json")
    qtbot.addWidget(win, before_close_func=lambda w: w.modified(False))
    win.set_project(cell())
    win.show()
    assert "过程数采" in win.actions_by_key["daq"].text()
    panel = win.open_daq(store=RunStore(tmp_path/"runs"))
    assert panel.isVisible()
    panel.back.click()
    assert win.agent_workspace.isVisible() and not panel.timer.isActive()
    assert win.open_daq() is panel
    panel.pipeline.sources["molten_pool"] = SimulatedMoltenPoolSource(shape=(16, 16))
    panel.start_button.click()
    assert panel.busy
    panel.close()
    assert not panel.timer.isActive() and panel.worker is None and not panel.pipeline.run_id
    assert win.project.daq_runs and win.agent_workspace.isVisible()


def test_failed_manifest_publish_leaves_previous_review(tmp_path, monkeypatch):
    import weldstudio.daq.closed_loop as loop
    p = cell()
    store, rid = captured(tmp_path, p)
    result = analyze_run(p, store, rid)

    def fail(*args):
        raise OSError("simulated publication failure")

    monkeypatch.setattr(loop, "_publish", fail)
    with pytest.raises(OSError, match="publication"):
        reject_suggestion(p, store, rid, "speed_mm_s")
    assert load_analysis(store, rid) == result and not verify_project_daq_links(p, tmp_path)


def test_dirty_manifest_cannot_be_silently_relinked(tmp_path):
    p = cell()
    store, rid = captured(tmp_path, p)
    analyze_run(p, store, rid)
    path = tmp_path/rid/"manifest.json"
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(WeldError, match="RUN_DIRTY"):
        confirm_and_apply_suggestion(p, store, rid, "current_a")
    assert verify_project_daq_links(p, tmp_path) == {rid: "RUN_DIRTY"}


def test_wps_changed_during_confirmation_expires_confirmed(tmp_path, monkeypatch):
    import weldstudio.daq.closed_loop as loop
    p = cell()
    store, rid = captured(tmp_path, p)
    analyze_run(p, store, rid)

    def external_edit(*args):
        assert load_analysis(store, rid).suggestions[0].state == "confirmed"
        process_for(p, p.welds[0]).current_a = 201.
        raise RuntimeError("parallel edit")

    monkeypatch.setattr(loop, "_replan", external_edit)
    with pytest.raises(WeldError, match="ERR_DAQ_STALE"):
        confirm_and_apply_suggestion(p, store, rid, "current_a")
    assert all(s.state == "stale" for s in load_analysis(store, rid).suggestions)
    assert process_for(p, p.welds[0]).current_a == 201.


def test_single_pass_speed_updates_program_and_only_bound_pass(tmp_path):
    from weldstudio.trajectory.program import make_program
    p = cell()
    proc = process_for(p, p.welds[0])
    proc.passes = (PassSpec("第 1 道", speed_mm_s=13.),)
    p.programs = [make_program(p, p.robots[0], p.welds, home_joints=p.programs[0].home_joints)]
    store, rid = captured(tmp_path, p, values=(160., 22., 14.))
    a = analyze_run(p, store, rid)
    s, = a.suggestions
    assert s.param_path == "passes[0].speed_mm_s"
    result = confirm_and_apply_suggestion(p, store, rid, "speed_mm_s")
    assert result.suggestions[0].state == "applied", result.audit[-1]
    assert proc.passes[0].speed_mm_s == 13.
    new = process_for(p, p.welds[0])
    step, = (s for s in p.programs[0].segments if s.phase == "weld")
    assert step.speed_mm_s == new.passes[0].speed_mm_s == 12.5 and step.process == new.name
