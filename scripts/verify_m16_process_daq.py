"""Real PySide6 workbench captures and offline end-to-end acceptance. No controller I/O."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from time import monotonic, perf_counter, sleep

import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.core.models import Fixture
from weldstudio.core.project_io import load_project, save_project, verify_project_daq_links
from weldstudio.daq.contracts import DAQ_SIMULATION_DISCLAIMER
from weldstudio.daq.guard import DiskGuard
from weldstudio.daq.store import RunStore

OUT = Path(__file__).resolve().parents[1]/"outputs/mvp3_verification/m16_process_daq"


def wait(fn, timeout=65):
    end = monotonic()+timeout
    while not fn():
        if monotonic() > end:
            raise RuntimeError("真窗口验证超时")
        QApplication.processEvents()
        sleep(.002)


def capture(window, name):
    if not window.daq_panel.live:
        QTest.qWait(250)
    assert window.windowHandle().isExposed()
    screen = window.grab()
    assert (screen.width(), screen.height()) == (1860, 1220), screen.size()
    assert screen.save(str(OUT/name))
    print(name, "OK")
    return {"file": name, "pixels": [screen.width(), screen.height()]}


def acquire(panel, live=None):
    panel.scenario.setCurrentIndex(1)
    panel.start_button.click()
    wait(lambda: panel.live or not panel.busy)
    assert panel.live, panel.notice.text()
    wait(lambda: panel.frame and len(panel.frame.sources["sensors"].get("envelope", ())) >= (9 if live else 4)
         and all(data.get("rgb8_hex") for key, data in panel.frame.sources.items() if key != "sensors"))
    if live:
        live()
    panel.stop_button.click()
    wait(lambda: not panel.busy)
    assert panel.result and panel.result.manifest.run_state == "COLLECTED", panel.notice.text()
    panel.analyze_button.click()
    wait(lambda: not panel.busy)
    assert panel.table.rowCount() == 3, panel.notice.text()
    print("工艺复核", panel.run_id, panel.result.metrics)
    return panel.run_id


def confirm(panel):
    button = panel.table.cellWidget(0, 5).findChildren(QPushButton)[0]
    assert button.isEnabled()
    button.click()
    wait(lambda: not panel.busy)
    print(panel.notice.text())
    return panel.result


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    app = QApplication.instance() or QApplication([])
    window = MainWindow(llm_config_path=OUT/"offline.json")
    window.resize(1860, 1220)
    store = RunStore(OUT/"runs")
    guard = DiskGuard(store.base_dir)
    report = dict(simulated=True, disclaimer=DAQ_SIMULATION_DISCLAIMER,
                  source="examples/demo_mvp2_cell.weldproj", images=[])
    try:
        project = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
        window.set_project(project)
        window.show()
        QTest.qWait(250)
        panel = window.open_daq(store=store, guard=guard)

        displayed, windows = [], []

        def observe():
            if panel.live and panel.frame:
                stamp = panel.frame.ts_mono_ns
                if not displayed or displayed[-1][0] != stamp:
                    displayed.append((stamp, perf_counter()))
                if panel._fps is not None and (not windows or windows[-1] != panel._fps):
                    windows.append(panel._fps)

        def live():
            start = perf_counter()
            wait(lambda: perf_counter()-start > .4)
            assert len(displayed) > 1 and windows
            fps = (len(displayed)-1)/(displayed[-1][1]-displayed[0][1])
            report["live"] = dict(run_id=panel.run_id, timer_ms=panel.timer.interval(),
                                  health=[asdict(h) for h in panel.frame.health],
                                  fps=fps, frames_displayed=len(displayed), window_fps=windows.copy(),
                                  screen_status=panel.status.text(), quota_pct=guard.status.disk_used_pct)
            report["images"].append(capture(window, "01_m16_daq_live_dashboard.png"))
        panel.timer.timeout.connect(observe)
        rid = acquire(panel, live)
        panel.timer.timeout.disconnect(observe)
        success = confirm(panel)
        assert success.suggestions[0].state == "applied" and success.audit[-1]["status"] == "CLEAR"
        assert "STALE" in success.manifest.flags and "DAQ-" in project.welds[0].settings["weld_process"]
        assert not verify_project_daq_links(project, store.base_dir)
        report["applied"] = asdict(success)
        report["images"].append(capture(window, "02_m16_closed_loop_applied.png"))
        save_project(project, OUT/(rid+".weldproj"))
        panel.close()

        # Generate a real interfering fixture on the weld. Exercise the actual quota
        # warning using a reduced test quota based on the size of the two synthetic runs.
        placement = np.eye(4)
        placement[:3, 3] = project.welds[0].points[0].xyz
        project.fixtures.append(Fixture("复验障碍", (), dict(kind="box", size_mm=[150.]*3), tuple(placement.flat)))
        window.set_project(project)
        panel = window.open_daq()
        acquire(panel)
        before = deepcopy(project)
        blocked = confirm(panel)
        assert blocked.suggestions[0].state == "blocked" and "NEEDS_REVIEW" in blocked.manifest.flags
        assert "ERR_EXPORT_UNSAFE" in blocked.audit[-1]["error"]
        assert project.settings == before.settings and project.welds == before.welds and project.programs == before.programs
        assert not verify_project_daq_links(project, store.base_dir)
        guard.quota_bytes = int(guard.used_bytes(store.base_dir)/.86)
        panel._guard(guard.check())
        assert guard.status.warning and not guard.stopped
        report["blocked"] = asdict(blocked)
        report["guard"] = dict(asdict(guard.status), test_quota_bytes=guard.quota_bytes)
        report["images"].append(capture(window, "03_m16_guard_and_rollback_safety.png"))
        panel.close()
        assert not panel.timer.isActive() and not panel.worker
        assert not any(lane.worker.is_alive() or lane.producer.is_alive() for lane in panel.pipeline.channels.values())
        report["workers_stopped"] = True
        (OUT/"verification.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
        metrics = success.metrics
        audit = success.audit[-1]
        text = f"""# WeldStudio M16 过程数采与闭环复核

离线仿真 · simulated=True。{DAQ_SIMULATION_DISCLAIMER}

| 验证阶段 | 窗口实测 |
|---|---|
| 三源实时采集 | 每 {panel.timer.interval()} ms 拉取一次，采集至截图平均 {report['live']['fps']:.1f} fps，秒窗范围 {min(report['live']['window_fps']):.1f}–{max(report['live']['window_fps']):.1f} fps。仿真偏差为电流 +6%、电压 −4%、焊速 +4% |
| 原始证据 | {metrics['molten_pool_frames']} 帧熔池，{metrics['thermal_frames']} 帧热像，峰值 {metrics['thermal_peak_c']:.1f} °C，{metrics['samples']} 组十通道遥测 |
| 单条确认 | {rid} 派生 {audit['process']}，{audit['frames']} 帧重规划后通过 {audit['gate']}。其余建议按原快照失效 |
| 回滚 | {blocked.manifest.run_id} 增加实体碰撞障碍，{blocked.audit[-1]['error']}，blocked、NEEDS_REVIEW。工艺、焊缝、程序与写前相同，清单摘要已同步 |
| 磁盘守卫 | 试验配额缩至 {guard.quota_bytes:,} 字节，实际占用 {guard.status.disk_used_pct:.2f}%，触发黄色告警，未自动删除 |
| 退出 | 采集、写盘、探活、拉取线程与定时器均已停止 |

帧率按看板显示的新聚合帧计数。截图的瞬时读数和整段平均值分开记录。秒窗低于 20 fps 或丢帧率高于 1% 时提示拆分采集服务。仿真规则仅供工艺复核，偏差超过 2% 时反向补偿一半，限幅 5%。

三张 1860×1220 窗口截图及逐条审计详见同目录 PNG、verification.json 与 runs 下的 closed_loop.json 和 rollback。"""
        (OUT/"verification.md").write_text(text+"\n", encoding="utf8")
    finally:
        if window.daq_panel is not None:
            window.daq_panel.shutdown()
        window.modified(False)
        window.close()
        app.processEvents()


if __name__ == "__main__":
    main()
