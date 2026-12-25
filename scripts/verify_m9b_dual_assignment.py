"""Read-only production CAD verification. Only metrics and a window image leave memory."""
from hashlib import sha256
import json
import os
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from weldstudio.app.main_window import MainWindow
from weldstudio.app.workcell_wizard import install_workcell
from weldstudio.core.project_io import _restore, _validated_documents
from weldstudio.robot.dual_arm import DUAL_STRATEGIES, STRATEGY_MIRROR
from verify_m9a_dual_layout import ABB, CASES, ROOT, SAMPLE_DIGEST, draft

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"


def metrics(result):
    return dict(counts=[len(result.arm_weld_ids[r]) for r in result.robot_ids],
                seconds=[result.estimated_times_s[r] for r in result.robot_ids],
                makespan_s=result.makespan_s, balance_ratio=result.balance_ratio,
                pairs=len(result.mirror_pairs), auto_locked=len(result.auto_locked_weld_ids),
                unreachable=len(result.unassigned_weld_ids), manual=len(result.manual_weld_ids),
                disabled=len(result.disabled_weld_ids), warnings=result.warnings)


def screenshot(win):
    win.select("welds_root", None)
    win.actions_by_key["show_frames"].setChecked(False)
    win.actions_by_key["show_reach"].setChecked(False)
    win.resizeDocks([win.left, win.right], [430, 365], Qt.Horizontal)
    win.resizeDocks([win.bottom], [177], Qt.Vertical)
    QTest.qWait(120)
    view = win.viewport
    view.fit_workcell(win.station.view.world_points(), (4., -1.2, 4.2))
    view.renderer.ResetCameraClippingRange()
    view.render()
    QTest.qWait(350)
    shot = win.grab()
    assert (shot.width(), shot.height()) == (1860, 1220)
    path = OUT/"02_m9b_dual_arm_assignment.png"
    assert shot.save(str(path))
    return path.name


def verify(win, path, mode):
    digest = sha256((ROOT/path).read_bytes()).hexdigest()
    cell = draft(path, mode)
    install_workcell(win, cell)
    win.detect()
    p = win.project
    assert p.welds and not win.station.home_hits
    results = {}
    for strategy in DUAL_STRATEGIES:
        result = win.set_dual_assignment_strategy(strategy)
        results[strategy] = metrics(result)
        assert sum(results[strategy]["counts"])+len(result.unassigned_weld_ids) == len(p.welds)
        print(path, result.summary_zh)
    result = win.set_dual_assignment_strategy(STRATEGY_MIRROR)
    weld = next(w for w in p.welds if len(result.reach_info[w.id].reachable_robot_ids) == 2)
    partner = next(r for r in result.robot_ids if r != result.assignments[weld.id])
    manual = win.assign_welds_to_robot([weld], partner)
    assert manual.assignments[weld.id] == partner and weld.id in manual.manual_weld_ids
    # Validate and decode only the JSON documents. Never package production STEP data on disk.
    _, files = _validated_documents(p)
    restored = _restore({key: json.loads(data) for key, data in files.items()}, p.parts, p.assets)
    assert restored == p
    auto = win.assign_welds_to_robot([weld], None)
    assert auto == result and weld.robot_id is None
    report = dict(file=Path(path).name, sha256=digest, robots=[r.name for r in p.robots],
                  demo_fallback=not ABB.is_file(), seams=len(p.welds), strategies=results,
                  manual_test=dict(weld=weld.name, to_arm=result.robot_ids.index(partner)+1,
                                   json_roundtrip=True, restored_auto=True))
    if digest == SAMPLE_DIGEST:
        report["note"] = "OCCT 提示 1 条未解析引用，统计仅覆盖成功导入的实体。"
    if mode == "dual_floor_opposed":
        # Keep a mirrored pair intact while showing one explicit ownership lock.
        pin = next(w for w in p.welds if w.length > 100 and w.id in result.assignments)
        shown = win.assign_welds_to_robot([pin], result.assignments[pin.id])
        report["display"] = dict(image=screenshot(win), strategy=shown.strategy, pinned=pin.name,
                                 metrics=metrics(shown))
    assert sha256((ROOT/path).read_bytes()).hexdigest() == digest
    report["source_unchanged"] = True
    return report


def main():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    OUT.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    win.resize(1860, 1220)
    win.show()
    try:
        report = {mode: verify(win, path, mode) for path, mode in CASES}
        report["scope"] = "按焊缝点列作几何预筛及工时估算，未执行运动学、轨迹碰撞或并焊验证。"
        target = OUT/"verify_m9b_dual_assignment.json"
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
        print(target)
    finally:
        win.modified(False)
        win.close()


if __name__ == "__main__":
    main()
