"""Rebuild the 9c cases in memory. Never package or write production CAD."""
import csv
from hashlib import sha256
import json
import os
import re

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from weldstudio.app.main_window import MainWindow
from weldstudio.core.models import PE_ARM_INTERFERENCE, WeldError
from weldstudio.export import export_dual_program, export_dual_report
from weldstudio.trajectory.dual_plan import plan_dual_program
from weldstudio.welds.editor import trim_weld
from verify_m9c_dual_planning import CASES, OUT, ROOT, configure_gantry, metrics, prepare

TARGET = OUT/"m9d_exports"
PLUGINS = {"fanuc_ls": ("ls", "_ARM"), "abb_rapid": ("mod", "_ROB"), "yaskawa_inform": ("jbi", "_R")}
FORMATS = ("md", "json", "csv")


def reject(p, raw):
    denied = []
    for key in (*PLUGINS, *FORMATS):
        try:
            if key in PLUGINS:
                export_dual_program(key, p, raw)
            else:
                export_dual_report(p, raw, fmt=key)
        except WeldError as exc:
            assert exc.code == "ERR_EXPORT_UNSAFE"
            denied.append(key)
        else:
            raise AssertionError(key)
    return denied


def check_rail(plugin, text, arm):
    expected = np.array([f.positioner_joints[arm.carrier.pos.id][0] for f in arm.frames])
    if plugin == "fanuc_ls":
        parsed = re.findall(r"GP2:\s*UF : 0, UT : 0,\s*J1 = ([-\d.]+) mm", text)
    elif plugin == "yaskawa_inform":
        assert "///GROUP1 RB1,ST1" in text
        values = re.findall(r"^EC(\d{5})=([-\d.]+)\r?$", text, re.M)
        assert [int(i) for i, _ in values] == list(range(len(expected)))
        parsed = [v for _, v in values]
    else:
        values = re.findall(r"CONST robtarget p(\d+) := .*\[([-\d.]+)(?:,9E9){5}\]\];", text)
        assert [int(i) for i, _ in values] == list(range(1, len(expected)+1))
        parsed = [x for _, x in values]
        joints = re.findall(r"CONST jointtarget j(\d+) := .*\[([-\d.]+)(?:,9E9){5}\]\];", text)
        assert joints and all(abs(float(x)-expected[int(i)-1]) < 1e-6 for i, x in joints)
    assert len(parsed) == len(expected)
    err = float(np.max(np.abs(np.array(parsed, float)-expected)))
    assert err < 1e-6
    return dict(rail=arm.carrier.pos.id, checked=len(parsed), max_error_mm=err)


def check_sync(plugin, text, slot, event):
    n = event.point_index
    if plugin == "fanuc_ls":
        instruction = "DO[101]=PULSE,0.5sec" if slot == 1 else "WAIT DI[101]=ON"
        motion = f"P[{n}] "
    elif plugin == "abb_rapid":
        assert "VAR syncident sync1;" in text and 'PERS tasks sync_tasks{2} := [["T_ROB1"],["T_ROB2"]];' in text
        instruction = "WaitSyncTask sync1, sync_tasks;"
        motion = f"MoveAbsJ j{n},"
    else:
        instruction = "DOUT OT#(101) ON" if slot == 1 else "WAIT IN#(101)=ON"
        motion = f"MOVJ C{n-1:05d} "
    assert text.count(instruction) == 1
    lines = text.splitlines()
    stop = next(i for i, line in enumerate(lines) if instruction in line)
    assert any(motion in line for line in lines[stop-3:stop])
    return dict(instruction=instruction, point=n, wait_s=event.wait_s)


def save_programs(win, stem, solved):
    result = {}
    for plugin, (ext, suffix) in PLUGINS.items():
        pair = win.export_robot_program(TARGET/f"{stem}.{ext}", plugin)
        result[plugin] = []
        for i, (rid, f) in enumerate(zip(solved.robot_ids, pair.files, strict=True), 1):
            arm = solved.arm_trajectories[rid]
            assert f.filename == f"{stem}{suffix}{i}.{ext}"
            path = TARGET/f.filename
            assert path.read_bytes() == f.content == f.text.encode("ascii")
            assert "DUAL ARM" in f.text and "DO NOT RUN" in f.text
            assert f.metadata["point_count"] == len(arm.frames)
            row = dict(file=f.filename, sha256=sha256(f.content).hexdigest(), points=len(arm.frames),
                       program_name=f.metadata["program_name"], arm_slot=i)
            if solved.sync_barriers:
                event, = f.metadata["sync_events"]
                row.update(check_sync(plugin, f.text, i, event))
                assert arm.frames[event.point_index-1].t_s == solved.sync_barriers[0].wait_end_s
            else:
                assert not f.metadata["sync_events"]
                row.update(check_rail(plugin, f.text, arm))
            result[plugin].append(row)
    return result


def save_reports(win, stem, solved):
    results = {}
    for fmt in FORMATS:
        path = TARGET/f"{stem}_REPORT.{fmt}"
        result = win.export_process_report(path, fmt)
        assert result.content == path.read_bytes() and "严禁直接上机" in result.text
        if fmt == "json":
            data = json.loads(result.content)
            assert data["report-schema"] == "weldstudio/dual-report/1"
            assert data["sync_count"] == len(solved.sync_barriers)
            for key in ("duration_s", "single_arm_reference_s", "speedup_ratio", "min_clearance_mm",
                        "observed_min_saddle_gap_mm", "min_saddle_gap_mm"):
                assert data[key] == getattr(solved, key)
            assert data["balance_ratio"] == solved.assignment.balance_ratio
            assert data["arm_times_s"] == {rid: arm.duration_s for rid, arm in solved.arm_trajectories.items()}
            assert len(data["welds"]) == len(solved.assignment.assignments)
        elif fmt == "csv":
            with path.open(encoding="utf8", newline="") as f:
                rows = list(csv.DictReader(f))
            assert {r["arm_slot"] for r in rows} == {"Arm-1", "Arm-2"}
            assert sum(int(r["point_count"]) for r in rows) == result.metadata["point_count"]
            assert sum(bool(r["sync_event"]) for r in rows) == 2*len(solved.sync_barriers)
        results[fmt] = dict(file=path.name, sha256=sha256(result.content).hexdigest())
    return results


def picture(win, data):
    station = win.station
    win.actions_by_key["show_frames"].setChecked(False)
    win.actions_by_key["show_reach"].setChecked(False)
    win.actions_by_key["show_paths"].setChecked(True)
    win.resizeDocks([win.left, win.right], [360, 354], Qt.Horizontal)
    win.resizeDocks([win.bottom], [365], Qt.Vertical)
    for i in range(2):
        win.program_root.child(i).setExpanded(False)
    win.tree.scrollToTop()
    station.timeline.seek(9.35)
    QTest.qWait(150)
    view = win.viewport
    view.fit_workcell(station.view.world_points(), (3.8, -1.25, 2.55))
    view.renderer.ResetCameraClippingRange()
    view.render()
    d = station.dual_solved
    b, = d.sync_barriers
    win.log(f"双臂成对导出完成    /    {data['source']}    ·    {d.status}    ·    "
            f"{len(d.sample_times_s)} 帧    ·    同步屏障 #{b.sync_id}    ·    Arm-2 等待 {b.wait_end_s-b.wait_start_s:.3f} s")
    for label, entries in zip(("FANUC", "ABB", "Yaskawa"), data["programs"].values()):
        a, z = entries
        win.log(f"{label}    ·    {a['points']+z['points']} 点    ·    {a['instruction']}    /    {z['instruction']}")
        win.log(f"Arm-1    {TARGET/a['file']}       Arm-2    {TARGET/z['file']}")
    win.log("双臂联合工艺报表    ·    "+"    /    ".join(f["file"] for f in data["reports"].values()))
    win.log("双机离线审查专用，未经实体控制器验证，严禁直接上机。部署前须核验急停联锁、导轨硬限位、光幕、I/O 映射及管线包。")
    win.log_box.verticalScrollBar().setValue(win.log_box.verticalScrollBar().maximum())
    QTest.qWait(350)
    shot = win.grab()
    assert (shot.width(), shot.height()) == (1860, 1220)
    name = "04_m9d_dual_export_and_report.png"
    assert shot.save(str(OUT/name))
    return dict(image=name, width=shot.width(), height=shot.height(), t_s=station.timeline.frame.t_s)


def verify(win, index):
    p, g, chains, _, data = prepare(index)
    if index:
        stem = "BM30B"
        p.name = "10-BM30B · W018 双滑鞍六分区"
        configure_gantry(p, g, chains, data)
    else:
        stem = "SAMPLE"
        p.name = "Sample_asm · 对置双臂同步交接"
        roots = {w.name: w for w in p.welds}
        p.welds = [trim_weld(roots[name], 30., 30.) for name in ("W004", "W011")]
        for w, r, name in zip(p.welds, p.robots, ("W004", "W011")):
            w.robot_id, w.name = r.id, name
        data.update(scope="仅 W004、W011 各裁去两端 30 mm 后的 160 mm。",
                    note="OCCT 提示一个未解析引用。仅覆盖成功导入的 7 个实体。")
        raw = plan_dual_program(p, chains, geometry=g, resolve_conflicts=False)
        assert raw.status == "COLLISION" and raw.code_counts[PE_ARM_INTERFERENCE]
        data.update(unresolved=metrics(raw), refused=reject(p, raw))
    d = plan_dual_program(p, chains, geometry=g, use_rrt=True)
    assert d.status == "CLEAR" and not d.cancelled and not d.conflicts
    if index:
        assert len(d.sample_times_s) == 3133 and abs(d.speedup_ratio-1.999) < .0005
    else:
        assert len(d.sync_barriers) == 1 and abs(d.sync_barriers[0].wait_end_s-16.020) < .0005
    win.set_project(p, prepared_geometry=g, prepared_kin=chains)
    win.select("welds_root", None)
    win.station.show_dual_result(d)
    data.update(resolved=metrics(d), programs=save_programs(win, stem, d), reports=save_reports(win, stem, d))
    if not index:
        data["desktop"] = picture(win, data)
    data["source_unchanged"] = sha256((ROOT/CASES[index][0]).read_bytes()).hexdigest() == data["sha256"]
    assert data["source_unchanged"]
    print(data["source"], d.status, data["programs"], flush=True)
    return data


def main():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    TARGET.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    win.resize(1860, 1220)
    win.show()
    try:
        report = {CASES[i][1]: verify(win, i) for i in (1, 0)}
        report["disclaimer"] = "离线仿真审查专用，未验证实体控制器或连续扫掠，严禁直接上机。"
        target = OUT/"verify_m9d_dual_export.json"
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
        print(target)
    finally:
        win.modified(False)
        win.close()


if __name__ == "__main__":
    main()
