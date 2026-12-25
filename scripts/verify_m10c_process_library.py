"""M10c. Production geometry stays in memory. Only the representative run is scanned."""
from collections import Counter
from copy import deepcopy
import csv
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from weldstudio.app.main_window import MainWindow
from weldstudio.app.process_library_dialog import ProcessLibraryDialog
from weldstudio.core.models import WeldError
from weldstudio.core.project_io import save_project, load_project
from weldstudio.robot.layout import place_gantry_inverted_workcell
from weldstudio.trajectory.diagnostics import fully_clear
from weldstudio.trajectory.program import make_program, process_for
from weldstudio.welds.process_library import (
    ESTIMATED, DEFAULTED, NOTICE, apply_process_matches, export_process_library,
    load_builtin_process_library, load_process_library, preview_process_matches,
)
from weldstudio.welds.setups import activate_setup, auto_split_double_sided_setups
from verify_m10a_setups import LB, OUT, digest, prepare, lifted_home

TARGET = OUT/"m10c_exports"
FALLBACK = 16.


def check_custom(library):
    with TemporaryDirectory(dir=TARGET) as directory:
        path = Path(directory)/"custom.json"
        export_process_library(library, path)
        assert load_process_library(path) == library
        obj = json.loads(path.read_text("utf8"))
        obj["entries"][0]["name"] = "试验工艺"
        path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")
        custom = load_process_library(path)
        assert custom.entries[0].name == "试验工艺" and custom != library
        path.write_text('{"schema":', encoding="utf8")
        try:
            load_process_library(path)
        except WeldError as exc:
            assert exc.code == "ERR_PROCESS_LIBRARY"
            return dict(roundtrip=True, edited_name=custom.entries[0].name, corrupt_rejected=exc.detail)
        raise AssertionError("损坏 JSON 未被拒绝")


def screenshot(widget, name):
    QTest.qWait(350)
    assert widget.isVisible() and widget.windowHandle().isExposed()
    shot = widget.grab()
    print(name, shot.size(), flush=True)
    assert (shot.width(), shot.height()) == (1860, 1220) and shot.save(str(OUT/name))
    return name


def inventory(win, p, g, lib):
    rows = preview_process_matches(p, g, lib, default_thickness_mm=FALLBACK)
    assert len(rows) == len(p.welds) and all(r.entry for r in rows)
    # Keep the full-assignment exercise separate from the single-run workcell.
    trial = deepcopy(p)
    applied = apply_process_matches(trial, rows)
    assert len(applied.bindings) == len(rows)
    stats = dict(default_thickness_mm=FALLBACK, selected=len(rows), estimated_time_s=applied.estimated_time_s,
                 method="初始贴台姿态。两板均可唯一探测才取较薄板，否则显式回退。焊时仅计各道焊长/焊速及起收弧。",
                 sources=dict(Counter(r.thickness_source for r in rows)),
                 positions=dict(Counter(r.position for r in rows)),
                 hits=dict(Counter(r.entry.name for r in rows)), passes=applied.total_passes)
    print(stats, flush=True)
    stats["seams"] = [dict(name=r.weld_name, position=r.position, source=r.thickness_source,
                           parents_mm=r.estimate.parent_thicknesses_mm, thickness_mm=r.thickness_mm,
                           reason=r.estimate.reason, entry=r.entry.id, passes=r.pass_count,
                           estimated_time_s=r.estimated_time_s) for r in rows]
    assert stats["sources"][ESTIMATED] and stats["sources"][DEFAULTED]
    dlg = ProcessLibraryDialog(win)
    dlg.resize(1860, 1220)
    dlg.default_thickness.setValue(FALLBACK)
    dlg.show()
    QTest.qWait(200)
    assert dlg.matches == rows
    dlg.library_table.setCurrentCell(12, 0)
    dlg.library_table.scrollToItem(dlg.library_table.item(12, 0), dlg.library_table.ScrollHint.PositionAtCenter)
    dlg.preview_table.scrollToItem(dlg.preview_table.item(24, 0), dlg.preview_table.ScrollHint.PositionAtCenter)
    stats["screenshot"] = screenshot(dlg, "03_m10c_process_library_matching.png")
    dlg.reject()
    return stats


def export(win, specs):
    outputs = []
    for ext, plugin in (("ls", "fanuc_ls"), ("mod", "abb_rapid"), ("jbi", "yaskawa_inform"),
                        ("md", None), ("json", None), ("csv", None)):
        dest = TARGET/f"LB5M_W024.{ext}"
        result = win.export_robot_program(dest, plugin) if plugin else win.export_process_report(dest)
        doc = result.text
        file = TARGET/result.filename
        assert file.read_bytes() == result.content
        if plugin:
            lines = re.findall(r"Pass (\d+) (\w+)", doc)
            assert lines == [(str(i), s.name.upper() if ext == "ls" else s.name) for i, s in enumerate(specs, 1)], lines
            for spec in specs:
                assert f"{spec.voltage_v:g}V {spec.current_a:g}A" in doc
                assert (f"Travel {spec.speed_mm_s:g} mm/sec" if ext == "ls" else f"{spec.speed_mm_s:g}mm/s") in doc
        elif ext == "md":
            assert all(s.name in doc for s in specs)
        else:
            rows = json.loads(doc)["welds"] if ext == "json" else [
                r for r in csv.DictReader(StringIO(doc)) if r["phase"] == "weld"]
            assert len(rows) == len(specs)
            for i, (r, s) in enumerate(zip(rows, specs)):
                assert r["pass_name"] == s.name and int(r["pass_index"]) == i
                assert all(float(r[k]) == getattr(s, k) for k in ("current_a", "voltage_v", "speed_mm_s"))
        outputs.append(dict(file=file.name, sha256=digest(file)))
    return outputs


def scan(win, p, g, k):
    p.setups = auto_split_double_sided_setups(p, g)
    activate_setup(p, "SETUP2")
    w = next(w for w in p.welds if w.name == "W024")
    assert w.enabled
    for seam in p.welds:
        seam.enabled = seam is w
    home = lifted_home(p, k, w)
    p.programs = [make_program(p, k.model, [w], home_joints=home)]
    win.set_project(p, prepared_geometry=g, prepared_kin=k)
    win.select("welds_root", None)
    dlg = ProcessLibraryDialog(win)
    dlg.default_thickness.setValue(FALLBACK)
    dlg.show()
    QTest.qWait(100)
    row, = dlg.selected_rows()
    assert row.thickness_source == DEFAULTED and row.thickness_mm == FALLBACK and row.position == "PB/2F"
    dlg.apply_button.click()
    assert dlg.applied.applied_weld_ids == (w.id,)
    process = process_for(p, w)
    assert [s.name for s in process.passes] == ["Root", "Fill", "Cap"]
    with BytesIO() as f:
        save_project(p, f)
        assert load_project(f) == p
    start = monotonic()
    win.actions_by_key["scan"].trigger()
    while win.station.busy and monotonic()-start < 480:
        QApplication.processEvents()
        sleep(.025)
    solved = win.station.solved
    assert solved is not None, win.log_box.toPlainText()[-600:]
    result = dict(setup=p.active_setup_id, weld=w.name, length_mm=w.length, home_deg=list(home),
                  process=process.name, position=row.position, thickness_source=row.thickness_source,
                  thickness_mm=row.thickness_mm, estimated_time_s=row.estimated_time_s,
                  status=solved.status, samples=len(solved.frames), errors=solved.report.code_counts,
                  duration_s=solved.duration_s, elapsed_s=monotonic()-start, in_memory_roundtrip=True,
                  passes=[dict(name=s.name, current_a=s.current_a, voltage_v=s.voltage_v, speed_mm_s=s.speed_mm_s)
                          for s in process.passes])
    print(result, flush=True)
    assert fully_clear(solved)
    assert [(s.weld_id, s.pass_index) for s in solved.program.segments if s.phase == "weld"] == [
        (w.id, i) for i in range(3)]
    result["exports"] = export(win, process.passes)
    win.select("setting", process)
    win.actions_by_key["show_frames"].setChecked(False)
    win.actions_by_key["show_reach"].setChecked(False)
    win.resizeDocks([win.left, win.right], [318, 766], Qt.Horizontal)
    win.resizeDocks([win.bottom], [285], Qt.Vertical)
    times = [f.t_s for f in solved.frames if f.phase == "weld"]
    win.station.timeline.seek(times[len(times)//2])
    QTest.qWait(180)
    v = win.viewport
    v.fit_workcell(win.station.view.world_points(), (1.55, -4., 2.3))
    v.renderer.ResetCameraClippingRange()
    v.render()
    win.tabs.setCurrentIndex(0)
    win.log(f"船舶工艺匹配    ·    4-LB5M.STEP    /    SETUP2    /    W024    ·    {process.name}    ·    "
            f"{row.thickness_source} {row.thickness_mm:g} mm")
    win.log(f"仅 W024    ·    Root / Fill / Cap    ·    预计焊时 {row.estimated_time_s:.2f} s    ·    "
            f"F8 {solved.status}    ·    {len(solved.frames)} 站    ·    总节拍 {solved.duration_s:.2f} s")
    for title, group in zip(("已导出程序", "已导出报表"), (result["exports"][:3], result["exports"][3:])):
        win.log(title+"    ·    "+"    /    ".join(f["file"] for f in group))
    win.log(NOTICE+"，严禁直接上机。")
    win.log_box.verticalScrollBar().setValue(win.log_box.verticalScrollBar().maximum())
    result["screenshot"] = screenshot(win, "03b_m10c_applied_multipass_clear.png")
    return result


def main():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    TARGET.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    win.resize(1860, 1220)
    p, g, k, data = prepare(LB)
    try:
        p.name = "LB5M"
        place_gantry_inverted_workcell(p, g, k, gantry_height_mm=2020., gantry_lateral_mm=-800.)
        library = load_builtin_process_library()
        data.update(library_entries=len(library.entries), custom=check_custom(library), safety=NOTICE,
                    scope="全部识别焊缝匹配；仅 SETUP2 W024 全段三道焊执行整机采样复验。16 mm 为回退，非实测。",
                    limitations="合并网格非水密。未验证实体翻身、连续扫掠、实际摆动、焊接质量或现场控制器。")
        win.set_project(p, prepared_geometry=g, prepared_kin=k)
        win.show()
        QTest.qWait(200)
        data["inventory"] = inventory(win, p, g, library)
        data["scan"] = scan(win, p, g, k)
    finally:
        data["sha256_after"] = digest(LB)
        assert data["sha256_before"] == data["sha256_after"]
        win.modified(False)
        win.close()
    path = OUT/"verify_m10c_process_library.json"
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(path)


if __name__ == "__main__":
    main()
