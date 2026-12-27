"""Offline 3a acceptance. Parse listing structure independently of the writers."""
from copy import deepcopy
import csv
from dataclasses import replace
from datetime import datetime
from io import StringIO
import json
import re
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from weldstudio import EXAMPLES
from weldstudio.core.models import PE_COLLISION, PE_JOINT_LIMIT, PE_NOT_CHECKED, WeldError
from weldstudio.core.project_io import load_project
from weldstudio.export import (
    ExportResult, build_ir, discover_plugins, export_program, get_plugin, list_plugins, register_plugin,
)
from weldstudio.export import base
from weldstudio.export.ir import matrix_to_xyz_wpr, xyz_wpr_to_matrix
from weldstudio.export.report import CSV_FIELDS, export_report
from weldstudio.robot.urdf_loader import load_urdf
from weldstudio.trajectory.plan import plan_program


def cell():
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    m = p.robots[0]
    return p, m, load_urdf(m, p.assets)


@pytest.fixture(scope="module")
def clear():
    p, m, k = cell()
    s = plan_program(p, m, k, p.welds, program=p.programs[0])
    assert s.status == "CLEAR" and len(s.frames) == 42
    return p, s


@pytest.fixture(scope="module")
def blocked():
    p, m, k = cell()
    p.welds[0].work_angle_deg = 45.
    solved = plan_program(p, m, k, p.welds, joint_limits={"J2": (-45., 150.)})
    assert solved.report.code_counts == {PE_COLLISION: 45, PE_JOINT_LIMIT: 51}
    return p, solved


def test_clear_ir_and_user_frame(clear):
    project, solved = clear
    world_user = xyz_wpr_to_matrix([50, -20, 100], [40, 13, -33])
    ir = build_ir(*clear, user_frame_matrix=world_user, uframe_num=4, utool_num=2)
    assert not ir.unsafe and not ir.warnings and ir.source_status == "CLEAR"
    assert ir.frame_ref.uframe_num == 4 and ir.frame_ref.utool_num == 2
    assert ir.robot_name == "weld6_demo" and ir.program_id == solved.program.id
    assert [pt.index for pt in ir.points] == list(range(1, 43))
    assert [pt.index for pt in ir.points if pt.arc_event != "none"] == [9, 39]
    assert ir.points[8].arc_event == "start" and ir.points[38].arc_event == "end"
    assert ir.points[8].process.voltage_v == project.settings[0].voltage_v
    for pt, f in zip(ir.points, solved.frames, strict=True):
        assert pt.joints_deg == f.joints_deg and pt.positioner_joints == f.positioner_joints
        assert pt.motion_type == ("joint" if f.phase in ("home", "transition", "park") else "linear")
        pose = xyz_wpr_to_matrix(pt.tcp_xyz_mm, pt.tcp_wpr_deg)
        assert np.max(abs(pose-pt.tcp_matrix)) <= 1e-6
        assert np.max(abs(world_user @ pose-f.tcp_matrix)) <= 1e-6


@pytest.mark.parametrize("pitch", [-90, 90, -89.9999999999, 89.9999999, 42., 143.])
def test_wpr_poles_and_extrinsic_xyz(pitch):
    expected = np.eye(4)
    expected[:3, 3] = [1, 2, 3]
    expected[:3, :3] = Rotation.from_euler("ZYX", [31., pitch, -77.], degrees=True).as_matrix()
    xyz, wpr = matrix_to_xyz_wpr(expected)
    assert np.max(abs(expected-xyz_wpr_to_matrix(xyz, wpr))) <= 1e-6
    if abs(pitch) == 90:
        assert wpr[2] == 0.


def test_two_welds_schedules_and_weave():
    p, m, k = cell()
    second = deepcopy(p.welds[0])
    second.name, second.id = "W002", "second"
    p.settings.append(replace(p.settings[0], name="MIG", voltage_v=25., speed_mm_s=15., weave=True))
    second.settings["weld_process"] = "MIG"
    p.welds.append(second)
    s = plan_program(p, m, k, p.welds)
    ir = build_ir(p, s)
    assert len(ir.weld_summaries) == 2
    assert [(pt.weld_name, pt.arc_event) for pt in ir.points if pt.arc_event != "none"] == [
        ("W001", "start"), ("W001", "end"), ("W002", "start"), ("W002", "end")]
    ls = export_program("fanuc_ls", p, s).text
    assert ls.count("Arc Start[") == ls.count("Arc End[") == 2
    assert ls.count("Weave Sine[2]") == ls.count("Weave End") == 1
    assert ls.index("Arc Start[2]") < ls.index("Weave Sine[2]") < ls.index("Weave End") < ls.index("Arc End[2]")
    assert "25V 160A" in ls and "15mm/sec" in ls


def test_unsafe_gate_and_explicit_draft(blocked):
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        build_ir(*blocked)
    for plugin in list_plugins():
        with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
            export_program(plugin.plugin_id, *blocked)
        if plugin.plugin_id == "kuka_krl":
            with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
                export_program(plugin.plugin_id, *blocked, allow_unsafe=True)
            continue
        draft = export_program(plugin.plugin_id, *blocked, allow_unsafe=True)
        assert "!!! UNSAFE DRAFT !!!" in draft.text and "PE_JOINT_LIMIT=51" in draft.text
        assert draft.metadata["unsafe"] and "PE_COLLISION=45" in draft.warnings[0]
    ir = build_ir(*blocked, allow_unsafe=True)
    assert ir.unsafe and ir.code_counts[PE_COLLISION] == 45
    assert "PE_JOINT_LIMIT" in export_report(*blocked, ir).text
    with pytest.raises(WeldError, match="ERR_EXPORT_OPTION"):
        build_ir(*blocked, allow_unsafe="False")


def test_cancel_or_missing_pose_never_exported(clear):
    p, m, k = cell()
    cancelled = plan_program(p, m, k, p.welds, cancel_check=lambda: True)
    assert cancelled.cancelled and PE_NOT_CHECKED in cancelled.report.code_counts
    original = clear[1]
    gap = replace(original, frames=(replace(original.frames[0], joints_deg=None), *original.frames[1:]))
    for s in (cancelled, gap, replace(original, cancelled=True), None):
        for allow in (False, True):
            with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
                build_ir(p, s, allow_unsafe=allow)
            with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
                export_program("fanuc_ls", p, s, allow_unsafe=allow)


def test_soft_limit_alone_and_corrupt_pose_rejected(clear):
    p, m, k = cell()
    warning = plan_program(p, m, k, p.welds, joint_limits={"J2": (-42., 150.)})
    assert warning.status == "WARNING" and not warning.report.conflicts
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_report(p, warning)
    s = clear[1]
    tampered = replace(s.frames[0], tcp_matrix=np.eye(4))
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        build_ir(p, replace(s, frames=(tampered, *s.frames[1:])))
    p.cell.tcp_matrix = tuple(np.eye(4).ravel().tolist())
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        build_ir(p, s)


@pytest.mark.parametrize("mode", ["cartesian", "joint"])
def test_fanuc_listing_roundtrip_and_indices(clear, mode):
    options = dict(program_name="123 中文\n/END;long-name", pose_mode=mode, uframe_num=5,
                   utool_num=3, timestamp=datetime(2026, 12, 23, 17, 19, 22))
    result = export_program("fanuc_ls", *clear, **options)
    assert result == export_program("fanuc_ls", *clear, **options)
    assert result.content.decode("ascii") == result.text and result.is_complete
    assert result.text.endswith("/END\r\n") and result.text.count("/END") == 1
    assert re.fullmatch(r"^[A-Z][A-Z0-9_]{0,7}\.ls", result.filename)
    assert result.text.startswith("/PROG  "+result.filename[:-3]+"\r\n")
    attr, body = result.text.split("/MN\r\n")
    mn, pos = body.split("/POS\r\n")
    assert "/ATTR" in attr and "/APPL" in attr and "ARC Welding Equipment" in attr
    assert "DEFAULT_GROUP = 1,1,*,*,*" in attr and attr.count("26-12-23  TIME 17:19:22") == 2
    for key in ("OWNER", "COMMENT", "PROG_SIZE", "CREATE", "MODIFIED", "FILE_NAME", "VERSION",
                "LINE_COUNT", "MEMORY_SIZE", "PROTECT", "TCD", "DEFAULT_GROUP", "CONTROL_CODE"):
        assert key in attr
    lines = mn.splitlines()
    assert len(lines) == int(re.search(r"LINE_COUNT\s*=\s*(\d+)", attr)[1]) == result.metadata["line_count"]
    assert [int(line.split(":")[0]) for line in lines] == list(range(1, len(lines)+1))
    assert all(line.endswith(" ;") for line in lines)
    assert "WeldStudio sampled" in mn and "DO NOT RUN" in mn and "UNSAFE DRAFT" not in mn
    assert "UFRAME_NUM=5" in mn and "UTOOL_NUM=3" in mn
    assert "J P[1] 20% FINE" in mn and "L P[9] 12mm/sec FINE" in mn
    assert mn.index("P[9]") < mn.index("Arc Start[1]") < mn.index("P[10]")
    assert mn.index("P[39]") < mn.index("Arc End[1]") < mn.index("P[40]")
    assert "WAIT 0.3(sec)" in mn and "WAIT 0.5(sec)" in mn and "Weave" not in mn
    refs = [int(i) for i in re.findall(r"P\[(\d+)\]", mn)]
    blocks = re.findall(r"P\[(\d+)\]\{(.*?)\};", pos, re.S)
    assert refs == list(range(1, 43)) == [int(i) for i, _ in blocks]
    for (_, block), frame in zip(blocks, clear[1].frames, strict=True):
        arm, table = block.split("GP2:")
        assert "GP1:" in arm and "UF : 5, UT : 3" in arm
        assert float(re.search(r"J1 = ([-.\d]+) deg", table)[1]) == frame.positioner_joints["A1"][0]
        if mode == "joint":
            assert "CONFIG" not in arm
            fields = re.findall(r"J([1-6]) = ([-.\d]+) deg", arm)
            assert [k for k, _ in fields] == list("123456")
            assert np.max(abs(np.array([float(v) for _, v in fields])-frame.joints_deg)) < 1e-6
        else:
            assert "CONFIG : 'N U T" in arm
            values = [float(re.search(rf"{k} = ([-.\d]+)", arm)[1]) for k in "XYZWPR"]
            assert np.max(abs(xyz_wpr_to_matrix(values[:3], values[3:])-frame.tcp_matrix)) < 1e-6


def test_no_external_axes_or_unrecognized_options():
    p, m, k = cell()
    p.positioners.clear()
    s = plan_program(p, m, k, p.welds)
    r = export_program("fanuc_ls", p, s)
    assert "GP2:" not in r.text and "DEFAULT_GROUP = 1,*,*,*,*" in r.text
    for invalid in (dict(pose_mode="oops"), dict(uframe_num=-1), dict(utool_num="1;"),
                    dict(timestamp="x\n/END"), dict(joint_speed_pct=101)):
        with pytest.raises(WeldError, match="ERR_EXPORT_OPTION"):
            export_program("fanuc_ls", p, s, **invalid)


def test_nonzero_positioner_and_weld_only_fields():
    p, m, k = cell()
    s = plan_program(p, m, k, p.welds, positioner_joints={"A1": [10.]})
    result = export_program("fanuc_ls", p, s, pose_mode="joint")
    external = [float(v) for v in re.findall(r"GP2:\s*UF : 0, UT : 0,\s*J1 = ([-.\d]+)", result.text)]
    assert external == pytest.approx([f.positioner_joints["A1"][0] for f in s.frames], abs=1e-6)
    assert external[0] == 0 and external[-1] == 10.


@pytest.mark.parametrize("plugin,suffix,tokens", [
    ("abb_rapid", ".mod", ("MODULE ", "robtarget", "jointtarget", "PROC main()", "MoveAbsJ", "MoveL",
                           "ArcLStart", "ArcLEnd", "ENDPROC", "ENDMODULE")),
    ("yaskawa_inform", ".jbi", ("/JOB", "//NAME", "//POS", "//INST", "NOP", "MOVJ", "MOVL",
                                 "ARCON", "ARCOF", "END")),
])
def test_complete_offline_formats(clear, plugin, suffix, tokens):
    result = export_program(plugin, *clear)
    assert result.is_complete and result.filename.endswith(suffix)
    assert "SKELETON" not in result.text and "DO NOT RUN" in result.text
    assert any("严禁直接上机" in message for message in result.warnings)
    assert all(t in result.text for t in tokens)


def test_registry_and_broken_entry_points(clear, monkeypatch):
    monkeypatch.setattr(base, "_plugins", base._plugins.copy())

    class Custom:
        plugin_id, display_name, file_extension, is_complete = "mock", "Mock", ".txt", False

        def process(self, ir, project, **options):
            text = f"{ir.program_id} {len(ir.points)}"
            return ExportResult("mock", "Mock", "test.txt", text.encode(), text, "utf8", False, (), {})

    def fail():
        raise ImportError("bad plugin")

    entries = [SimpleNamespace(name="bad", load=fail), SimpleNamespace(name="valid", load=lambda: Custom)]
    monkeypatch.setattr(base.metadata, "entry_points", lambda group: entries)
    assert len(discover_plugins(trusted={"bad"})) == 1
    assert {p.plugin_id for p in list_plugins()} == {"fanuc_ls", "abb_rapid", "yaskawa_inform", "kuka_krl"}
    assert not discover_plugins(trusted={"valid"})
    assert get_plugin("mock").display_name == "Mock"
    assert export_program("mock", *clear).text == "demo 42"
    with pytest.raises(WeldError, match="ERR_EXPORT_PLUGIN"):
        register_plugin(Custom)
    with pytest.raises(WeldError, match="ERR_UNKNOWN_PLUGIN"):
        export_program("unknown", *clear)


def test_reports(clear):
    ir = build_ir(*clear)
    raw = export_report(*clear, ir, fmt="json")
    data = json.loads(raw.content)
    assert data["report-schema"] == "weldstudio/report/1"
    assert data["source_status"] == "CLEAR" and data["code_counts"] == {}
    assert sum(row["point_count"] for row in data["segments"]) == 42
    assert sum(row["duration_s"] for row in data["segments"]) == pytest.approx(ir.duration_s)
    assert data["workstation"]["positioners"][0]["id"] == "A1"
    assert data["welds"][0]["current_a"] == 160 and not data["welds"][0]["weave"]
    md = export_report(*clear, ir, fmt=".md").text
    assert all(x in md for x in ("W001", "300", "68", "weld6_demo",
                                  "CLEAR", "工艺", "严禁直接上机", "retract", "25.917"))
    csv_file = export_report(*clear, ir, fmt="csv")
    assert b"\r\n" in csv_file.content and csv_file.content.decode("utf8") == csv_file.text
    rows = list(csv.DictReader(StringIO(csv_file.text, newline="")))
    assert len(rows) == 5 and all(tuple(r) == CSV_FIELDS and None not in r.values() for r in rows)
    assert rows[3]["weld_name"] == "W001" and rows[3]["speed_mm_s"] == "12.0"
    assert rows[3]["point_count"] == "31" and rows[3]["process_name"] == "默认"


@pytest.mark.parametrize("prefix", ["=", "+", "-", "@", " \t="])
def test_formula_safe_csv_and_quotes(clear, prefix):
    project = deepcopy(clear[0])
    project.welds[0].name = prefix+'SUM(1,2) "A"\r\n第二行'
    project.welds[0].group = "@tag"
    text = export_report(project, clear[1], fmt="csv").text
    rows = list(csv.DictReader(StringIO(text, newline="")))
    assert len(rows) == 5 and rows[3]["weld_name"] == "'"+project.welds[0].name
    assert rows[3]["group"] == "'@tag"


def test_ui_nonblocking_exports_and_refusals(qtbot, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QFileDialog
    from weldstudio.app.export_dialog import ProgramOptions
    from weldstudio.app.main_window import MainWindow

    def pump(condition):
        stop = monotonic()+12.
        while not condition():
            QApplication.processEvents()
            sleep(.01)
            assert monotonic() < stop

    w = MainWindow()
    qtbot.addWidget(w, before_close_func=lambda widget: widget.modified(False))
    w.setAttribute(Qt.WA_DontShowOnScreen, True)
    w.show()
    w.demo_robot()
    target = tmp_path/"demo.ls"
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        w.export_robot_program(target)
    w.station.start()
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        w.export_process_report(tmp_path/"pending.csv")
    pump(lambda: w.station.solved is not None)
    assert w.station.solved.status == "CLEAR"
    r = w.export_robot_program(target, pose_mode="joint", uframe_num=2, utool_num=5)
    assert target.read_bytes() == r.content and "J6 =" in r.text and "UTOOL_NUM=5" in r.text
    for fmt in ("md", "csv", "json"):
        path = tmp_path/("report."+fmt)
        result = w.export_process_report(path)
        assert path.read_bytes() == result.content and str(path) in w.log_box.toPlainText()
    assert w.tabs.currentIndex() == 0
    chooser = ProgramOptions(w)
    assert chooser.plugins.currentData() == "fanuc_ls"
    assert all("骨架" not in chooser.plugins.itemText(i) for i in (1, 2))
    chooser.plugins.setCurrentIndex(1)
    assert chooser.mode.isEnabled() and "ROBTARGET" in chooser.mode.currentText()
    monkeypatch.setattr(ProgramOptions, "exec", lambda self: 1)
    menu_file = tmp_path/"menu.ls"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(menu_file), ""))
    w.actions_by_key["export_robot"].trigger()
    assert menu_file.read_bytes().startswith(b"/PROG")
    w.properties.fields["work_angle_deg"].setValue(45.)
    pump(lambda: w.station.solved is not None)
    assert w.station.solved.status == "COLLISION"
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        w.export_robot_program(target, allow_unsafe=True)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        w.export_process_report(tmp_path/"blocked.json")
    assert not (tmp_path/"blocked.json").exists() and target.read_bytes() == r.content


def test_changed_geometry_cannot_reuse_old_clearance(clear):
    p = deepcopy(clear[0])
    s = clear[1]
    ir = build_ir(p, s)
    p.welds[0].work_angle_deg = 45.
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("fanuc_ls", p, s)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_report(p, s, ir)
    p.welds[0].work_angle_deg = 68.
    p.fixtures[0].envelope["size_mm"][0] += 20.
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        build_ir(p, s, allow_unsafe=True)


def test_inplace_program_edit_cannot_relabel_old_motion():
    p, m, k = cell()
    solved = plan_program(p, m, k, p.welds, program=p.programs[0])
    p.programs[0].segments[3].speed_mm_s *= 2.
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        build_ir(p, solved)
