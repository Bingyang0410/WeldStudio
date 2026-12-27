"""Paired export tests. Only generated geometry and the bundled demo arm."""
from copy import deepcopy
import csv
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
from PySide6.QtCore import Qt

from weldstudio.app import export_dialog
from weldstudio.app.main_window import MainWindow
from weldstudio.app.workcell_wizard import WorkcellSpec, prepare_workcell
from weldstudio.core.models import (IDENTITY, PassSpec, PE_ARM_INTERFERENCE, PE_SADDLE_GAP, Positioner,
                                    PositionerAxis, WeldError, WeldPoint, WeldSeam)
from weldstudio.export import (build_dual_ir, export_dual_program, export_dual_report,
                               export_program, require_dual_exportable)
from weldstudio.export.report import export_report
from weldstudio.trajectory.dual_plan import plan_dual_program

BRANDS = {"fanuc_ls": ("_ARM", "ls"), "abb_rapid": ("_ROB", "mod"), "yaskawa_inform": ("_R", "jbi")}
FORMATS = ("md", "json", "csv")


def cell(case):
    rail = case == "rail"
    mode = "dual_gantry_inverted" if rail else "dual_floor_opposed"
    project, _, chains, _ = prepare_workcell(None, WorkcellSpec(layout_mode=mode, gantry_lateral_mm=-260.))
    for sign in (1, -1):
        if rail:
            x, y, z, direction = -350*sign, 0, 80, 1
        elif case == "center":
            x, y, z, direction = 0, -4*sign, 100, sign
        else:
            x, y, z, direction = 0, -160*sign, 180, sign
        approach = np.array((0., -1. if rail else 0., 1.))
        points = [WeldPoint((x+direction*i, y, z), (direction, 0., 0.)) for i in (-30, 30)]
        project.welds.append(WeldSeam(f"缝 {sign}", points, tuple(approach/np.linalg.norm(approach)),
                                      work_angle_deg=70 if rail else 45))
    return project, chains


@pytest.fixture(scope="module", params=("center", "rail"))
def pair(request):
    p, chains = cell(request.param)
    raw = plan_dual_program(p, chains, resolve_conflicts=False)
    solved = plan_dual_program(p, chains)
    assert raw.status == "COLLISION" and raw.code_counts[PE_SADDLE_GAP if p.positioners else PE_ARM_INTERFERENCE]
    assert solved.status == "CLEAR" and len(solved.sync_barriers) == 1
    return p, raw, solved


def unsafe(fn, *args, **kwargs):
    with pytest.raises(WeldError) as err:
        fn(*args, **kwargs)
    assert err.value.code == "ERR_EXPORT_UNSAFE"


def denied(p, d):
    unsafe(require_dual_exportable, p, d)
    for plugin in BRANDS:
        unsafe(export_dual_program, plugin, p, d)
    for fmt in FORMATS:
        unsafe(export_dual_report, p, d, fmt=fmt)


def test_pure_import():
    subprocess.run([sys.executable, "-c", "import sys, weldstudio.export, weldstudio.export.dual\n"
                    "assert not any(k.startswith(('PySide6','vtk','pyvista')) for k in sys.modules)"], check=True)


def test_export_denied(pair):
    p, raw, d = pair
    for fail in (None, raw, replace(raw, status="CLEAR", conflicts=(), code_counts={}),
                 replace(d, cancelled=True), replace(d, conflicts=raw.conflicts),
                 replace(d, code_counts=raw.code_counts), replace(d, sample_times_s=(0., d.duration_s)),
                 replace(d, assignment=replace(d.assignment, unassigned_weld_ids=(p.welds[0].id,)))):
        denied(p, fail)
    edited = deepcopy(p)
    edited.welds[0].work_angle_deg += 1.
    denied(edited, d)
    for plugin in BRANDS:
        unsafe(export_dual_program, plugin, p, d, allow_unsafe=True)
        unsafe(export_program, plugin, p, raw.arm_trajectories[d.robot_ids[0]], allow_unsafe=True)
    unsafe(export_report, p, raw.arm_trajectories[d.robot_ids[0]])
    ir = build_dual_ir(p, d)
    unsafe(export_dual_report, p, d, replace(ir, speedup_ratio=100.))
    unsafe(export_dual_report, p, raw, ir)


def test_incomplete_coverage():
    p, chains = cell("sides")
    subset = plan_dual_program(p, chains, welds=p.welds[:1])
    assert subset.status == "CLEAR"
    denied(p, subset)
    for pt in p.welds[1].points:
        pt.xyz = (pt.xyz[0]+12000, *pt.xyz[1:])
    d = plan_dual_program(p, chains)
    assert d.assignment.unassigned_weld_ids == (p.welds[1].id,)
    denied(p, d)


def test_mutated_verification_or_fk(pair):
    p, _, d = pair
    rid = d.robot_ids[1]
    arm = d.arm_trajectories[rid]
    barrier, = d.sync_barriers
    for barriers in ((), (barrier, barrier), (replace(barrier, wait_end_s=barrier.wait_end_s+.0001),)):
        denied(p, replace(d, sync_barriers=barriers))
    denied(p, replace(d, arm_trajectories={**d.arm_trajectories, rid: replace(arm, cancelled=True)}))
    for delta in (float("nan"), .01, 8e-7):
        # Last case passes an elementwise check, but exceeds the Euclidean FK threshold.
        samples = list(arm.report.samples)
        matrix = np.asarray(samples[-1].matrix).reshape(4, 4).copy()
        matrix[:3, 3] += delta
        samples[-1] = replace(samples[-1], matrix=tuple(matrix.flat))
        bad = replace(arm, report=replace(arm.report, samples=samples))
        denied(p, replace(d, arm_trajectories={**d.arm_trajectories, rid: bad}))
    changed = deepcopy(d)
    changed.arm_trajectories[rid].frames[-1].tcp_matrix[1, 3] += .5
    denied(p, changed)
    if p.positioners:
        changed = deepcopy(d)
        changed.arm_trajectories[rid].frames[1].positioner_joints[arm.carrier.pos.id] = (float("inf"),)
        denied(p, changed)
        denied(p, replace(d, observed_min_saddle_gap_mm=d.min_saddle_gap_mm-1.))


def rail_values(plugin, text):
    if plugin == "fanuc_ls":
        return re.findall(r"GP2:\s*UF : 0, UT : 0,\s*J1 = ([-\d.]+) mm", text)
    if plugin == "abb_rapid":
        return re.findall(r"CONST robtarget p\d+ := .*\[([-\d.]+)(?:,9E9){5}\]\];", text)
    assert "///GROUP1 RB1,ST1" in text
    return re.findall(r"^EC\d{5}=([-\d.]+)\r?$", text, re.M)


@pytest.mark.parametrize("plugin", BRANDS)
def test_point_handshake_and_axis(pair, plugin):
    p, _, d = pair
    prefix, ext = BRANDS[plugin]
    barrier, = d.sync_barriers
    result = export_dual_program(plugin, p, d, program_name="SAMPLE_LONG")
    ir = build_dual_ir(p, d, plugin_id=plugin)
    assert result.sync_barriers == d.sync_barriers and tuple(result.arm_results.values()) == result.files
    assert result.metadata["point_count"] == sum(len(arm.frames) for arm in d.arm_trajectories.values())
    for slot, rid in enumerate(d.robot_ids, 1):
        arm, path = d.arm_trajectories[rid], ir.arm_irs[rid]
        out = result.arm_results[rid]
        text = out.text
        assert out.filename == f"SAMPLE_LONG{prefix}{slot}.{ext}"
        assert out.is_complete and out.content == text.encode("ascii") == text.encode(out.encoding)
        assert all(note in text[:1500] for note in ("OFFLINE", "DO NOT RUN", "E-STOP", "RAIL HARD LIMITS",
                                                   "LIGHT CURTAINS", "I/O", "WIRE FEEDER", "DRESS PACK"))
        assert len(path.points) == out.metadata["point_count"] == len(arm.frames)
        event, = ir.arm_sync_events[rid]
        n = event.point_index
        point = path.points[n-1]
        wait = rid == barrier.waiting_robot_id
        assert event.signal_num == 101 and event.partner_slot == 3-slot
        assert event.wait_s == barrier.wait_end_s-barrier.wait_start_s
        assert point.t_s == barrier.wait_end_s == arm.frames[n-1].t_s
        assert (point.phase == "sync_wait") == wait
        if wait:
            assert point.motion_type == "joint"
        if plugin == "abb_rapid":
            assert event.role == "rendezvous" and text.startswith(f"MODULE SAMPLE_LONG_ROB{slot}\r\n")
            assert 'PERS tasks sync_tasks{2} := [["T_ROB1"],["T_ROB2"]];' in text
            assert "VAR syncident sync1;" in text
            command = "WaitSyncTask sync1, sync_tasks;"
            motion = f"MoveAbsJ j{n}," if point.motion_type == "joint" else f"MoveL p{n},"
        else:
            assert event.role == ("wait" if wait else "signal")
            assert out.metadata["program_name"] == f"SAMPLE_{slot}"
            if plugin == "fanuc_ls":
                assert text.startswith(f"/PROG  SAMPLE_{slot}\r\n")
                command = "WAIT DI[101]=ON" if wait else "DO[101]=PULSE,0.5sec"
                motion = f"P[{n}] "
            else:
                assert f"//NAME SAMPLE_{slot}\r\n" in text
                command = "WAIT IN#(101)=ON" if wait else "DOUT OT#(101) ON"
                motion = f" C{n-1:05d} "
                assert wait or "RESET" in text
        assert text.count(command) == 1
        assert motion in "\n".join(text.split(command)[0].splitlines()[-4:])
        if p.positioners:
            axis = arm.carrier.pos.id
            assert path.external_units == {axis: ("mm",)}
            expected = [f.positioner_joints[axis][0] for f in arm.frames]
            actual = list(map(float, rail_values(plugin, text)))
            assert len(expected) == len(actual) and max(abs(np.subtract(expected, actual))) < 1e-6
        else:
            assert not path.external_units


def test_own_slide_precedes_shared_axis_in_all_alternate_modes():
    p, chains = cell("rail")
    placement = list(IDENTITY)
    placement[3] = 5000.
    # A shared turntable stored before the slides must not displace either slide's first channel.
    p.positioners.insert(0, Positioner("turntable", tuple(placement), id="shared",
                                      axes=[PositionerAxis("revolute", home=-11.25)]))
    d = plan_dual_program(p, chains)
    ir = build_dual_ir(p, d)
    for i, rid in enumerate(d.robot_ids, 1):
        arm = ir.arm_irs[rid]
        assert list(arm.external_units.items()) == [(f"gantry_track_{i}", ("mm",)), ("shared", ("deg",))]
        assert all(pt.positioner_joints["shared"] == (-11.25,) for pt in arm.points)
    for plugin, mode in (("fanuc_ls", "joint"), ("abb_rapid", "joint"), ("yaskawa_inform", "pulse")):
        result = export_dual_program(plugin, p, d, pose_mode=mode)
        for rid, f in result.arm_results.items():
            arm = d.arm_trajectories[rid]
            expected = [frame.positioner_joints[arm.carrier.pos.id][0] for frame in arm.frames]
            if plugin == "fanuc_ls":
                regex = r"GP2:\s*UF : 0, UT : 0,\s*J1 = ([-\d.]+) mm, J2 = -11.250000 deg"
            elif plugin == "abb_rapid":
                regex = r"CONST jointtarget j\d+ := .*\[([-\d.]+),-11.250000000,9E9"
            else:
                regex = r"^EC\d{5}=([-\d.]+),-11.250000"
            values = re.findall(regex, f.text, re.M)
            assert len(values) == len(expected) and max(abs(np.array(values, float)-expected)) < 1e-6


def test_parked_arm():
    p, chains = cell("sides")
    p.welds[1].enabled = False
    d = plan_dual_program(p, chains)
    idle = d.robot_ids[1]
    ir = build_dual_ir(p, d)
    assert not d.sync_barriers and not ir.arm_sync_events[idle]
    home, = ir.arm_irs[idle].points
    assert home.phase == "home" and home.motion_type == "joint" and home.t_s == 0
    for plugin, cmd, end in (("fanuc_ls", "J P[1]", "/END"), ("abb_rapid", "MoveAbsJ j1,", "ENDMODULE"),
                             ("yaskawa_inform", "MOVJ C00000", "END")):
        f = export_dual_program(plugin, p, d).files[1]
        assert f.metadata["point_count"] == 1 and cmd in f.text and f.text.strip().endswith(end)
        assert "SYNC " not in f.text and "WaitSyncTask" not in f.text
    data = json.loads(export_dual_report(p, d, fmt="json").text)
    assert data["arm_times_s"][idle] == 0 and len(data["welds"]) == 1


def test_report_timing_and_barriers(pair):
    p, _, d = pair
    ir = build_dual_ir(p, d)
    results = {fmt: export_dual_report(p, d, ir, fmt=fmt) for fmt in FORMATS}
    for result in results.values():
        assert result.content == result.text.encode("utf8")
        assert "严禁直接上机" in result.text and "weldstudio/dual-report/1" in result.text
    data = json.loads(results["json"].text)
    assert data["report-schema"] == "weldstudio/dual-report/1"
    assert data["layout_mode"] == ("dual_gantry_inverted" if p.positioners else "dual_floor_opposed")
    assert data["workstation"]["fixtures"] == [f.name for f in p.fixtures]
    assert data["arm_times_s"] == {rid: a.duration_s for rid, a in d.arm_trajectories.items()}
    assert data["source_status"] == "CLEAR" and all(a["source_status"] == "CLEAR" for a in data["arms"])
    for key in ("duration_s", "single_arm_reference_s", "speedup_ratio", "min_clearance_mm",
                "min_saddle_gap_mm", "observed_min_saddle_gap_mm"):
        assert data[key] == getattr(d, key)
    assert data["balance_ratio"] == d.assignment.balance_ratio
    assert data["mirror_pair_count"] == len(d.assignment.mirror_pairs)
    b, = d.sync_barriers
    row, = data["sync_barriers"]
    assert row["sync_id"] == data["sync_count"] == 1
    assert row["waiting_robot_id"] == b.waiting_robot_id and row["releasing_robot_id"] == b.releasing_robot_id
    assert row["reason_zh"] == b.reason_zh and row["wait_s"] == data["total_wait_s"] == b.wait_end_s-b.wait_start_s
    assert b.reason_zh in results["md"].text and f"{d.speedup_ratio:.6f}×" in results["md"].text
    rows = list(csv.DictReader(StringIO(results["csv"].text)))
    assert sum(int(r["point_count"]) for r in rows) == data["point_count"]
    assert {r["arm_slot"] for r in rows} == {"Arm-1", "Arm-2"}
    assert all(r["robot_name"] and float(r["duration_s"]) == d.duration_s for r in rows)
    assert sorted(r["sync_event"] for r in rows if r["sync_event"]) == ["signal", "wait"]


def test_multipass_and_csv_formula_protection():
    p, chains = cell("sides")
    p.name, p.welds[0].name, p.welds[1].group = "=1+2", "  +cmd", "@分组"
    p.welds[0].robot_id = p.robots[0].id
    p.settings[0].passes = (PassSpec("底层", speed_mm_s=10), PassSpec("盖面", height_offset_mm=2, voltage_v=24))
    d = plan_dual_program(p, chains)
    data = json.loads(export_dual_report(p, d, fmt="json").content)
    assert {w["ownership"] for w in data["welds"]} == {"手动", "自动"}
    for w in data["welds"]:
        base, cover = w["passes"]
        assert w["position_code"] and w["length_mm"] == 60
        assert base["speed_mm_s"] == 10 and cover["voltage_v"] == 24 and cover["height_offset_mm"] == 2
    rows = list(csv.DictReader(StringIO(export_dual_report(p, d, fmt="csv").text)))
    assert all(r["project_name"] == "'=1+2" for r in rows)
    assert any(r["weld_name"] == "'  +cmd" for r in rows) and any(r["group"] == "'@分组" for r in rows)
    assert {r["pass_name"] for r in rows if r["phase"] == "weld"} == {"底层", "盖面"}
    assert "盖面" in export_dual_report(p, d).text


def test_desktop_export(qtbot, tmp_path, pair):
    p, raw, d = pair
    win = MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    qtbot.addWidget(win, before_close_func=lambda obj: obj.modified(False))
    win.set_project(deepcopy(p))
    win.show()
    unsafe(win.export_robot_program, tmp_path/"no.ls")
    unsafe(win.export_process_report, tmp_path/"no.json")
    win.station.show_dual_result(raw)
    for plugin, (_, ext) in BRANDS.items():
        unsafe(win.export_robot_program, tmp_path/f"bad.{ext}", plugin)
    for fmt in FORMATS:
        unsafe(win.export_process_report, tmp_path/f"bad.{fmt}")
    win.station.show_dual_result(d)
    unsafe(win.export_robot_program, tmp_path/"allow.ls", allow_unsafe=True)
    unsafe(win.export_process_report, tmp_path/"allow.md", allow_unsafe=True)
    assert not list(tmp_path.iterdir())
    dialog = export_dialog.ProgramOptions(win)
    assert dialog.plugins.count() == 4 and "成对" in dialog.windowTitle()
    assert dialog.plugins.findData("kuka_krl") >= 0
    for plugin, (suffix, ext) in BRANDS.items():
        dialog.plugins.setCurrentIndex(dialog.plugins.findData(plugin))
        assert suffix+"1" in dialog.note.text() and "同步握手" in dialog.note.text()
        result = win.export_robot_program(tmp_path/f"job.{ext}", plugin)
        for slot, f in enumerate(result.files, 1):
            path = tmp_path/f"job{suffix}{slot}.{ext}"
            assert path.read_bytes() == f.content and f.filename == path.name
            assert str(path) in win.log_box.toPlainText()
    for fmt in FORMATS:
        path = tmp_path/f"summary.{fmt}"
        report = win.export_process_report(path)
        assert path.read_bytes() == report.content and str(path) in win.log_box.toPlainText()
    assert len(list(tmp_path.iterdir())) == 9
    logs = win.log_box.toPlainText()
    assert all(note in logs for note in ("同步屏障 1", "WaitSyncTask", "联合工艺报表", "严禁直接上机"))
    win.project.welds[0].enabled = False
    unsafe(win.export_robot_program, tmp_path/"changed.ls")
    unsafe(win.export_process_report, tmp_path/"changed.json")
    assert len(list(tmp_path.iterdir())) == 9


@pytest.mark.parametrize("existing", (True, False))
def test_second_commit_failure_rolls_back(tmp_path, monkeypatch, existing):
    paths = (tmp_path/"a.ls", tmp_path/"b.ls")
    if existing:
        for path in paths:
            path.write_bytes(b"original")
    save_file = export_dialog.QSaveFile

    class FailSecond(save_file):
        def commit(self):
            if Path(self.fileName()) == paths[1]:
                self.cancelWriting()
                return False
            return super().commit()

    monkeypatch.setattr(export_dialog, "QSaveFile", FailSecond)
    from types import SimpleNamespace
    with pytest.raises(OSError, match="回滚"):
        export_dialog._commit_pair(paths, (SimpleNamespace(content=b"new"),)*2)
    if existing:
        assert all(path.read_bytes() == b"original" for path in paths)
    else:
        assert not list(tmp_path.iterdir())
