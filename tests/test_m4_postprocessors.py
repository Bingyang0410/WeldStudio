"""Offline postprocessor contracts on the bundled URDF cell only."""
from copy import deepcopy
from dataclasses import replace
import re

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.verify_m4_postprocessors import read_inform, read_ls, read_rapid
from weldstudio import EXAMPLES
from weldstudio.app.pass_editor import EXAMPLE
from weldstudio.core.models import WeldError
from weldstudio.core.project_io import load_project
from weldstudio.export import build_ir, export_program, get_plugin
from weldstudio.robot import load_robot
from weldstudio.trajectory.plan import plan_program

ABB, YAS, FANUC = "abb_rapid", "yaskawa_inform", "fanuc_ls"


def cell():
    return load_project(EXAMPLES/"demo_mvp2_cell.weldproj")


def plan(p, **options):
    m = p.robots[0]
    return plan_program(p, m, load_robot(m, p.assets), p.welds, **options)


@pytest.fixture(scope="module")
def clear():
    p = cell()
    solved = plan(p, positioner_joints={"A1": [10.]}, return_home=True)
    assert solved.status == "CLEAR"
    assert any(0 < f.positioner_joints["A1"][0] < 10 for f in solved.frames)
    return p, solved


@pytest.fixture(scope="module")
def passes():
    p = cell()
    p.settings[0].passes = EXAMPLE
    solved = plan(p)
    assert solved.status == "CLEAR"
    return p, solved


@pytest.fixture(scope="module")
def blocked():
    p = cell()
    p.welds[0].work_angle_deg = 45.
    solved = plan(p)
    assert solved.status == "COLLISION"
    return p, solved


@pytest.fixture(scope="module")
def cancelled():
    p = cell()
    solved = plan(p, cancel_check=lambda: True)
    assert solved.status == "NOT_CHECKED"
    return p, solved


def frame():
    m = np.eye(4)
    m[:3, :3] = Rotation.from_rotvec([.5, -.3, -3.5]).as_matrix()
    m[:3, 3] = [-101.2, 99., 22.25]
    return m


@pytest.mark.parametrize("plugin,mode", [(ABB, "cartesian"), (ABB, "joint"), (YAS, "cartesian"),
                                         (YAS, "pulse"), (FANUC, "cartesian")])
def test_frame_axis_and_pose_roundtrip(clear, plugin, mode):
    shared = dict(uframe_num=6, utool_num=4, user_frame_matrix=frame(), joint_speed_pct=37)
    options = dict(**shared, program_name="123注释\n/END;\r\n"+"x"*50,
                   timestamp="2026-12-23T10:20:33+08:00", pose_mode=mode)
    result = export_program(plugin, *clear, **options)
    assert result == export_program(plugin, *clear, **options)
    assert result.is_complete and result.text == result.content.decode("ascii")
    assert b"\n" not in result.content.replace(b"\r\n", b"")
    assert "DO NOT RUN" in result.text and "!!! UNSAFE" not in result.text
    assert result.text.count("/END") == (1 if plugin == FANUC else 0)
    ir = build_ir(*clear, **shared)
    if plugin == ABB:
        assert "2026-12-23 02:20:33" in result.text
        assert "9E9,9E9,9E9,9E9,9E9" in result.text
        data = read_rapid(result.text, ir, mode == "joint")
        assert any("构型" in w for w in result.warnings)
        if mode == "joint":
            assert data["jointtargets"] == len(ir.points) and "MoveL " not in result.text
        else:
            assert data["robtargets"] == len(ir.points) and "MoveL " in result.text
    elif plugin == YAS:
        assert "///DATE 2026/12/23 02:20" in result.text
        data = read_inform(result.text, ir, 1000. if mode == "pulse" else None)
        if mode == "pulse":
            assert "CALIBRATE" in result.text and any("脉冲" in w for w in result.warnings)
            assert re.search(r"^C00000=.*[1-9]", result.text, re.M)
    else:
        data = read_ls(result.text, ir)
    assert data["arc_pairs"] == 1 and data["weave_passes"] == 0


def test_inform_independent_scale_per_joint(clear):
    ratios = (1500.1, 999.5, 470., 1990., 450., 320.25)
    r = export_program(YAS, *clear, pose_mode="pulse", pulses_per_deg=ratios)
    assert r.metadata["pulses_per_deg"] == ratios
    read_inform(r.text, build_ir(*clear), ratios)


@pytest.mark.parametrize("ratio", [0, -3., float("nan"), float("inf"), True, "12", None,
                                   (1.,)*5, (1.,)*7, (1., 3., 4., 5., 6., 0.), 1e300])
def test_inform_bad_calibration(clear, ratio):
    with pytest.raises(WeldError, match="ERR_EXPORT_OPTION"):
        export_program(YAS, *clear, pose_mode="pulse", pulses_per_deg=ratio)


@pytest.mark.parametrize("plugin,bad", [(ABB, dict(pose_mode="pulse")), (YAS, dict(pose_mode="joint")),
                                       (ABB, dict(utool_num=0)), (YAS, dict(uframe_num=-1)),
                                       (ABB, dict(timestamp="bad")), (YAS, dict(timestamp=True)),
                                       (ABB, dict(pulses_per_deg=1000.)), (YAS, dict(typo=True))])
def test_invalid_options(clear, plugin, bad):
    with pytest.raises(WeldError, match="ERR_EXPORT_OPTION"):
        export_program(plugin, *clear, **bad)


def test_no_station():
    p = cell()
    p.positioners.clear()
    solved = plan(p)
    ir = build_ir(p, solved)
    mod = export_program(ABB, p, solved).text
    jbi = export_program(YAS, p, solved).text
    assert "[9E9,9E9,9E9,9E9,9E9,9E9]" in mod
    assert "EC00000" not in jbi and "ST1" not in jbi
    read_rapid(mod, ir)
    read_inform(jbi, ir)


def test_six_ordered_external_axes_then_overflow(clear):
    ir = build_ir(*clear)
    units = {"Z": ("mm", "deg"), "A": ("deg",)*4}
    points = tuple(replace(pt, positioner_joints={"A": (1., 2., 3., 4.), "Z": (-5.6, 7.8)}) for pt in ir.points)
    combined = replace(ir, external_units=units, points=points)
    read_rapid(get_plugin(ABB).process(combined, None).text, combined)
    read_inform(get_plugin(YAS).process(combined, None).text, combined)
    with pytest.raises(WeldError, match="ERR_EXPORT_OPTION"):
        get_plugin(ABB).process(replace(combined, external_units={**units, "B": ("deg",)}), None)


@pytest.mark.parametrize("plugin", [ABB, YAS])
def test_multi_arc_pairing_and_weave(passes, plugin):
    ir = build_ir(*passes)
    r = export_program(plugin, *passes)
    assert [s["number"] for s in r.metadata["schedules"]] == [1, 2, 3]
    assert re.findall(r"Pass (\d \w+)", r.text) == ["1 Root", "2 Fill", "3 Cap"]
    assert "Schedule 2: 23V 175A 10mm/s" in r.text and "Weave width 2.5 mm" in r.text
    data = (read_rapid if plugin == ABB else read_inform)(r.text, ir)
    assert data["arc_pairs"] == 3 and data["weave_passes"] == 1
    if plugin == ABB:
        assert r.text.count("WaitTime 0.300;") == r.text.count("WaitTime 0.500;") == 3
        assert r.text.count("PERS weavedata") == 1
        assert r.text.count("PERS welddata") == r.text.count("PERS seamdata") == 3
        assert r.text.count("\\Weave:=weave2") == sum(p.pass_index == 1 and p.phase == "weld" for p in ir.points)
    else:
        assert r.text.count("WVON WEV#(2)") == r.text.count("WVOF") == 1
        assert r.text.count("TIMER T=0.30") == r.text.count("TIMER T=0.50") == 3


@pytest.mark.parametrize("plugin", [ABB, YAS])
def test_repeated_schedule_and_single_sample(passes, plugin):
    ir = build_ir(*passes)
    summary = ir.weld_summaries[1]
    proc = replace(summary.process, pass_name="x\nEND\n非法", arc_start_s=0., arc_end_s=0.)
    point = replace(ir.points[summary.first_point-1], process=proc, arc_event="start_end")
    single = replace(ir, points=(replace(point, index=1), replace(point, index=2)),
                     weld_summaries=tuple(replace(summary, first_point=i, last_point=i, process=proc)
                                          for i in (1, 2)))
    result = get_plugin(plugin).process(single, None)
    assert len(result.metadata["schedules"]) == 1 and "x_END" in result.text
    assert "TIMER" not in result.text and "WaitTime" not in result.text
    data = (read_rapid if plugin == ABB else read_inform)(result.text, single)
    assert data["arc_pairs"] == data["weave_passes"] == 2


@pytest.mark.parametrize("plugin", [ABB, YAS, FANUC])
def test_export_safety(clear, cancelled, blocked, plugin):
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program(plugin, *blocked)
    for case in (blocked, clear):
        draft = export_program(plugin, *case, allow_unsafe=True)
        assert "!!! UNSAFE DRAFT !!!" in draft.text and draft.metadata["unsafe"]
    stale = deepcopy(clear[0])
    stale.settings[0].current_a += 1
    for unsafe in (True, False):
        for case in (cancelled, (stale, clear[1]), (clear[0], None)):
            with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
                export_program(plugin, *case, allow_unsafe=unsafe)


def test_desktop_modes_and_exports(qtbot, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QFileDialog
    from weldstudio.app.export_dialog import ProgramOptions
    from weldstudio.app.main_window import MainWindow

    w = MainWindow()
    qtbot.addWidget(w, before_close_func=lambda widget: widget.modified(False))
    w.setAttribute(Qt.WA_DontShowOnScreen)
    w.show()
    w.demo_robot()
    w.actions_by_key["scan"].trigger()
    qtbot.waitUntil(lambda: w.station.solved is not None, timeout=15000)
    assert w.station.solved.status == "CLEAR"
    dialog = ProgramOptions(w)
    qtbot.addWidget(dialog)
    for plugin, labels, mode in [(ABB, ["ROBTARGET", "JOINTTARGET"], "joint"),
                                 (YAS, ["RECTAN", "PULSE"], "pulse"), (FANUC, ["XYZWPR", "JOINT"], "joint")]:
        dialog.plugins.setCurrentIndex(dialog.plugins.findData(plugin))
        assert "骨架" not in dialog.plugins.currentText() and dialog.mode.isEnabled()
        assert [dialog.mode.itemText(i).split()[-1] for i in range(2)] == labels
        assert [dialog.mode.itemData(i) for i in range(2)] == ["cartesian", mode]
        assert dialog.mode.currentIndex() == 0
        dialog.mode.setCurrentIndex(1)
        assert dialog.ratio.isHidden() == (mode != "pulse")
        path = tmp_path/("EXPORT"+get_plugin(plugin).file_extension)
        result = w.export_robot_program(path, plugin, pose_mode=mode)
        assert result.content == path.read_bytes() and result.is_complete
        assert str(path) in w.log_box.toPlainText()
        with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
            w.export_robot_program(path, plugin, allow_unsafe=True)
        assert result.content == path.read_bytes()

    def choose(options):
        options.plugins.setCurrentIndex(options.plugins.findData(YAS))
        options.mode.setCurrentIndex(1)
        options.ratio.setValue(1250.)
        return 1

    dest = tmp_path/"typed.jbi"
    monkeypatch.setattr(ProgramOptions, "exec", choose)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(dest), ""))
    w.actions_by_key["export_robot"].trigger()
    read_inform(dest.read_bytes().decode("ascii"), build_ir(w.project, w.station.solved), 1250.)
