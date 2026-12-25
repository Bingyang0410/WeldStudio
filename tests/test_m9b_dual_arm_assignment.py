"""Dual assignment using only the bundled demo arm and synthetic world-space roots."""
from copy import deepcopy
from dataclasses import replace
import json
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QMenu

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.app.viewport import DISABLED, GOLD
from weldstudio.app.workcell_wizard import WorkcellSpec, prepare_workcell
from weldstudio.core.models import PassSpec, Project, WeldError, WeldPoint, WeldSeam
from weldstudio.core.project_io import load_project, save_project, validate_project
from weldstudio.robot.dual_arm import (
    DUAL_STRATEGIES, STRATEGY_MAKESPAN, STRATEGY_MIRROR, STRATEGY_SPATIAL,
    assess_dual_reach, assign_dual_welds, estimate_weld_time_s,
)
from weldstudio.robot.mount import replace_arm
from weldstudio.welds.editor import join_welds, split_weld, trim_weld


def cell(mode="dual_floor_opposed", **kw):
    p, _, arms, _ = prepare_workcell(None, WorkcellSpec(layout_mode=mode, **kw))
    return p, arms


def seam(name, x, y, z=220., length=60., approach=(0., 0., 1.), **kw):
    points = [WeldPoint((x+sign*length/2, y, z), (1., 0., 0.)) for sign in (-1, 1)]
    return WeldSeam(name, points, approach, id=name, **kw)


def test_pure_module():
    subprocess.run([sys.executable, "-c", "import sys, weldstudio.robot.dual_arm\n"
                    "assert not any(k.startswith(('PySide6','vtk','pyvista')) for k in sys.modules)"], check=True)


@pytest.mark.parametrize("strategy", DUAL_STRATEGIES)
def test_preselection_and_override(strategy):
    p, arms = cell()
    a, b = (r.id for r in p.robots)
    p.welds = [seam("near", 0, -400), seam("far", 0, 400), seam("shared", 0, 30),
               seam("out", 1500, 0), seam("off", 0, -400, enabled=False, robot_id=b),
               seam("manual", 0, -370, robot_id=b), seam("dead", 0, -649, 480),
               seam("partial", 100, -400, length=1500), seam("both", 1700, 0, robot_id=a)]
    before = deepcopy(p)
    result = assign_dual_welds(p, arms, strategy=strategy)
    assert result == assign_dual_welds(p, {b: arms[1], a: arms[0]}, strategy=strategy)
    assert p == before
    assert result.manual_weld_ids == ("manual", "both")
    assert result.disabled_weld_ids == ("off",) and "off" not in result.reach_info
    assert result.auto_locked_weld_ids == ("near", "far")
    assert result.unassigned_weld_ids == ("out", "dead", "partial", "both")
    assert result.reach_info["shared"].reachable_robot_ids == (a, b)
    assert result.reach_info["manual"].preferred_robot_id == a
    assert result.assignments["manual"] == b
    assert result.assignments["near"] == a and result.assignments["far"] == b
    assert len(result.assignments) == 4
    assert any("manual" in w and "Arm-2" in w and "不可达" in w for w in result.warnings)
    assert any("out" in w and "未分配" in w for w in result.warnings)
    assert all("off" not in w for w in result.warnings)
    assert set(sum(result.arm_weld_ids.values(), ())) == set(result.assignments)


@pytest.mark.parametrize("mode,axis", [("dual_floor_opposed", "front_back"),
                                       ("dual_floor_opposed", "left_right"),
                                       ("dual_gantry_inverted", "front_back")])
def test_spatial_plane(mode, axis):
    p, arms = cell(mode, opposed_axis=axis)
    a, b = (r.id for r in p.robots)
    x, y = (0, 30) if mode.startswith("dual_floor") and axis == "front_back" else (30, 0)
    p.welds = [seam("positive", x, y), seam("negative", -x, -y)]
    result = assign_dual_welds(p, arms)
    assert not result.auto_locked_weld_ids and result.strategy == STRATEGY_SPATIAL
    assert result.assignments == {"negative": a, "positive": b}
    assert not any(w.robot_id for w in p.welds)


def test_swept_reach_respects_each_soft_limit_and_endpoints():
    p, arms = cell("dual_gantry_inverted")
    a, b = (r.id for r in p.robots)
    p.positioners[0].axes[0].soft_limit = (-1200., -400.)
    p.positioners[1].axes[0].soft_limit = (400., 1200.)
    p.welds = [seam("left", -1100, 0), seam("inside", 0, 0), seam("end", 1780, 0)]
    info = assess_dual_reach(p, arms)
    assert info["left"].reachable_robot_ids == (a,)
    assert info["inside"].reachable_robot_ids == (a, b)
    assert info["left"].distances_mm[a] == pytest.approx(570.)
    assert not info["end"].reachable_robot_ids
    assert assign_dual_welds(p, arms, welds=p.welds[:1]).auto_locked_weld_ids == ("left",)


def test_mirror_constraints_order_and_global_minimum():
    p, arms = cell()
    a, b = (r.id for r in p.robots)
    # Greedy L0/R0 would leave L1 orphaned. The 4 mm alternatives permit two pairs.
    p.welds = [seam("fixed", -120, 40, robot_id=a), seam("L0", 0, -50), seam("L1", 5, -50),
               seam("R0", 1, 50), seam("R1", -4, 50, robot_id=b), seam("len1", 100, -55),
               seam("len2", 100, 55, length=64.), seam("pos1", -100, -70),
               seam("pos2", -100, 70, approach=(0., 0., -1.)),
               seam("off", 100, 55, enabled=False), seam("wrong", -120, -40)]
    result = assign_dual_welds(p, arms, strategy=STRATEGY_MIRROR)
    pairs = result.mirror_pairs
    assert [(q.left_weld_id, q.right_weld_id) for q in pairs] == [("L0", "R1"), ("L1", "R0")]
    for index, q in enumerate(pairs):
        assert q.position_code == "PB/2F" and q.symmetry_error_mm == pytest.approx(4.)
        assert result.arm_weld_ids[a][index] == q.left_weld_id
        assert result.arm_weld_ids[b][index] == q.right_weld_id
    assert result.assignments["fixed"] == a


def test_balance_overloaded_side_and_determinism():
    p, arms = cell()
    a, b = (r.id for r in p.robots)
    p.welds = [seam(f"S{i}", 0, -10.-i*3, length=100.+i*3) for i in range(12)]
    p.welds[0].robot_id = a
    p.welds[-1].robot_id = b
    spatial = assign_dual_welds(p, arms)
    balanced = assign_dual_welds(p, arms, strategy=STRATEGY_MAKESPAN)
    assert balanced.balance_ratio <= 1.1 < spatial.balance_ratio
    assert balanced.makespan_s < spatial.makespan_s
    assert balanced.assignments["S0"] == a and balanced.assignments["S11"] == b
    assert balanced == assign_dual_welds(p, arms, strategy=STRATEGY_MAKESPAN)
    assert balanced.balance_ratio == pytest.approx(2*balanced.makespan_s/sum(balanced.estimated_times_s.values()))


def test_times_and_empty_assignment():
    p, arms = cell()
    process = next(s for s in p.settings if s.kind == "weld_process")
    process.speed_mm_s = 10.
    process.passes = (PassSpec("root"), PassSpec("fill", speed_mm_s=5.))
    a = p.robots[0].id
    one, two = seam("one", 0, 0, robot_id=a), seam("two", 60, 100, robot_id=a)
    p.welds = [one, two]
    t = 6+12+2*(.3+.5+.6)+.6
    assert estimate_weld_time_s(p, one) == pytest.approx(t)
    assert assign_dual_welds(p, arms).estimated_times_s[a] == pytest.approx(2*t+1.)
    one.enabled = two.enabled = False
    assert estimate_weld_time_s(p, one) == 0
    for strategy in DUAL_STRATEGIES:
        result = assign_dual_welds(p, arms, strategy=strategy)
        assert not result.assignments and result.balance_ratio == 1. and result.makespan_s == 0.
    with pytest.raises(WeldError):
        assign_dual_welds(p, arms, strategy="unknown")


def test_manual_io_references_and_edits(tmp_path):
    p, arms = cell()
    rid = p.robots[1].id
    manual = seam("M", 0, 10, robot_id=rid)
    p.welds = [manual, seam("auto", 80, -10)]
    assign_dual_welds(p, arms)
    path = tmp_path/"dual.weldproj"
    save_project(p, path)
    with ZipFile(path) as z:
        m, auto = json.loads(z.read("welds.json"))
        assert m["robot_id"] == rid and "robot_id" not in auto
        assert json.loads(z.read("project.json"))["schema"] == "weldstudio/1"
    assert load_project(path) == p
    old = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    assert all(w.robot_id is None for w in old.welds)
    save_project(old, path)
    with ZipFile(path) as z:
        assert b'"robot_id"' not in z.read("welds.json")
    l, r = split_weld(manual, fraction=.5)
    assert l.robot_id == r.robot_id == trim_weld(manual, 2., 3.).robot_id == rid
    assert join_welds(l, r).robot_id == rid
    assert join_welds(l, replace(r, robot_id=None)).robot_id is None
    for project in (Project(welds=[manual]), replace(p, welds=[replace(manual, robot_id="ghost")])):
        with pytest.raises(WeldError, match="ERR_REFERENCE"):
            validate_project(project)
    candidate = replace_arm(Project(welds=[manual]), deepcopy(p.robots[0]), p.assets, p.cell.tcp_matrix)
    assert candidate.welds[0].robot_id is None and manual.robot_id == rid


def test_keep_current_clears_old_arm():
    p, g, _, _ = prepare_workcell(
        SimpleNamespace(stitch_gap_mm=.01), WorkcellSpec(layout_mode="dual_floor_opposed", part_mode="file",
                                                       part_path=EXAMPLES/"t_joint_assembly.step"))
    p.welds = [seam("M", 0, 10, robot_id=p.robots[1].id)]
    for mode in ("floor_pedestal", "dual_gantry_inverted"):
        draft, _, _, _ = prepare_workcell(SimpleNamespace(project=p, geometry=g),
                                           WorkcellSpec(layout_mode=mode, part_mode="current"))
        validate_project(draft)
        assert draft.welds[0].robot_id is None and p.welds[0].robot_id == p.robots[1].id


def test_interactive_ownership_tree_menu_and_refresh(qtbot, monkeypatch):
    win = MainWindow()
    qtbot.addWidget(win, before_close_func=lambda obj: obj.modified(False))
    win.setAttribute(Qt.WA_DontShowOnScreen)
    win.resize(1860, 1220)
    win.show()
    p, arms = cell()
    a, b = (r.id for r in p.robots)
    p.welds = [seam("L", 0, -30), seam("R", 0, 30), seam("far", 2000, 0),
               seam("off", 0, -70, enabled=False), seam("exclusive", 0, -400)]
    # QAction.menu() must survive inspection, project reload and re-entry to dual mode.
    assert any(action.menu() for action in win.menuBar().actions() if action.text() == "焊接")
    win.set_project(p)
    work = next(action.menu() for action in win.menuBar().actions() if action.text() == "焊接")
    assert win.dual_menu.menuAction() in work.actions()
    assert win.dual_menu.menuAction().isVisible()
    assert win.station.dual_strategy == STRATEGY_SPATIAL
    assert win.station.dual_assignment.assignments == {"L": a, "R": b, "exclusive": a}
    items = win.weld_items
    colors = {"L": "#1763b8", "R": "#0b8272", "far": "#d6760c", "off": DISABLED}
    for key, color in colors.items():
        assert win.viewport.weld_actors[key].prop.color.hex_rgb == color
    for key, tag in (("L", "[A1]"), ("R", "[A2]"), ("off", "(禁用)"), ("far", "[不可达]")):
        assert tag in items[key].text(0)
    win.tree.setCurrentItem(items["L"])
    assert win.viewport.weld_actors["L"].prop.color.hex_rgb == GOLD
    win.properties.fields["robot_id"].setCurrentIndex(2)
    assert p.welds[0].robot_id == b and "[A2·手动]" in items["L"].text(0)
    assert win.dirty
    items["R"].setSelected(True)
    labels = []

    def choose(menu, *_):
        labels.extend(act.text() for act in menu.actions())
        next(act for act in menu.actions() if act.text() == "指派给 Arm-1").trigger()

    class TestMenu(QMenu):
        def exec(self, *args):
            choose(self, *args)

    monkeypatch.setattr("weldstudio.app.main_window.QMenu", TestMenu)
    win.tree.scrollToItem(items["R"])
    qtbot.wait(100)
    pos = win.tree.visualItemRect(items["R"]).center()
    assert win.tree.itemAt(pos) is items["R"]
    win._tree_menu(pos)
    assert "恢复自动分配" in labels and "指派给 Arm-2" in labels
    assert p.welds[0].robot_id == p.welds[1].robot_id == a
    assert len(win.assign_welds_to_robot(None, None).manual_weld_ids) == 0
    with pytest.raises(WeldError, match="ERR_REFERENCE"):
        win.assign_welds_to_robot(["L", "R"], "missing_arm")
    assert not p.welds[0].robot_id
    win.select("weld", p.welds[-1])
    win.properties.fields["robot_id"].setCurrentIndex(2)
    assert any("不可达" in x.text() for x in win.properties.widget().findChildren(QLabel))
    win.select("welds_root", None)
    win.properties.fields["dual_reset"].click()
    assert all(w.robot_id is None for w in p.welds)
    win.properties.fields["dual_strategy"].setCurrentIndex(1)
    assert len(win.station.dual_assignment.mirror_pairs) == 1
    assert "对称热平衡" in win.log_box.toPlainText()
    win.actions_by_key[STRATEGY_MAKESPAN].trigger()
    assert win.station.dual_strategy == STRATEGY_MAKESPAN
    assert win.properties.fields["dual_strategy"].currentData() == STRATEGY_MAKESPAN
    for key, rid in win.station.dual_assignment.assignments.items():
        assert f"[A{1 if rid == a else 2}]" in win.weld_items[key].text(0)
        expected = "#1763b8" if rid == a else "#0b8272"
        assert win.viewport.weld_actors[key].prop.color.hex_rgb == expected
    win.weld_items["R"].setCheckState(0, Qt.Unchecked)
    assert "R" in win.station.dual_assignment.disabled_weld_ids
    win.weld_items["R"].setCheckState(0, Qt.Checked)
    assert "R" in win.station.dual_assignment.assignments
    previous = win.station.dual_assignment.makespan_s
    proc = next(s for s in p.settings if s.kind == "weld_process")
    win.set_process_passes(proc, (PassSpec("A"), PassSpec("B")))
    assert win.station.dual_assignment.makespan_s > previous
    win.remove_weld([p.welds[1]])
    assert "R" not in win.station.dual_assignment.reach_info
    win.append_welds([seam("new", 10, 20)])
    assert "new" in win.station.dual_assignment.assignments and not p.programs
    win.set_project(load_project(EXAMPLES/"demo_mvp2_cell.weldproj"))
    assert win.station.dual_assignment is None and not win.dual_menu.menuAction().isVisible()
    assert "robot_id" not in win.properties.fields
    with pytest.raises(WeldError):
        win.set_dual_assignment_strategy(STRATEGY_MIRROR)
