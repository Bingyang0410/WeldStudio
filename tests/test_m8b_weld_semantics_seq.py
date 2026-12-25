"""M8b regression cases use only bundled STEP files and the embedded demo cell."""
from copy import copy, deepcopy
from dataclasses import replace
from itertools import product
import json
from math import dist
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTreeWidgetItemIterator

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.cad.importer import import_part
from weldstudio.collision.checker import check_project
from weldstudio.core.models import PassSpec, Project, WeldError, WeldProcess, uid
from weldstudio.core.project_io import load_project, save_project
from weldstudio.robot import load_robot
from weldstudio.trajectory.diagnostics import auto_heal_plan, fully_clear
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.program import make_program
from weldstudio.welds.classify import classify_project_welds, classify_weld
from weldstudio.welds.creator import from_polyline
from weldstudio.welds.detector import detect_fillets
from weldstudio.welds.sequencing import apply_weld_order, order_welds


def test_isolated_imports():
    subprocess.run([sys.executable, "-c", """
import sys
import weldstudio.welds.classify, weldstudio.welds.sequencing
assert not any(name.startswith(('PySide6', 'vtk', 'pyvista')) for name in sys.modules)
"""], check=True)


@pytest.mark.parametrize("end,approach,code,name", [
    ((100, 0, 0), (0, -1, 1), "PB/2F", "平角焊"),
    ((100, 0, 100), (0, 1, 0), "PF/3F", "立向上"),
    ((0, 0, 100), (1, 1, 0), "PF/3F", "立向上"),
    ((100, 0, 0), (0, 1, 0), "PC/2G", "横焊"),
    ((100, 0, 0), (0, -1, -1), "PD/4F", "仰焊"),
])
def test_position_and_reversal(end, approach, code, name):
    w = from_polyline("root", [(0, 0, 0), end], approach)
    first = classify_weld(w)
    assert first.position_code == code and first.display_label == f"{name} ({code})"
    w.flip()
    reverse = classify_weld(w)
    assert reverse.position_code == code
    if code == "PF/3F":
        assert (first.travel_vertical, reverse.travel_vertical) == ("up", "down")
    else:
        assert first.travel_vertical is reverse.travel_vertical is None


def test_wrap_connectivity_and_cutoff():
    root = from_polyline("long", [(0, 0, 0), (200, 0, 0)])
    tip = from_polyline("end", [(202, 0, 0), (202, 60, 0)])
    along = from_polyline("parallel", [(200, 0, 0), (220, 0, 0)])
    assert classify_weld(tip, all_welds=[root, tip]).end_wrap
    assert not classify_weld(tip, all_welds=[root], end_wrap_max_mm=59.99).end_wrap
    assert not classify_weld(root, all_welds=[tip]).end_wrap
    assert not classify_weld(along, all_welds=[root]).end_wrap
    assert not classify_weld(tip).end_wrap
    root.flip()
    tip.flip()
    assert classify_weld(tip, all_welds=[root]).end_wrap


@pytest.mark.parametrize("model,thickness", [("t_joint_assembly.step", (12., 10.)), ("l_bracket.step", (10., 8.))])
def test_solid_faces_world_transform(model, thickness):
    p, g = import_part(EXAMPLES/model)
    p.matrix = (0., 0., -1., 100., 0., 1., 0., -50., 1., 0., 0., 80., 0., 0., 0., 1.)
    welds = detect_fillets(g, p)
    assert welds
    result = classify_project_welds(Project(parts=[p], welds=welds), {p.id: g})
    for w in welds:
        assert result[w.id].position_code == "PF/3F"
        assert result[w.id].plate_thickness_mm == pytest.approx(thickness, abs=1e-6)
        assert not result[w.id].end_wrap
        w.flip()
        assert classify_weld(w, g, [p]).plate_thickness_mm == pytest.approx(thickness)


def test_wrap_from_geometry_only_and_ambiguous_back():
    p, g = import_part(EXAMPLES/"t_joint_assembly.step")
    end = from_polyline("tip", [(150, -5, 0), (150, 5, 0)], (1, 0, 1), part_id=p.id)
    assert classify_weld(end, {p.id: g}, [p]).end_wrap
    middle = from_polyline("short", [(0, -5, 0), (10, -5, 0)], (0, -1, 1), part_id=p.id)
    assert not classify_weld(middle, g, [p]).end_wrap
    assert classify_weld(middle).parent_thicknesses_mm == (None, None)
    # A second equally close face at the base back makes that parent indeterminate.
    back = next(f for f in g.faces.values() if np.allclose(f.triangles[:, :, 2], -12))
    g.faces[999] = copy(back)
    info = classify_weld(middle, g, [p])
    assert info.plate_thickness_mm is None and info.parent_thicknesses_mm == (None, 10.)
    curved = from_polyline("arc", [(0, -5, 0), (5, -6, 0), (10, -5, 0)], (0, -1, 1))
    assert classify_weld(curved, g, [p]).plate_thickness_mm is None


def test_enabled_legacy_package_and_checks(tmp_path, demo, scene):
    assert all(w.enabled for w in demo.welds)
    path = tmp_path/"seams.weldproj"
    save_project(demo, path)
    with ZipFile(path) as archive:
        assert all("enabled" not in w for w in json.loads(archive.read("welds.json")))
    demo.welds[0].enabled = False
    save_project(demo, path)
    with ZipFile(path) as archive:
        off, on = json.loads(archive.read("welds.json"))
        assert off["enabled"] is False and "enabled" not in on
    assert load_project(path) == demo
    assert set(check_project(demo, scene)) == {demo.welds[1].id}
    assert set(check_project(demo, scene, only_enabled=False)) == {w.id for w in demo.welds}
    demo.welds[0].enabled = 1
    with pytest.raises(WeldError):
        save_project(demo, path)


def _cell():
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    p.welds[0].work_angle_deg = 68.
    extra = deepcopy(p.welds[0])
    extra.id, extra.name = uid(), "excluded"
    p.welds.append(extra)
    p.programs[:] = [make_program(p, p.robots[0], p.welds)]
    return p


def _ids(program):
    return [s.weld_id for s in program.segments if s.phase == "weld"]


def test_plan_rejection_stale_export_and_heal():
    p = _cell()
    k = load_robot(p.robots[0], p.assets)
    w, extra = p.welds
    previous = deepcopy(p.welds)
    extra.enabled = False
    assert _ids(make_program(p, k.model, previous)) == [w.id]
    for welds, program in ((p.welds, None), (previous, None), ([w], p.programs[0])):
        with pytest.raises(WeldError, match="禁用"):
            plan_program(p, k.model, k, welds, program=program)
    original = deepcopy(p)
    result = auto_heal_plan(p, k.model, k, p.welds)
    assert p == original and fully_clear(result.solved)
    assert _ids(result.solved.program) == [w.id]
    assert result.solved.matches_source(p, k.model)
    extra.enabled = True
    assert not result.solved.matches_source(p, k.model)
    extra.enabled = False
    w.enabled = False
    assert not result.solved.matches_source(p, k.model)
    with pytest.raises(WeldError, match="请先启用至少一条焊缝"):
        make_program(p, k.model, p.welds)
    with pytest.raises(WeldError, match="请先启用至少一条焊缝"):
        auto_heal_plan(p, k.model, k)


def _rows(xs):
    return [from_polyline(str(x), [(x, 0, 0), (x, 80, 0)]) for x in xs]


@pytest.mark.parametrize("allow_flip", [True, False])
def test_shortest_and_exact_directions(allow_flip):
    welds = _rows([0, 300, 15, 110, 125, 320, 10, 90])
    welds[1].enabled = welds[5].enabled = False
    original = deepcopy(welds)
    start = (0., 90., 0.)
    result = order_welds(welds, start_xyz=start, allow_flip=allow_flip)
    assert welds == original and all(w is not other for w in welds for other in result.ordered_welds)
    assert result.ordered_welds[-2:] == (welds[1], welds[5])
    assert result.disabled_count == 2 and result.enabled_count == 6
    assert result.after_travel_mm < result.before_travel_mm
    assert bool(result.flipped_ids) == allow_flip
    assert order_welds(welds, start_xyz=start, allow_flip=allow_flip) == result
    enabled = [w for w in result.ordered_welds if w.enabled]

    def cost(ds):
        point, total = start, 0.
        for weld, d in zip(enabled, ds):
            total += dist(point, weld.points[d].xyz)
            point = weld.points[1-d].xyz
        return total

    assert cost([0]*6) == pytest.approx(result.after_travel_mm)
    if allow_flip:
        assert min(cost(ds) for ds in product(range(2), repeat=6)) == pytest.approx(result.after_travel_mm)
    p = Project(welds=welds)
    assert tuple(apply_weld_order(p, result)) == result.ordered_welds


@pytest.mark.parametrize("xs", [[0, 1, 2, 100, 101, 102], [0, 5, 10, 100, 105, 110, 200, 205, 210]])
def test_thermal_spacing(xs):
    welds = _rows(xs)
    cold = _rows([900])[0]
    cold.enabled = False
    welds.insert(0, cold)
    result = order_welds(welds, strategy="thermal_balanced")
    assert result.after_min_spacing_mm > result.before_min_spacing_mm
    assert result.after_mean_spacing_mm > result.before_mean_spacing_mm
    assert result.ordered_welds[-1] == cold and cold.id not in result.flipped_ids
    assert result == order_welds(welds, strategy="thermal_balanced")


@pytest.fixture
def window(qtbot):
    win = MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    qtbot.addWidget(win, before_close_func=lambda widget: widget.modified(False))
    win.show()
    return win


def _items(win):
    it = QTreeWidgetItemIterator(win.tree)
    while it.value():
        item = it.value()
        if item.model_ref and item.model_ref[0] == "weld":
            yield item
        it += 1


def test_tree_check_camera_and_f7(window, demo):
    win = window
    win.set_project(demo)
    w = demo.welds[0]
    item = next(_items(win))
    assert "平角焊" in item.text(0) and item.checkState(0) == Qt.Checked
    for _ in range(4):
        item.setCheckState(0, Qt.Unchecked)
        assert not w.enabled and "禁用" in item.text(0)
        item.setCheckState(0, Qt.Checked)
        assert w.enabled and "禁用" not in item.text(0)
    item.setCheckState(0, Qt.Unchecked)
    assert not w.enabled and not win.properties.fields["enabled"].isChecked()
    assert "禁用" in next(_items(win)).text(0)
    actor = win.viewport.weld_actors[w.id]
    assert actor.GetProperty().GetOpacity() < 1 and not actor.GetPickable()
    before = win.viewport.camera.parallel_scale
    win.properties.fields["focus_weld"].click()
    assert win.viewport.camera.parallel_scale < before
    assert win.viewport.camera.focal_point == pytest.approx(np.mean([p.xyz for p in w.points], axis=0))
    win.run_check()
    assert set(win.reports) == {demo.welds[1].id}
    win.select("weld", w)
    win.properties.fields["enabled"].click()
    assert w.enabled and next(_items(win)).checkState(0) == Qt.Checked


def test_robot_toggle_invalidates_program_and_solve(window, qtbot):
    win = window
    p = _cell()
    win.set_project(p)
    first, second = p.welds
    win.set_weld_enabled(second, False)
    assert not p.programs
    win.station.generate()
    assert _ids(win.station.program) == [first.id]
    actor = win.viewport.weld_actors[second.id]
    assert actor.GetProperty().GetOpacity() < 1
    before = win.viewport.camera.parallel_scale
    win.focus_weld(second)
    assert win.viewport.camera.parallel_scale < before
    assert win.viewport.camera.focal_point == pytest.approx(np.mean([p.xyz for p in second.points], axis=0))
    win.start_auto_heal()
    qtbot.waitUntil(lambda: not win.station.busy, timeout=60000)
    assert fully_clear(win.station.solved)
    assert _ids(win.station.solved.program) == [first.id]
    assert actor.GetVisibility()
    win.set_weld_enabled(first, False)
    assert not p.programs and win.station.solved is None and not win.station.timeline.solved


def test_group_sequence_and_same_position_process(window, demo):
    win = window
    demo.welds = _rows([0, 300, 15, 120])
    source = demo.welds[0]
    vertical = from_polyline("V", [(0, 0, 0), (0, 0, 90)])
    demo.welds.append(vertical)
    setting = WeldProcess("角焊工艺", passes=(PassSpec("首道"),))
    demo.settings.append(setting)
    source.settings["weld_process"] = setting.name
    source.work_angle_deg, source.travel_angle_deg = 63., -7.
    win.set_project(demo)
    previous = deepcopy(demo.welds)
    setting.passes = (replace(setting.passes[0], work_angle_delta_deg=40.),)
    with pytest.raises(WeldError):
        win.apply_process_to_same_position()
    assert demo.welds == previous
    setting.passes = (PassSpec("首道"),)
    win.properties.fields["apply_process_to_same_position"].click()
    assert all(w.settings["weld_process"] == setting.name and (w.work_angle_deg, w.travel_angle_deg) == (63., -7.)
               for w in demo.welds[:-1])
    assert vertical == previous[-1]
    result = win.sequence_welds()
    assert result.after_travel_mm < result.before_travel_mm
    assert tuple(i.model_ref[1].id for i in _items(win)) == result.ordered_ids
    assert result.summary_zh in win.log_box.toPlainText()
    win.select("welds_root", None)
    win.properties.fields["thermal_balanced"].click()
    assert "平均间距" in win.log_box.toPlainText()


def test_process_propagation_rebuilds_pass_blocks(window):
    p = _cell()
    source, other = p.welds
    setting = WeldProcess("双道", passes=(PassSpec("根焊"), PassSpec("填充", speed_mm_s=7.5)))
    p.settings.append(setting)
    source.settings["weld_process"] = setting.name
    window.set_project(p)
    window.apply_process_to_same_position(source)
    segments = [s for s in window.station.program.segments if s.phase == "weld"]
    assert [(s.weld_id, s.pass_index) for s in segments] == [
        (source.id, 0), (source.id, 1), (other.id, 0), (other.id, 1)]
    assert all(s.process == setting.name for s in segments)
    assert segments[-1].speed_mm_s == 7.5
    window.weld_items[other.id].setCheckState(0, Qt.Unchecked)
    assert not window.station.program and window.program_root.childCount() == 0


def test_order_untouched_when_all_disabled_and_stale_result_rejected():
    welds = _rows([30, 10, 20])
    proposal = order_welds(welds)
    for w in welds:
        w.enabled = False
    before = deepcopy(welds)
    with pytest.raises(WeldError, match="启用状态"):
        apply_weld_order(Project(welds=welds), proposal)
    result = order_welds(welds)
    assert result.after_travel_mm == result.before_travel_mm == 0
    assert result.ordered_welds == tuple(before) and not result.flipped_ids
    assert welds == before
