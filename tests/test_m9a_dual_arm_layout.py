"""Two independent robots using the bundled URDF. No offline library or external CAD."""
from copy import deepcopy
from dataclasses import replace
import subprocess
import sys

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.app.workcell_wizard import WorkcellWizardDialog, WorkcellSpec, prepare_workcell
from weldstudio.app.workstation import load_arms
from weldstudio.cad.importer import import_part
from weldstudio.collision.scene import (build_dual_home_world, carrier_motion, check_dual_home_clear,
                                        check_world, declared_contacts)
from weldstudio.core.models import WeldError, uid
from weldstudio.core.project_io import load_project, save_project
from weldstudio.robot.layout import center_on_table, place_dual_floor_workcell, place_dual_gantry_workcell
from weldstudio.robot.platforms import (DEFAULT_MIN_SADDLE_GAP_MM, DUAL_PEDESTALS, DUAL_TRACKS, ENV_GANTRY,
                                        ENV_IDS, ENV_TABLE, PLATFORM_PRESETS, is_platform)
from weldstudio.trajectory.program import home_axes
from weldstudio.welds.detector import detect_fillets


def pair():
    p, _, k, _ = prepare_workcell(None, WorkcellSpec())
    p.robots.append(replace(k.model, id=uid()))
    return p, load_arms(p)


def test_layout_has_no_desktop_dependencies():
    subprocess.run([sys.executable, "-c", "import sys, weldstudio.robot.layout, weldstudio.robot.platforms\n"
                    "assert not any(x.startswith(('PySide6', 'vtk', 'pyvista')) for x in sys.modules)"], check=True)
    assert len(PLATFORM_PRESETS) == 7 and set(DUAL_PEDESTALS) <= ENV_IDS


def roundtrip(p, tmp_path):
    path = tmp_path/"双机模板.weldproj"
    save_project(p, path)
    restored = load_project(path)
    assert p == restored
    assert check_dual_home_clear(restored, load_arms(restored), {})


def pairs(p, k):
    return {frozenset(pair) for pair in declared_contacts(p, k)}


@pytest.mark.parametrize("axis", ["front_back", "left_right"])
@pytest.mark.parametrize("risers", [False, True])
def test_opposed(axis, risers, tmp_path):
    p, ks = pair()
    center = (135., -236., 11.25)
    r = place_dual_floor_workcell(p, {}, ks, opposed_axis=axis, add_risers=risers,
                                  anchor=center, lateral_offset_mm=90.)
    assert r["layout_mode"] == "dual_floor_opposed" and len(r["envelopes"]) == 2
    world = build_dual_home_world(p, ks)
    assert not check_world(world)
    meshes = {b.key: b.mesh for b in world.bodies}
    assert meshes["fixture:"+ENV_TABLE].bounds[0, 2] == r["floor_z"]
    for i, (key, k) in enumerate(zip(DUAL_PEDESTALS, ks)):
        fixture = r["pedestal_fixtures"][i]
        assert is_platform(fixture) and fixture.envelope["path"] == f"assets/fixtures/{key}.stl"
        assert not is_platform(replace(fixture, envelope={"kind": "mesh", "path": "other.stl"}))
        mesh = meshes["fixture:"+key]
        assert mesh.is_volume and mesh.volume > 0 and abs(mesh.bounds[0, 2]-r["floor_z"]) < .001
        base = np.reshape(k.model.base_matrix, (4, 4))
        forward = np.subtract(center[:2], base[:2, 3])
        np.testing.assert_allclose(base[:2, 0], forward/np.linalg.norm(forward))
        assert forward[1 if axis == "front_back" else 0]*(-1)**i > 0
        bottom = meshes[f"link:Arm-{i+1}:"+k.links[0]].bounds[0, 2]
        assert abs(bottom-mesh.bounds[1, 2]) < 1e-6
        link = "link:"+k.links[0]
        assert frozenset((link, "fixture:"+key)) in pairs(p, k)
        assert frozenset((link, "fixture:"+DUAL_PEDESTALS[1-i])) not in pairs(p, k)
    roundtrip(p, tmp_path)


@pytest.mark.parametrize("dimensions,along", [((3600, 1000, 650), 0), ((1000, 3600, 650), 1)])
def test_shared_rail_and_independent_motion(dimensions, along, tmp_path):
    p, ks = pair()
    r = place_dual_gantry_workcell(p, {}, ks, table_preset="table_custom", custom_table_mm=dimensions,
                                   gantry_lateral_mm=-250., min_saddle_gap_mm=980.)
    a, b = r["tracks"]
    assert a.placement == b.placement and a.axes[0].axis_matrix == b.axes[0].axis_matrix
    assert a.axes[0].limit == b.axes[0].limit == (-1800, 1800)
    assert b.axes[0].home == -a.axes[0].home and b.axes[0].home*2 >= r["min_saddle_gap_mm"] == 980.
    assert r["home_positions"] == (a.axes[0].home, b.axes[0].home)
    home = home_axes(p)
    world = build_dual_home_world(p, ks, {}, home)
    assert not check_world(world)
    meshes = {b.key: b.mesh for b in world.bodies}
    bridge = meshes["fixture:"+ENV_GANTRY]
    assert bridge.is_volume and bridge.volume > 0
    assert bridge.bounds[0, 2] == meshes["fixture:"+ENV_TABLE].bounds[0, 2] == r["floor_z"]
    for i, (track, k) in enumerate(zip(r["tracks"], ks)):
        assert track.id == DUAL_TRACKS[i] and track.kind == "linear_track" and track.carries_robot == k.model.id
        np.testing.assert_allclose(carrier_motion(p, k.model).delta(home), np.eye(4), atol=1e-9)
        assert k.model.base_matrix[10] == -1
        base = meshes[f"link:Arm-{i+1}:"+k.links[0]]
        seat = meshes["positioner:"+track.id]
        assert abs(seat.bounds[0, 2]-base.bounds[1, 2]) < 1e-6
        saddle = "positioner:"+track.id
        assert frozenset(("link:"+k.links[0], saddle)) in pairs(p, k)
        assert frozenset(("fixture:"+ENV_GANTRY, saddle)) in pairs(p, k)
        assert frozenset(("link:"+k.links[0], "positioner:"+DUAL_TRACKS[1-i])) not in pairs(p, k)
        axes = {**home, track.id: (track.axes[0].home+120.,)}
        other = build_dual_home_world(p, ks, {}, axes)
        for original, moved in zip(world.bodies, other.bodies, strict=True):
            delta = moved.matrix[:3, 3]-original.matrix[:3, 3]
            expected = np.zeros(3)
            if f":Arm-{i+1}:" in original.key or original.key == saddle:
                expected[along] = 120.
            np.testing.assert_allclose(delta, expected, atol=1e-8)
        x1, x2 = (b.matrix[along, 3] for b in other.positioners)
        assert x2-x1 == pytest.approx(axes[b.id][0]-axes[a.id][0])
    assert all(not ("Arm-1:" in " ".join(pair) and "Arm-2:" in " ".join(pair))
               for pair in world.allowed_pairs)
    roundtrip(p, tmp_path)


@pytest.mark.parametrize("kwargs", [dict(gantry_stroke_mm=740.), dict(gantry_stroke_mm=1200., min_saddle_gap_mm=1200.),
                                     dict(min_saddle_gap_mm=DEFAULT_MIN_SADDLE_GAP_MM-1)])
def test_invalid_pitch_atomic(kwargs):
    p, ks = pair()
    before = deepcopy(p)
    with pytest.raises(WeldError, match="ERR_GEOMETRY"):
        place_dual_gantry_workcell(p, {}, ks, **kwargs)
    assert p == before


def test_cross_arm_collision_is_not_an_installation_contact():
    p, ks = pair()
    r = place_dual_gantry_workcell(p, {}, ks)
    axes = {key: (0.,) for key in DUAL_TRACKS}
    world = build_dual_home_world(p, ks, {}, axes)
    hits = check_world(world)
    assert not check_dual_home_clear(p, ks, {}, axes)
    assert any(set(h.pair) == {"positioner:"+t.id for t in r["tracks"]} for h in hits)
    assert any(h.pair[0].startswith("link:Arm-1:") and h.pair[1].startswith("link:Arm-2:") for h in hits)
    assert any(h.pair[0].startswith("torch:Arm-1:") and h.pair[1].startswith("torch:Arm-2:") for h in hits)
    for t in p.positioners:
        t.axes[0].home = 0.
    p.robots[1].base_matrix = p.robots[0].base_matrix
    assert not check_dual_home_clear(p, ks, {})


def test_layout_switch_removes_stale_assets_and_preserves_parts():
    p, ks = pair()
    part, geo = import_part(EXAMPLES/"t_joint_assembly.step")
    g = {part.id: geo}
    p.parts = [part]
    p.welds = detect_fillets(geo, part)
    center_on_table(p, g)
    r = place_dual_floor_workcell(p, g, ks)
    assert all(set(a["welds"]) == {w.id for w in p.welds} for a in r["assessments"])
    rail = place_dual_gantry_workcell(p, g, ks, add_risers=True)
    assert all(f.envelope["path"] not in p.assets for f in r["pedestal_fixtures"])
    assert set(rail["risers"].holds) == {part.id}
    assert rail["overlap"]["intersects"]
    place_dual_floor_workcell(p, g, ks)
    assert rail["gantry"].envelope["path"] not in p.assets and not p.positioners


def test_close_opposed_torches_and_untrusted_pedestal():
    spec = WorkcellSpec(layout_mode="dual_floor_opposed", clearance_mm=180.)
    p, g, ks, r = prepare_workcell(None, spec)
    assert r["home_status"] == "COLLISION"
    assert any(all(key.startswith("torch:Arm-") for key in hit.pair) for hit in r["home_hits"])
    assert not check_dual_home_clear(p, ks, g)
    r["pedestal_fixtures"][0].envelope["path"] = "assets/fixtures/untrusted.stl"
    assert frozenset(("link:"+ks[0].links[0], "fixture:"+DUAL_PEDESTALS[0])) not in pairs(p, ks[0])


@pytest.mark.parametrize("mode", ["dual_floor_opposed", "dual_gantry_inverted"])
def test_wizard_dual_tree_guides_and_template(qtbot, tmp_path, mode):
    win = MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen)
    qtbot.addWidget(win, before_close_func=lambda obj: obj.modified(False))
    win.resize(1860, 1220)
    win.show()
    dlg = WorkcellWizardDialog(win, component_root=tmp_path)
    dlg.setAttribute(Qt.WA_DontShowOnScreen)
    dlg.show()
    modes = ["floor_pedestal", "gantry_inverted", "dual_floor_opposed", "dual_gantry_inverted"]
    assert [dlg.layout_mode.itemData(i) for i in range(dlg.layout_mode.count())] == modes
    for i, name in enumerate(modes):
        dlg.layout_mode.setCurrentIndex(i)
        assert dlg.spec().layout_mode == name and dlg.draft
        assert dlg.same_robot.isVisible() == (i >= 2)
        assert not dlg.plan.grab().isNull()
    dlg.layout_mode.setCurrentIndex(modes.index(mode))
    dlg.same_robot.setChecked(False)
    assert dlg.robot_2.isVisible() and dlg.spec().robot_2 == "weld6_demo"
    gantry = mode == "dual_gantry_inverted"
    if gantry:
        assert dlg.min_saddle_gap.isVisible() and not dlg.opposed_axis.isVisible()
        assert dlg.spec().min_saddle_gap_mm is None
        dlg.min_saddle_gap.setValue(650.)
        assert not dlg.create_button.isEnabled()
        dlg.min_saddle_gap.setValue(1000.)
        dlg.auto.setChecked(False)
        dlg.gantry_stroke.setValue(700.)
        assert not dlg.create_button.isEnabled() and dlg.error.text()
        dlg.gantry_stroke.setValue(3500.)
    else:
        assert dlg.opposed_axis.isVisible() and not dlg.min_saddle_gap.isVisible()
        dlg.opposed_axis.setCurrentIndex(1)
        assert dlg.draft[-1]["opposed_axis"] == "left_right"
    assert dlg.draft[-1]["home_status"] == "CLEAR" and "CLEAR" in dlg.values[-1].text()
    dlg.create_button.click()
    station = win.station
    ids = [r.id for r in win.project.robots]
    assert station.is_dual and not station.home_hits and len(set(ids)) == 2
    assert station.robot_order == list(station.kins) == ids and station.kin is station.kins[ids[0]]
    assert win.actions_by_key["scan"].isEnabled()
    with pytest.raises(WeldError, match="ERR_PROGRAM"):
        station.start()
    path = tmp_path/"template.weldproj"
    save_project(win.project, path)
    win.set_project(load_project(path), path)
    assert station.robot_order == ids and win.program_root.childCount() == 2
    view = station.view
    labels = list(view.tcp_labels.values())
    assert [lab.GetInput().strip() for lab in labels] == ["TCP-1", "TCP-2"]
    assert view.palette["torch:Arm-1:喷嘴"] != view.palette["torch:Arm-2:喷嘴"]
    for i, model in enumerate(win.project.robots, 1):
        items = win.tree.findItems(f"Arm-{i}", Qt.MatchContains | Qt.MatchRecursive, 0)
        item = next(it for it in items if it.model_ref == ("robot", model))
        win.tree.setCurrentItem(item)
        assert win.selected == ("robot", model)
        info = " ".join(label.text() for label in win.properties.widget().findChildren(QLabel))
        for text in (model.name, f"Arm-{i}", "基座世界坐标", f"Home TCP-{i}", "CLEAR"):
            assert text in info
        if gantry:
            assert DUAL_TRACKS[i-1] in info
            assert win.tree.findItems(DUAL_TRACKS[i-1], Qt.MatchContains | Qt.MatchRecursive, 0)
    for visible in (True, False, True):
        for key, group in (("show_frames", win.viewport.frame_actors+labels),
                           ("show_reach", win.viewport.reach_actors)):
            win.actions_by_key[key].setChecked(visible)
            assert group and all(a.GetVisibility() == visible for a in group)
    if gantry:
        assert set(win.viewport.track_guides) == set(DUAL_TRACKS)
        for i, track in enumerate(DUAL_TRACKS):
            old = view.tcps
            win.select("robot", win.project.robots[i])
            win.properties.fields[f"axis_{track}_0"].setValue(station.axes[track][0]+130.)
            np.testing.assert_allclose(view.tcps[ids[i]][:3, 3]-old[ids[i]][:3, 3], [130., 0., 0.])
            np.testing.assert_allclose(view.tcps[ids[1-i]], old[ids[1-i]])
            actor = view.actors[f"link:Arm-{i+1}:base_link"][0]
            seat = view.actors["positioner:"+track][0]
            assert actor.user_matrix[0, 3] == pytest.approx(seat.user_matrix[0, 3])
        for track in DUAL_TRACKS:
            station.axis_changed(track, 0, 0.)
        assert station.home_hits and "COLLISION" in win.summary.text()
        assert "COLLISION" in " ".join(v.text() for v in win.properties.widget().findChildren(QLabel))
    win.add_part(EXAMPLES/"t_joint_assembly.step")
    win.center_on_table()
    win.detect()
    assert win.project.welds and not win.project.programs and station.is_dual
    win.set_project(prepare_workcell(None, WorkcellSpec())[0])
    assert not station.is_dual and not station.home_hits and "link:base_link" in station.view.actors
    assert win.actions_by_key["scan"].isEnabled()
