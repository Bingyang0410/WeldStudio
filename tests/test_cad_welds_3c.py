"""3c end-to-end tests use actual STEP payloads, FK, scene checks and exports."""
import csv
from dataclasses import replace
from io import BytesIO, StringIO
import json
from math import pi
from zipfile import ZipFile

import numpy as np
import pytest
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

from scripts.build_mvp3_examples import assembly_bytes, box
from weldstudio import EXAMPLES
from weldstudio.cad.importer import import_assembly, import_part, read_assembly, read_geometry
from weldstudio.core.models import Fixture, PassSpec, Project, WeldError
from weldstudio.core.project_io import load_project, save_project
from weldstudio.export import export_program
from weldstudio.export.ir import build_ir
from weldstudio.export.report import export_report
from weldstudio.robot.urdf_loader import load_urdf
from weldstudio.trajectory.plan import plan_program, weld_targets
from weldstudio.trajectory.playback import evaluate_timeline
from weldstudio.trajectory.program import make_program
from weldstudio.welds.creator import affected_welds, move_part
from weldstudio.welds.curved_detector import detect_assembly_seams, detect_curved_seams
from weldstudio.welds.detector import detect_fillets

PIPE = EXAMPLES/"pipe_plate_assembly.step"
LAP = EXAMPLES/"two_part_lap_assembly.step"


def test_xcaf_nested_world_and_local_step_roundtrip(tmp_path):
    parts, geom, tree = read_assembly(LAP.read_bytes(), LAP.name)
    plate, rib = parts
    parent = tree.children[1]
    child, = parent.children
    assert tree.name == "lap_station" and not parent.is_leaf
    assert child.path == ("lap_station", "rib_group", "upright_rib")
    assert child.is_leaf and child.part_id == rib.id and child.matrix == rib.matrix
    assert np.allclose(np.reshape(parent.matrix, (4, 4))[:2], [[0, -1, 0, 10], [1, 0, 0, -10]])
    assert np.allclose(child.matrix[3:12:4], [-60, -14, 0], atol=1e-9)
    assert np.allclose(geom[rib.id].mesh.bounds, [[0, 0, 0], [140, 10, 65]])
    assert plate.data != rib.data and all(p.data.startswith(b"ISO-10303-21") for p in parts)
    seams = detect_assembly_seams(parts, geom)
    assert sorted(s.length for s in seams) == [10., 10., 140., 140.]
    assert all(s.part_ids == (plate.id, rib.id) and s.part_id == plate.id for s in seams)
    assert len(detect_assembly_seams(parts, geom, min_length_mm=20)) == 2
    package = tmp_path/"assembly.weldproj"
    p = Project(parts=parts, welds=seams)
    save_project(p, package)
    restored = load_project(package)
    assert restored == p
    local = {q.id: read_geometry(q) for q in restored.parts}
    assert np.allclose(local[rib.id].world_mesh(rib).bounds, [[-60, -14, 0], [80, -4, 65]])
    assert [w.points for w in detect_assembly_seams(restored.parts, local)] == [w.points for w in seams]


def test_repeated_local_definition_separate_instances():
    shape = box(12, 18, 6)
    data = assembly_bytes("two", [("support", shape, (x, 0, 0), 0) for x in (0, 50)])
    parts, g, tree = read_assembly(data, "two.step")
    assert len(parts) == len(g) == len(tree.children) == 2
    assert tree.children[0].path != tree.children[1].path
    assert [p.matrix[3] for p in parts] == [0., 50.]
    assert not detect_assembly_seams(parts, g)


def test_plain_cylinder_no_convex_or_bore_weld():
    stream = BytesIO()
    writer = STEPControl_Writer()
    writer.Transfer(BRepPrimAPI_MakeCylinder(35., 65.).Shape(), STEPControl_AsIs)
    assert writer.WriteStream(stream) == IFSelect_RetDone
    parts, g, tree = read_assembly(stream.getvalue(), "plain.step")
    assert tree.is_leaf and tree.part_id == parts[0].id and len(g) == 1
    assert not detect_assembly_seams(parts, g)
    with pytest.raises(WeldError, match="ERR_CAD"):
        read_assembly(b"broken", "invalid.stp")


def test_assembly_and_flat_fast_path_are_consistent():
    path = EXAMPLES/"t_joint_assembly.step"
    p, g = import_part(path)
    old = detect_fillets(g, p)
    assert len(old) == 2
    baseline = [s.points for s in old]
    assert baseline == [s.points for s in detect_curved_seams(g, p)]
    parts, geom, tree = import_assembly(path)
    assert len(parts) == len(tree.children) == 3
    seams = detect_assembly_seams(parts, geom)
    assert len(seams) == 2 and all(s.length == 300 and len(s.part_ids) == 2 for s in seams)


def test_circle_local_frames_pipeline_and_wire_format(tmp_path):
    parts, g, tree = import_assembly(PIPE)
    assert [n.name for n in tree.children] == ["base_plate", "vertical_pipe"]
    weld, = detect_assembly_seams(parts, g, sample_step_mm=5.)
    assert not detect_assembly_seams(parts, g, angle_range=(55., 80.))
    assert weld.part_ids == tuple(p.id for p in parts)
    assert len(weld.points) == 52 and weld.points[0] == weld.points[-1]
    assert weld.points[0] is not weld.points[-1]
    assert abs(weld.length/(80*pi)-1) < .01
    points = np.array([p.xyz for p in weld.points])
    # R34 is the bore of a real annular solid. Only R40 may survive.
    assert np.max(abs(np.linalg.norm(points[:, :2], axis=1)-40)) < .05
    assert max(abs(points[:, 2])) < .05
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    assert lengths.max() <= 5. and np.ptp(lengths) < 1e-7
    for p in weld.points:
        assert abs(p.groove_angle_deg-90) < .5
        assert np.linalg.norm(p.direction) == pytest.approx(1.)
        assert abs(np.dot(p.direction, p.xyz)) < 1e-6
        assert np.allclose(p.approach_dir, [p.xyz[0]/40, p.xyz[1]/40, 1]/np.sqrt(2.))
    project = Project(parts=parts, welds=[weld])
    path = tmp_path/"circle.weldproj"
    save_project(project, path)
    assert project == load_project(path)
    frames = weld_targets(project, weld)
    assert len(frames) == len(points)
    assert np.allclose(frames[0][1], frames[-1][1])
    for (_, matrix), point in zip(frames, weld.points):
        assert np.allclose(matrix[:3, 2], point.approach_dir)
        assert np.allclose(matrix[:3, 0], point.direction)
    weld.flip()
    assert np.allclose(weld_targets(project, weld)[0][1][:3, 0], -frames[0][1][:3, 0])


def test_oblique_plane_section_is_ellipse_with_varying_groove():
    axis = gp_Ax2(gp_Pnt(-30, 0, -30*np.sqrt(3)), gp_Dir(1, 0, np.sqrt(3)))
    cylinder = BRepPrimAPI_MakeCylinder(axis, 30., 170.).Shape()
    above = BRepPrimAPI_MakeBox(gp_Pnt(-120, -120, 0), 240., 240., 170.).Shape()
    inclined = BRepAlgoAPI_Common(cylinder, above).Shape()
    data = assembly_bytes("tilt", [("plate", box(240, 240, 20), (-120, -120, -20), 0),
                                   ("inclined", inclined, (0, 0, 0), 0)])
    parts, g, _ = read_assembly(data, "tilt.step")
    seam, = detect_assembly_seams(parts, g, sample_step_mm=3.)
    x, y, z = np.array([p.xyz for p in seam.points]).T
    assert np.max(abs(np.hypot(x*np.sqrt(.75), y)-30)) < 1e-5
    assert np.max(abs(z)) < 1e-5 and seam.points[0] == seam.points[-1]
    angles = [p.groove_angle_deg for p in seam.points]
    assert min(angles) == pytest.approx(60., abs=.1) and max(angles) == pytest.approx(120., abs=.1)
    chord = np.linalg.norm(np.diff(np.column_stack((x, y, z)), axis=0), axis=1)
    assert np.ptp(chord) < .01 and chord.max() < 3.001


def test_pipe_pipe_saddle_exact_surfaces_and_local_angles():
    main = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-100, 0, 0), gp_Dir(1, 0, 0)), 55., 200.).Shape()
    branch = BRepPrimAPI_MakeCylinder(20., 100.).Shape()
    source = assembly_bytes("saddle", [("main", main, (0, 0, 0), 0), ("branch", branch, (0, 0, 0), 0)])
    parts, g, _ = read_assembly(source, "saddle.step")
    weld, = detect_assembly_seams(parts, g, sample_step_mm=2.)
    assert weld.points[0] == weld.points[-1] and len(weld.points) > 60
    x, y, z = np.array([p.xyz for p in weld.points]).T
    assert np.max(abs(np.hypot(x, y)-20)) < .001 and np.max(abs(np.hypot(y, z)-55)) < .001
    assert np.ptp(z) > 3.
    angles = np.degrees(np.arccos(-y*y/(55*20)))
    assert np.allclose(angles, [p.groove_angle_deg for p in weld.points], atol=1e-4)
    for a, b in zip(weld.points, weld.points[1:]):
        assert np.dot(a.direction, b.direction) > .95
        assert np.dot(a.direction, np.subtract(b.xyz, a.xyz)) > 0


@pytest.mark.parametrize("part_index", [0, 1])
def test_stale_seam_blocked_until_redetected(tmp_path, part_index):
    parts, g, _ = import_assembly(PIPE)
    project = Project(parts=parts, welds=detect_assembly_seams(parts, g))
    weld, = project.welds
    matrices = {p.id: p.matrix for p in parts}
    for p in parts:
        m = list(p.matrix)
        m[3] += 15.
        p.matrix = tuple(m)
    assert not affected_welds(project, matrices)  # no relative motion
    assert weld.points[0].xyz == pytest.approx((55., 0., 0.))
    part = parts[part_index]
    new = list(part.matrix)
    new[11] += .2 if part_index == 1 else -.2
    assert move_part(project, part, new) == (weld.id,)
    assert weld.needs_recompute
    path = tmp_path/"stale.weldproj"
    save_project(project, path)
    restored = load_project(path)
    with pytest.raises(WeldError, match="ERR_STALE_WELD"):
        weld_targets(restored, restored.welds[0])
    assert not detect_assembly_seams(parts, g, gap_tol_mm=.1)
    updated, = detect_assembly_seams(parts, g, gap_tol_mm=.3)
    assert not updated.needs_recompute and updated.part_ids == weld.part_ids


@pytest.mark.parametrize("stem", ["demo_project", "demo_mvp2_cell"])
def test_old_wire_documents_unchanged(stem, tmp_path):
    original = EXAMPLES/(stem+".weldproj")
    p = load_project(original)
    assert all(w.part_ids == (w.part_id,) for w in p.welds)
    assert all(s.passes == () for s in p.settings)
    path = tmp_path/original.name
    save_project(p, path)
    with ZipFile(original) as before, ZipFile(path) as after:
        assert before.namelist() == after.namelist()
        for key in before.namelist():
            assert before.read(key) == after.read(key)


def three_pass():
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    p.settings[0].passes = (PassSpec("root"), PassSpec("fill_1", 1.5, 2., 1., 1., 10., 23., 175., True, 2.5),
                            PassSpec("cap", -1., 4., -1., -1., 8., 24., 180., False))
    m = p.robots[0]
    p.programs = [make_program(p, m, p.welds)]
    return p, m, load_urdf(m, p.assets)


@pytest.mark.parametrize("field,value", [
    ("speed_mm_s", 0), ("weave", 1), ("speed_mm_s", "fast"), ("current_a", -1),
    ("voltage_v", False), ("weave_width_mm", -1.), ("travel_angle_delta_deg", 100),
    ("work_angle_delta_deg", 23.), ("name", "  "), ("lateral_offset_mm", float("nan")),
    ("height_offset_mm", float("inf")),
])
def test_pass_constraints_on_save_and_in_memory(tmp_path, field, value):
    p, m, _ = three_pass()
    p.settings[0].passes = (replace(PassSpec("root"), **{field: value}),)
    with pytest.raises(WeldError, match="ERR_SCHEMA|ERR_CORRUPT_JSON"):
        save_project(p, tmp_path/"bad.weldproj")
    with pytest.raises(WeldError, match="ERR_SCHEMA"):
        make_program(p, m, p.welds)


@pytest.mark.parametrize("case,code", [
    ("dangling", "ERR_REFERENCE"), ("primary", "ERR_REFERENCE"), ("duplicate", "ERR_SCHEMA"),
    ("unknown_pass", "ERR_SCHEMA"), ("unknown_point", "ERR_SCHEMA"), ("wrong_type", "ERR_SCHEMA"),
    ("bad_index", "ERR_REFERENCE"), ("home_pass", "ERR_REFERENCE"),
])
def test_strict_package_references_and_closed_schema(tmp_path, case, code):
    project, _, _ = three_pass()
    path = tmp_path/"bad.weldproj"
    save_project(project, path)
    with ZipFile(path) as z:
        files = {name: z.read(name) for name in z.namelist()}
    docs = {k: json.loads(v) for k, v in files.items() if k.endswith(".json")}
    weld = docs["welds.json"][0]
    spec = docs["settings.json"][0]["passes"][0]
    segments = docs["program.json"]["programs"][0]["segments"]
    if case == "dangling":
        weld["part_ids"] = [weld["part_id"], "missing"]
    elif case == "primary":
        weld["part_ids"] = ["other", weld["part_id"]]
    elif case == "duplicate":
        weld["part_ids"] = [weld["part_id"]]*2
    elif case == "unknown_pass":
        spec["extra"] = 4
    elif case == "unknown_point":
        weld["points"][0]["extra"] = True
    elif case == "wrong_type":
        spec["current_a"] = "160"
    elif case == "bad_index":
        segments[3]["pass_index"] = 3
    else:
        segments[0]["pass_index"] = 0
    with ZipFile(path, "w") as z:
        for key, value in files.items():
            z.writestr(key, json.dumps(docs[key]) if key in docs else value)
    with pytest.raises(WeldError, match=code):
        load_project(path)


def test_multipass_roundtrip_solved_fk_duration_and_reports(tmp_path):
    p, m, kin = three_pass()
    original = p.programs[0]
    assert len(original.segments) == 13
    assert [s.pass_index for s in original.segments] == [None]+[0]*4+[1]*4+[2]*4
    path = tmp_path/"three.weldproj"
    save_project(p, path)
    restored = load_project(path)
    assert p == restored
    assert isinstance(restored.settings[0].passes, tuple)
    assert all(isinstance(s, PassSpec) for s in restored.settings[0].passes)
    s = plan_program(restored, restored.robots[0], kin, restored.welds, program=restored.programs[0])
    assert s.matches_source(p, m) and s.status == "CLEAR" and s.report.code_counts == {}
    assert len(s.frames) == len(s.report.samples)
    assert all(a.t_s < b.t_s for a, b in zip(s.frames, s.frames[1:]))
    ir = build_ir(p, s)
    assert len(ir.weld_summaries) == 3 and not ir.unsafe
    for i, (spec, summary) in enumerate(zip(p.settings[0].passes, ir.weld_summaries)):
        assert summary.pass_index == i and summary.process.pass_name == spec.name
        assert (summary.work_angle_deg, summary.travel_angle_deg) == [(68., 0.), (69., 1.), (67., -1.)][i]
        pts = [pt for pt in ir.points if pt.pass_index == i and pt.phase == "weld"]
        assert [pt.arc_event for pt in pts] == ["start"]+["none"]*29+["end"]
        assert pts[-1].t_s-pts[0].t_s == pytest.approx([25., 30., 37.5][i])
        frame = evaluate_timeline(s, pts[0].t_s)
        assert frame.phase == "weld" and s.program.segments[frame.segment_index].pass_index == i
        y, z = [(0., 0.), (-3.5, .5), (-3., 5.)][i]
        expected = np.array([-150, -5+y/np.sqrt(2), z/np.sqrt(2)])
        assert np.linalg.norm(frame.tcp_matrix[:3, 3]-expected) < 1e-5
        a, b = np.radians([summary.work_angle_deg, summary.travel_angle_deg])
        assert np.allclose(frame.tcp_matrix[:3, 2],
                           [-np.sin(b), -np.cos(a)*np.cos(b), np.sin(a)*np.cos(b)], atol=1e-6)
    ls = export_program("fanuc_ls", p, s).text
    assert ls.count("Arc Start[") == ls.count("Arc End[") == 3
    assert ls.count("Weave Sine[2]") == ls.count("Weave End") == 1 and "Weave width 2.5 mm" in ls
    assert all(phrase in ls for phrase in ("22V 160A", "23V 175A", "24V 180A", "8mm/sec"))
    md = export_report(p, s).text
    assert all(spec.name in md for spec in p.settings[0].passes)
    data = json.loads(export_report(p, s, fmt="json").content)
    assert [v["current_a"] for v in data["welds"]] == [160., 175., 180.]
    rows = list(csv.DictReader(StringIO(export_report(p, s, fmt="csv").text)))
    assert len(rows) == 13 and [r["pass_name"] for r in rows if r["phase"] == "weld"] == ["root", "fill_1", "cap"]
    p.settings[0].passes = (PassSpec("changed"),)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("fanuc_ls", p, s)
    with pytest.raises(WeldError, match="ERR_PROGRAM"):
        plan_program(p, m, kin, p.welds, program=original)


def test_legacy_program_expands_without_mutating_source(tmp_path):
    p, m, kin = three_pass()
    template = load_project(EXAMPLES/"demo_mvp2_cell.weldproj").programs[0]
    s = plan_program(p, m, kin, p.welds, program=template)
    assert len(template.segments) == 5 and all(seg.pass_index is None for seg in template.segments)
    assert s.status == "CLEAR" and len({seg.id for seg in s.program.segments}) == 13
    assert [seg.speed_mm_s for seg in s.program.segments if seg.phase == "weld"] == [12., 10., 8.]
    p.programs = [s.program]
    path = tmp_path/"expanded.weldproj"
    save_project(p, path)
    assert load_project(path) == p


def test_multipass_rrt_and_failed_pass_blocks_export():
    p, m, kin = three_pass()
    placement = np.eye(4)
    placement[:3, 3] = [-84., 26., 180.]
    p.fixtures.append(Fixture("高挡板", (), dict(kind="box", size_mm=[52., 32., 340.]),
                              tuple(placement.ravel().tolist()), id="barrier"))
    solved = plan_program(p, m, kin, p.welds, rrt_max_iters=25, positioner_joints=[{"A1": [0.]}])
    assert solved.transitions_rrt == (1,) and solved.status == "CLEAR"
    assert export_program("fanuc_ls", p, solved).text.count("Arc Start[") == 3
    p.fixtures.pop()
    p.settings[0].passes = (PassSpec("root"), PassSpec("bad", work_angle_delta_deg=-23.))
    blocked = plan_program(p, m, kin, p.welds, use_rrt=False)
    assert blocked.status == "COLLISION"
    assert any(blocked.frames[c.index].segment_index == 7 for c in blocked.report.conflicts)
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("fanuc_ls", p, blocked)
