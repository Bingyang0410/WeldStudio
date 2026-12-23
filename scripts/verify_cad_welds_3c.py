"""Rebuild offline 3c evidence from the two assemblies and the untouched six-axis demo."""
import csv
from dataclasses import asdict
from io import StringIO
import json
from math import pi
from pathlib import Path

import numpy as np

from weldstudio import EXAMPLES
from weldstudio.cad.importer import import_assembly, read_geometry
from weldstudio.core.models import PassSpec, Project
from weldstudio.core.project_io import load_project, save_project
from weldstudio.export import export_program
from weldstudio.export.report import export_report
from weldstudio.robot.urdf_loader import load_urdf
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.playback import evaluate_timeline
from weldstudio.trajectory.program import make_program
from weldstudio.welds.detector import detect_assembly_seams

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"


def inspect_assembly(stem):
    parts, geometry, tree = import_assembly(EXAMPLES/(stem+".step"))
    welds = detect_assembly_seams(parts, geometry)
    assert len(parts) == 2 and welds
    ids = tuple(p.id for p in parts)
    assert all(w.part_ids == ids and w.part_id == ids[0] for w in welds)
    project = Project(stem, parts, welds)
    path = OUT/(stem+".weldproj")
    save_project(project, path)
    reopened = load_project(path)
    assert project == reopened
    restored = {p.id: read_geometry(p) for p in reopened.parts}
    again = detect_assembly_seams(reopened.parts, restored)
    assert len(welds) == len(again)
    for before, after in zip(welds, again):
        assert before.part_ids == after.part_ids
        assert np.allclose([p.xyz for p in before.points], [p.xyz for p in after.points], atol=1e-6, rtol=0)
    info = dict(tree=asdict(tree), names=[p.name for p in parts], seam_count=len(welds),
                lengths_mm=[w.length for w in welds], part_ids=ids, package=path.name,
                roundtrip_equal=project == reopened, redetected=len(again))
    if stem == "two_part_lap_assembly":
        assert tree.children[1].children[0].part_id == ids[1]
        assert info["names"] == ["support_plate", "upright_rib"]
        assert np.allclose(parts[1].matrix[3:12:4], [-60, -14, 0], atol=1e-8)
        assert sorted(info["lengths_mm"]) == [10., 10., 140., 140.]
    else:
        assert info["names"] == ["base_plate", "vertical_pipe"]
        assert np.allclose(parts[0].matrix[3:12:4], [-110, -90, -12])
        circle, = welds
        x, y, z = np.array([p.xyz for p in circle.points]).T
        err_r = float(max(abs(np.hypot(x, y)-40.)))
        err_z = float(max(abs(z)))
        err_a = max(abs(p.groove_angle_deg-90) for p in circle.points)
        err_l = abs(circle.length/(80*pi)-1)
        assert circle.points[0] == circle.points[-1] and err_r < .05 and err_z < .05
        assert err_l < .01 and err_a < .5
        info["circle"] = dict(radius_mm=40., theoretical_length_mm=80*pi, points=len(x),
                              length_mm=circle.length, length_relative_error=err_l,
                              max_radius_error_mm=err_r, max_z_error_mm=err_z,
                              max_groove_error_deg=err_a, closed=True)
    return info


def inspect_passes():
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    m = p.robots[0]
    k = load_urdf(m, p.assets)
    specs = (PassSpec("root", speed_mm_s=12.),
             PassSpec("fill_1", 1.5, 2., 1., 1., 10., 23., 175., True, 2.5),
             PassSpec("cap", -1., 4., -1., -1., 8., 24., 180., False))
    p.settings[0].passes = specs
    p.programs = [make_program(p, m, p.welds)]
    path = OUT/"three_pass_3c.weldproj"
    save_project(p, path)
    reopened = load_project(path)
    assert p == reopened
    p = reopened
    solved = plan_program(p, p.robots[0], k, p.welds, program=p.programs[0])
    assert solved.status == "CLEAR" and not solved.report.code_counts and len(solved.program.segments) == 13
    rows = []
    # Independent analytic frame for W001. X is the travel direction.
    normal = np.array([0., -1., 1.])/np.sqrt(2.)
    lateral = np.array([0., -1., -1.])/np.sqrt(2.)
    for i, spec in enumerate(specs):
        idx = 3+4*i
        frames = [f for f in solved.frames if f.segment_index == idx]
        assert all(f.phase == "weld" for f in frames) and len(frames) == 31
        expected = spec.lateral_offset_mm*lateral+spec.height_offset_mm*normal
        actual = np.array([f.tcp_matrix[:3, 3] for f in frames])
        offsets = actual-np.linspace([-150., -5., 0.], [150., -5., 0.], 31)
        err = float(np.max(np.linalg.norm(offsets-expected, axis=1)))
        work, travel = np.radians([68.+spec.work_angle_delta_deg, spec.travel_angle_delta_deg])
        handle = np.array([-np.sin(travel), -np.cos(work)*np.cos(travel), np.sin(work)*np.cos(travel)])
        err_dir = max(float(np.linalg.norm(f.tcp_matrix[:3, 2]-handle)) for f in frames)
        duration = frames[-1].t_s-frames[0].t_s
        assert err <= .1 and err_dir <= .001 and abs(duration-300./spec.speed_mm_s) < 1e-8
        rows.append(dict(spec=asdict(spec), segment_index=idx, points=len(frames), duration_s=duration,
                         expected_offset_mm=expected.tolist(), measured_offset_mm=offsets[0].tolist(),
                         max_position_error_mm=err, max_axis_vector_error=err_dir))
    for left, right in zip(solved.frames, solved.frames[1:]):
        frame = evaluate_timeline(solved, (left.t_s+right.t_s)/2)
        assert frame.status == "CLEAR" and frame.joints_deg is not None
    ls = export_program("fanuc_ls", p, solved, program_name="PASS3C")
    starts, ends = ls.text.count("Arc Start["), ls.text.count("Arc End[")
    assert starts == ends == 3 and ls.text.count("Weave Sine[") == 1
    assert ls.is_complete and not ls.metadata["unsafe"]
    (OUT/"three_pass_3c.ls").write_bytes(ls.content)
    reports = {}
    for fmt in ("md", "json", "csv"):
        report = export_report(p, solved, fmt=fmt)
        assert all(spec.name in report.text for spec in specs)
        (OUT/("three_pass_3c."+fmt)).write_bytes(report.content)
        reports[fmt] = len(report.content)
        if fmt == "json":
            welds = json.loads(report.text)["welds"]
            assert [(w["voltage_v"], w["current_a"], w["speed_mm_s"]) for w in welds] == [
                (22, 160, 12), (23, 175, 10), (24, 180, 8)]
        if fmt == "csv":
            assert len(list(csv.DictReader(StringIO(report.text)))) == 13
    return dict(status=solved.status, code_counts=solved.report.code_counts, stations=len(solved.frames),
                duration_s=solved.duration_s, segments=len(solved.program.segments), passes=rows,
                lifted=solved.transitions_lifted, rrt=solved.transitions_rrt,
                playback_checks=len(solved.frames)-1, arc_starts=starts, arc_ends=ends,
                fanuc_points=ls.metadata["point_count"], report_bytes=reports)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification")
    OUT.mkdir(parents=True, exist_ok=True)
    data = {name: inspect_assembly(name) for name in ("pipe_plate_assembly", "two_part_lap_assembly")}
    data["multipass"] = inspect_passes()
    result = OUT/"verify_cad_welds_3c.json"
    result.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(result)
