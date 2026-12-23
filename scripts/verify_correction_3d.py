"""Exercise independent sensor sampling, planning, export gates and reports."""
import csv
from dataclasses import asdict
from io import StringIO
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from weldstudio import EXAMPLES
from weldstudio.cad.importer import read_geometry
from weldstudio.core.project_io import load_project
from weldstudio.correction import (
    load_offsets_csv, manual_correction, plan_touch_points, sample_cad_point_cloud, save_offsets_csv,
    simulate_touch_probe, solve_icp_correction, solve_touch_correction,
)
from weldstudio.correction.common import matrix, parameters
from weldstudio.export import export_program
from weldstudio.export.report import export_report
from weldstudio.robot.urdf_loader import load_urdf
from weldstudio.trajectory.plan import plan_program

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"
SEED = 20261223


def errors(expected, measured):
    a, b = matrix(expected.offset_matrix), matrix(measured.offset_matrix)
    delta = np.linalg.norm(a[:3, 3]-b[:3, 3])
    angle = Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()
    return dict(translation_error_mm=float(delta), rotation_error_deg=float(np.degrees(angle)),
                truth=parameters(expected), recovered=parameters(measured))


def verify():
    OUT.mkdir(parents=True, exist_ok=True)
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    part, model = p.parts[0], p.robots[0]
    geometry = read_geometry(part)
    kin = load_urdf(model, p.assets)
    offsets = {"*": manual_correction(1., -2., .5, 0., .5, 1.),
               "W001": manual_correction(3., 0., 1., .25)}
    save_offsets_csv(offsets, OUT/"offsets_3d.csv")
    manual = load_offsets_csv(OUT/"offsets_3d.csv")
    assert manual.keys() == offsets.keys()
    for key in offsets:
        assert np.allclose(offsets[key].offset_matrix, manual[key].offset_matrix)

    truth = manual_correction(5., -3.5, 2., 1.5, -2., 3.)
    plan = plan_touch_points(part, geometry)
    measured = simulate_touch_probe(part, geometry, truth.offset_matrix, plan, seed=SEED)
    touch = solve_touch_correction(plan, measured)
    a = errors(truth, touch.result)
    assert touch.converged and a["translation_error_mm"] < .05 and a["rotation_error_deg"] < .1

    truth = manual_correction(8., -6., 4., 2.5, -3., 5.)
    cloud = sample_cad_point_cloud(part, geometry, true_offset_matrix=truth.offset_matrix,
                                   noise_mm=.15, outlier_ratio=.10, seed=SEED)
    icp = solve_icp_correction(part, geometry, cloud, seed=SEED)
    b = errors(truth, icp.result)
    assert icp.converged and b["translation_error_mm"] < .3 and b["rotation_error_deg"] < .3
    report = dict(seed=SEED, manual=dict(csv_targets=list(manual), result=asdict(manual["*"])),
                  touch=dict(**asdict(touch), **a, planned=len(plan.points),
                             misses=sum(m.reason == "miss" for m in measured),
                             blocked=sum(m.reason == "other_face" for m in measured)),
                  icp=dict(**asdict(icp), **b, points=len(cloud), noise_mm=.15, outlier_ratio=.10))
    for correction in (manual["*"], touch.result, icp.result):
        solved = plan_program(p, model, kin, p.welds, program=p.programs[0], correction=correction)
        assert solved.status == "CLEAR" and not solved.report.code_counts and solved.matches_source(p, model)
        ls = export_program("fanuc_ls", p, solved)
        assert ls.is_complete and not ls.metadata["unsafe"] and ls.text.count("Arc Start[") == 1
        prefix = "verify_"+correction.method
        (OUT/(prefix+".ls")).write_bytes(ls.content)
        sizes = {}
        for fmt in ("json", "csv", "md"):
            data = export_report(p, solved, fmt=fmt)
            (OUT/(prefix+"."+fmt)).write_bytes(data.content)
            sizes[fmt] = len(data.content)
            if fmt == "json":
                metadata = json.loads(data.content)["correction"]
                assert tuple(metadata["offset_matrix"]) == correction.offset_matrix
                assert metadata["method"] == correction.method and metadata["confidence"] == correction.confidence
            elif fmt == "csv":
                rows = list(csv.DictReader(StringIO(data.text)))
                assert len(rows) == 5 and all(r["correction_method"] == correction.method for r in rows)
            else:
                assert "传感纠偏" in data.text and correction.method in data.text
        report[correction.method]["plan"] = dict(status=solved.status, code_counts=solved.report.code_counts,
                                                stations=len(solved.frames), fanuc_points=ls.metadata["point_count"],
                                                report_bytes=sizes)
    assert p == load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    path = OUT/"verify_correction_3d.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(path, a, b)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable verification")
    verify()
