"""Repeatable numerical acceptance evidence for the two dimensioned fixtures."""
import json
from dataclasses import asdict
from math import dist
from pathlib import Path

from weldstudio import EXAMPLES
from weldstudio.cad.importer import import_part, read_geometry
from weldstudio.collision.checker import check_project
from weldstudio.core.project_io import load_project
from weldstudio.welds.detector import detect_fillets


def run():
    result = {"units": "mm", "angles": "deg", "step_mm": 10, "parts": {}, "runs": []}
    for name, half_length, offsets in [("t_joint_assembly.step", 150, [-5, 5]),
                                       ("l_bracket.step", 100, [8])]:
        part, geometry = import_part(EXAMPLES/name)
        welds = sorted(detect_fillets(geometry, part), key=lambda w: w.points[0].xyz[1])
        assert len(welds) == len(offsets)
        measurements = []
        for w, y in zip(welds, offsets):
            error = max(dist(w.points[0].xyz, [-half_length, y, 0]),
                        dist(w.points[-1].xyz, [half_length, y, 0]))
            angle_error = max(abs(p.groove_angle_deg-90) for p in w.points)
            assert error < .1 and angle_error < .5
            measurements.append(dict(start=w.points[0].xyz, end=w.points[-1].xyz, length=w.length,
                                     max_endpoint_error=error, max_angle_error=angle_error,
                                     approach=w.approach_dir))
        print(name, measurements)
        result["parts"][name] = dict(solids=len(geometry.solids), faces=len(geometry.faces),
                                     edges=len(geometry.edges), roots=measurements)
    project = load_project(EXAMPLES/"demo_project.weldproj")
    geometry = {p.id: read_geometry(p) for p in project.parts}
    for angle, expected in [(45., ["COLLISION", "CLEAR"]), (68., ["CLEAR", "CLEAR"])]:
        project.welds[0].work_angle_deg = angle
        reports = check_project(project, geometry)
        assert [r.status for r in reports.values()] == expected
        for weld in project.welds:
            r = reports[weld.id]
            print(weld.name, weld.work_angle_deg, r.status, len(r.conflicts), "/", len(r.samples))
            result["runs"].append(dict(name=weld.name, work_angle=weld.work_angle_deg,
                                       travel_angle=weld.travel_angle_deg, status=r.status,
                                       conflicts=len(r.conflicts), report=asdict(r)))
    folder = Path(__file__).resolve().parents[1]/"outputs"/"mvp1_verification"
    folder.mkdir(exist_ok=True, parents=True)
    (folder/"geometry.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
