"""10 mm TCP reachability map at the table home pose. No collision verdicts."""
import json
from pathlib import Path

import numpy as np

from weldstudio import EXAMPLES
from weldstudio.core.project_io import load_project
from weldstudio.robot.kinematics import solve_ik
from weldstudio.robot.urdf_loader import load_urdf
from weldstudio.trajectory.plan import weld_targets


def preflight(project):
    model = project.robots[0]
    kin = load_urdf(model, project.assets)
    base_inv = np.linalg.inv(np.reshape(model.base_matrix, (4, 4)))
    tcp_inv = np.linalg.inv(np.reshape(project.cell.tcp_matrix, (4, 4)))
    cells = []
    for weld in project.welds:
        poses = weld_targets(project, weld)
        for height in range(0, 31, 10):
            for lateral in (-10, 0, 10):
                previous = None
                for distance, pose in poses:
                    tcp = pose.copy()
                    tcp[:3, 3] += lateral*tcp[:3, 1] + height*tcp[:3, 2]
                    result = solve_ik(kin, base_inv @ tcp @ tcp_inv, prev_q=previous)
                    previous = result.solution.q_deg if result.solution else None
                    cells.append(dict(weld_id=weld.id, along_mm=distance, lateral_mm=lateral,
                                      height_mm=height, xyz_mm=tcp[:3, 3].tolist(),
                                      reachable=previous is not None,
                                      codes=[d.code for d in result.diagnostics]))
    return dict(grid_mm=10, frame="world, external axes at home", robot=model.name,
                checked=len(cells), reachable=sum(c["reachable"] for c in cells),
                collision_checked=False, cells=cells)


if __name__ == "__main__":
    output = Path(__file__).resolve().parents[1]/"outputs"/"mvp2_verification"/"preflight.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = preflight(load_project(EXAMPLES/"demo_mvp2_cell.weldproj"))
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(output, report["reachable"], "/", report["checked"])
