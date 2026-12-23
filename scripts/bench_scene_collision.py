"""300-station, full-cell benchmark. The obstructed seam intentionally has hits."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

import ikpy
import numpy as np
import scipy
import trimesh

from weldstudio import EXAMPLES
from weldstudio.collision.scene import StaticScene, ScanTiming, scan_weld_cell
from weldstudio.core.models import Fixture, PE_COLLISION
from weldstudio.core.project_io import load_project
from weldstudio.robot.examples import demo_assets
from weldstudio.robot.urdf_loader import load_urdf

OUTPUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp2_verification"/"bench_scene.json"


def benchmark_cell():
    project = load_project(EXAMPLES/"demo_project.weldproj")
    assert project.parts[0].data == (EXAMPLES/"t_joint_assembly.step").read_bytes()
    robot, assets = demo_assets()
    # Base at (0, -680, 0), rotated +90 degrees around world Z.
    robot.base_matrix = (0., -1., 0., 0., 1., 0., 0., -680., 0., 0., 1., 0., 0., 0., 0., 1.)
    project.robots.append(robot)
    project.assets.update(assets)
    kin = load_urdf(robot, assets)
    cell = project.cell
    # Local +Z of the torch points back from the TCP to the handle. Mount the
    # top centre of the offset handle exactly on the physical flange.
    cell.tcp_matrix = (1., 0., 0., -.09*cell.length_mm, 0., -1., 0., 0.,
                       0., 0., -1., cell.stickout_clearance_mm+cell.length_mm, 0., 0., 0., 1.)
    project.fixtures.append(Fixture(
        "支承块", (project.parts[0].id,), dict(kind="box", size_mm=[20., 48., 20.]),
        (1., 0., 0., 145., 0., 1., 0., 0., 0., 0., 1., -22., 0., 0., 0., 1.), id="support"))
    return project, robot, kin, project.welds[0]


def main():
    start = perf_counter()
    project, robot, kin, weld = benchmark_cell()
    loaded = perf_counter()
    scene = StaticScene(project, robot, kin)
    indexed = perf_counter()
    def tree_ids():
        return {id(tree) for obs in scene.indices.values() for tree in (obs.tree, *obs.solid_trees)}

    trees = tree_ids()
    timing = ScanTiming()
    step_mm = float(np.nextafter(weld.length/299., np.inf))
    report = scan_weld_cell(project, robot, kin, weld, static_scene=scene, step_mm=step_mm, timing=timing)
    finished = perf_counter()
    reused = tree_ids() == trees
    links = [o.mesh for key, o in scene.indices.items() if key.startswith("link:")]
    stats = dict(
        link_meshes=len(links), link_faces=sum(len(mesh.faces) for mesh in links),
        links_watertight=all(mesh.is_watertight for mesh in links),
        stations=len(report.samples), status=report.status, code_counts=report.code_counts,
        conflict_stations=len(report.conflicts), solver_calls=sum(timing.attempts),
        load_s=loaded-start, static_build_s=indexed-loaded, scan_s=finished-indexed,
        total_s=finished-start, ik_s=sum(timing.ik_ms)/1000,
        collision_s=sum(timing.collision_ms)/1000,
        station_median_ms=float(np.median(timing.station_ms)),
        station_p95_ms=float(np.percentile(timing.station_ms, 95)),
        index_count=len(scene.indices), rtree_count=len(trees), reused=reused,
    )
    data = dict(
        versions=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                      ikpy=ikpy.__version__, trimesh=trimesh.__version__),
        conditions=dict(robot=robot.name, workpiece=project.parts[0].name, weld=weld.name,
                        base_matrix=robot.base_matrix, flange_tcp=project.cell.tcp_matrix,
                        fixture=asdict(project.fixtures[0]), step_mm=step_mm, fcl=False,
                        work_angle=weld.work_angle_deg, travel_angle=weld.travel_angle_deg,
                        mesh_faces={key: len(o.mesh.faces) for key, o in scene.indices.items()},
                        allowed_pairs=sorted(scene.allowed_pairs),
                        scope="total includes model and CAD load, scene indices and scan; excludes imports and JSON I/O",
                        collision_scope="link FK, world assembly, TCP recheck and all contact checks"),
        summary=stats, timing=asdict(timing), report=asdict(report),
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(stats, indent=2))
    print(OUTPUT)
    if not (stats["link_meshes"] == 8 and stats["links_watertight"] and stats["link_faces"] == 768
            and stats["stations"] == 300 and reused and all(s.joints is not None for s in report.samples)
            and set(report.code_counts) == {PE_COLLISION} and 0 < len(report.conflicts) < 300):
        raise SystemExit("Incomplete scan or unexpected diagnostics")
    if stats["total_s"] > 10.:
        raise SystemExit("Fixed-cell 10 s budget missed")


if __name__ == "__main__":
    main()
