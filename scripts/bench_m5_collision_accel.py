"""Same-process differential benchmark. Production STEP stays in memory only."""
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from weldstudio import EXAMPLES
from weldstudio.cad.importer import import_part
from weldstudio.collision import scene
from weldstudio.collision.checker import reference_collision
from weldstudio.core.models import Fixture, Project
from weldstudio.core.project_io import load_project
from weldstudio.robot import load_robot
from weldstudio.robot.mount import component_station
from weldstudio.robot.robot_lib import iaii_cas_root
from weldstudio.trajectory import optimize, plan, rrt
from weldstudio.trajectory.program import cell_mounts
from weldstudio.welds.creator import center_and_ground_parts
from weldstudio.welds.detector import detect_fillets

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"/"bench_m5_collision_accel.json"
ABB = iaii_cas_root()/"components"/"Robot"/"ABB"/"IRB2600-20_1.65.hecz"
SAMPLE = Path(r"E:\Welding Software\组立数模汇总\数模汇总\Sample_asm.stp")


def demo(angle):
    project = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    project.welds[0].work_angle_deg = angle
    return project


def tee(blocked):
    part, geo = import_part(EXAMPLES/"t_joint_assembly.step")
    project = Project(parts=[part])
    project.welds = detect_fillets(geo, part, .5, cell=project.cell)[:1]
    project, _ = component_station(project, ABB, ABB.read_bytes())
    if blocked:
        pose = (1., 0., 0., 96., 0., 1., 0., -200., 0., 0., 1., 152., 0., 0., 0., 1.)
        project.fixtures.append(Fixture("挡块", (), dict(kind="box", size_mm=[45]*3), pose, id="block"))
    else:
        project.welds[0].work_angle_deg = 68.
    return project


def assembly(names):
    part, geo = import_part(SAMPLE)
    project = Project(parts=[part])
    shift = center_and_ground_parts(project, {part.id: geo}).shift_mm
    welds = detect_fillets(geo, part, .5, cell=project.cell)
    by_name = {w.name: w for w in welds}
    # Route only the three named seams. All bodies and all triangles remain physical.
    project.welds = [by_name[name] for name in names]
    project, _ = component_station(project, ABB, ABB.read_bytes())
    return project, dict(shift_mm=shift, f6=len(welds), workpiece_triangles=len(geo.mesh.faces),
                         import_note="OCCT reports one unresolved reference; metrics cover transferred geometry.")


def compare_plans(before, after):
    """Exact ordered station comparison including all hits, simultaneous codes and joints."""
    assert before.status == after.status
    assert before.cancelled == after.cancelled
    assert before.report.code_counts == after.report.code_counts
    assert before.transitions_retried == after.transitions_retried
    assert before.transitions_lifted == after.transitions_lifted
    assert before.transitions_rrt == after.transitions_rrt
    assert len(before.frames) == len(before.report.samples) == len(after.frames) == len(after.report.samples)
    for i, (a, b, x, y) in enumerate(zip(before.frames, after.frames, before.report.samples,
                                         after.report.samples, strict=True)):
        assert (a.phase, a.segment_index, a.status, a.t_s) == (b.phase, b.segment_index, b.status, b.t_s), i
        assert a.joints_deg == b.joints_deg and a.positioner_joints == b.positioner_joints, i
        assert x.hits == y.hits and x.codes == y.codes and x.matrix == y.matrix, i
        assert a.diagnostics == b.diagnostics and x.diagnostics == y.diagnostics, i
    return len(before.frames)


def run(project, reference, search):
    """Time non-overlapping IK and collision calls, including RRT intermediate samples."""
    model = project.robots[0]
    kin = load_robot(model, project.assets)  # fresh mesh caches on each side
    stats = dict(ik_s=0., collision_s=0., ik_calls=0, world_checks=0)
    checks, plans, routes = [], [], []
    original_world = scene.check_world
    original_ik = scene.solve_ik
    original_rrt = plan.plan_rrt_connect

    def world(*args, **kwargs):
        start = perf_counter()
        hits = original_world(*args, **kwargs)
        stats["collision_s"] += perf_counter()-start
        stats["world_checks"] += 1
        checks.append(tuple(hits))
        return hits

    def ik(*args, **kwargs):
        start = perf_counter()
        result = original_ik(*args, **kwargs)
        stats["ik_s"] += perf_counter()-start
        stats["ik_calls"] += 1
        return result

    def route(*args, **kwargs):
        start = perf_counter()
        result = original_rrt(*args, **kwargs)
        routes.append(dict(elapsed_s=perf_counter()-start, success=result.success, reason=result.reason,
                           iterations=result.iterations, waypoints=len(result.simplified_waypoints)))
        return result

    def solve(*args, **kwargs):
        result = plan.plan_program(*args, **kwargs)
        plans.append(result)
        return result

    with ExitStack() as stack:
        stack.enter_context(reference_collision() if reference else nullcontext())
        for module, name, fn in [(scene, "check_world", world), (rrt, "check_world", world),
                                 (scene, "solve_ik", ik), (plan, "solve_ik", ik),
                                 (plan, "plan_rrt_connect", route), (optimize, "plan_program", solve)]:
            stack.enter_context(patch.object(module, name, fn))
        start = perf_counter()
        static = scene.StaticScene(project, model, kin, mounts=cell_mounts(project))
        indexed = perf_counter()
        best = None
        if search:
            best = optimize.optimize_torch_angles(project, model, kin, project.welds[0],
                                                   static_scene=static, max_evaluations=20)
            assert best.evaluations == len(plans) == 20
        else:
            solve(project, model, kin, project.welds, static_scene=static, use_rrt=True)
        end = perf_counter()

    stats.update(index_s=indexed-start, plan_s=end-indexed, total_s=end-start, routes=routes,
                 robot_triangles=sum(len(o.mesh.faces) for key, o in static.indices.items()
                                     if key.startswith("link:")))
    stats["other_s"] = stats["plan_s"]-stats["ik_s"]-stats["collision_s"]
    for k in ("collision", "ik", "other"):
        stats[k+"_pct"] = round(100*stats[k+"_s"]/stats["plan_s"], 2)
    return stats, plans, checks, best


def compare(project, *, search=False):
    stats, plans, checks, best = run(project, True, search)
    print("  reference", stats["total_s"], "s", stats["world_checks"], "world checks", flush=True)
    fast, new, actual, optimum = run(project, False, search)
    assert stats["robot_triangles"] == fast["robot_triangles"]
    assert stats["ik_calls"] == fast["ik_calls"]
    assert best == optimum
    for a, b in zip(stats["routes"], fast["routes"], strict=True):
        assert all(a[k] == b[k] for k in a if k != "elapsed_s")
    for i, (a, b) in enumerate(zip(checks, actual, strict=True)):
        assert a == b, (i, a, b)
    count = sum(compare_plans(a, b) for a, b in zip(plans, new, strict=True))
    ratios = {k: stats[k]/fast[k] for k in ("index_s", "plan_s", "collision_s", "total_s")}
    data = dict(reference=stats, accelerated=fast, speedup=ratios, workpiece=project.parts[0].name,
                robot=project.robots[0].name, base=project.robots[0].base_matrix,
                seams=[dict(name=w.name, length_mm=w.length, work_angle_deg=w.work_angle_deg)
                       for w in project.welds], identical_stations=count, identical_world_checks=len(checks),
                match_pct=100, plans=[dict(status=s.status, stations=len(s.frames),
                                           code_counts=s.report.code_counts, rrt_segments=s.transitions_rrt)
                                     for s in plans])
    if search:
        data.update(evaluations=best.evaluations, optimum=asdict(best))
    print("  accelerated", fast["total_s"], "s", count, "stations equal", ratios, flush=True)
    return data


def main():
    if not __debug__:
        raise SystemExit("Run without -O so all differential assertions execute.")
    cases = {}
    if ABB.is_file():
        if SAMPLE.is_file() and SAMPLE.resolve().parent == SAMPLE.parent.resolve():
            for key, names, status in [("sample_rrt", ("W003", "W004", "W035"), "CLEAR"),
                                       ("sample_first_three", ("W005", "W011", "W012"), "COLLISION")]:
                print(key, names, flush=True)
                project, meta = assembly(names)
                row = compare(project)
                assert row["plans"][0]["rrt_segments"] and row["plans"][0]["status"] == status
                cases[key] = dict(**meta, **row)
        else:
            print("Authorized Sample_asm.stp unavailable, no shipbuilding measurements.")
        print("T joint, F9", flush=True)
        cases["abb_f9"] = compare(tee(True), search=True)
        print("T joint, F8", flush=True)
        cases["abb_clear"] = compare(tee(False))
        assert cases["abb_clear"]["plans"][0]["status"] == "CLEAR"
        assert cases["abb_clear"]["accelerated"]["robot_triangles"] == 52988
    else:
        print("Local ABB component unavailable, only measuring built-in URDF examples.")
    for angle, status in [(45, "COLLISION"), (68, "CLEAR")]:
        print("demo", angle, flush=True)
        row = compare(demo(angle))
        assert row["plans"][0]["status"] == status
        cases[f"demo_{angle}"] = row
    report = dict(cases=cases, backend="NumPy AABB hierarchy + paired SAT + two-way containment",
                  methodology="Same process, same project, fresh kinematics and scene per run. "
                  "Total = StaticScene (including CAD read) + planning. Input preparation and arm load excluded. "
                  "F9 covers all 20 candidate plans. Collision time includes every check_world call including RRT. "
                  "IK includes solve_ik calls. Other includes FK, assembly, scoring and orchestration. "
                  "Route times are nested in planning. All ordered hits including witnesses, stations, "
                  "diagnostic details, joints, code counts and search results checked for exact equality.")
    OUT.parent.mkdir(exist_ok=True, parents=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
