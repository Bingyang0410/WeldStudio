"""Real rays, independent noisy points, observability and corrected program exports."""
from copy import deepcopy
import csv
from dataclasses import replace
from io import StringIO
import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import trimesh

from weldstudio import EXAMPLES
from weldstudio.cad.importer import Geometry, import_assembly, read_geometry
from weldstudio.core.models import IDENTITY, Project, WeldError
from weldstudio.core.project_io import load_project
from weldstudio.correction import (
    apply_correction, load_offsets_csv, manual_correction, plan_touch_points, sample_cad_point_cloud,
    save_offsets_csv, simulate_touch_probe, solve_icp_correction, solve_touch_correction,
)
from weldstudio.correction.common import matrix, transform
from weldstudio.correction.icp import _kabsch
from weldstudio.correction.manual import FIELDS
from weldstudio.export import export_program
from weldstudio.export.report import export_report
from weldstudio.robot.urdf_loader import load_urdf
from weldstudio.trajectory.plan import plan_program
from weldstudio.welds.detector import detect_assembly_seams


@pytest.fixture(scope="module")
def demo():
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    return p, p.parts[0], read_geometry(p.parts[0])


def accuracy(expected, measured, mm, degrees):
    a, b = matrix(expected.offset_matrix), matrix(measured.offset_matrix)
    assert np.linalg.det(b[:3, :3]) == pytest.approx(1.)
    assert np.linalg.norm(a[:3, 3]-b[:3, 3]) < mm
    assert np.degrees(Rotation.from_matrix(a[:3, :3].T @ b[:3, :3]).magnitude()) < degrees


def test_world_manual_csv_unicode_and_gimbal_lock(tmp_path):
    move = manual_correction(5, -3, 1, 90, 0, 90, confidence=.87)
    assert np.allclose(transform([0, 1, 0], matrix(move.offset_matrix)), [5, -3, 2])
    assert manual_correction().offset_matrix == IDENTITY
    data = {"*": move, "打底,01": manual_correction(-1, 2, 3, 10, 90, 20)}
    path = tmp_path/"偏置.csv"
    save_offsets_csv(data, path)
    recovered = load_offsets_csv(path)
    assert recovered.keys() == data.keys() and recovered["*"].confidence == .87
    for key in data:
        accuracy(data[key], recovered[key], 1e-10, 1e-9)
    buffer = StringIO()
    save_offsets_csv({"*": manual_correction()}, buffer)
    assert buffer.getvalue().splitlines()[0] == ",".join(FIELDS)


@pytest.mark.parametrize("kwargs", [{"dx_mm": np.nan}, {"rz_deg": np.inf}, {"ry_deg": True},
                                    {"confidence": -.01}, {"confidence": 1.1}])
def test_manual_bad_number(kwargs):
    with pytest.raises(WeldError, match="ERR_CORRECTION"):
        manual_correction(**kwargs)


@pytest.mark.parametrize("line", ["=1+2", " -1", "+SUM(A)", "@evil", "", "\t=2"])
def test_unsafe_offset_csv_both_directions(line):
    with pytest.raises(WeldError, match="ERR_INVALID_CSV"):
        load_offsets_csv(StringIO(",".join(FIELDS)+"\n"+line+",0,0,0,0,0,0"))
    with pytest.raises(WeldError, match="ERR_INVALID_CSV"):
        save_offsets_csv({line: manual_correction()}, StringIO())


@pytest.mark.parametrize("text", ["", "*,0,0,3", "*,0,0,nan,0,0,0", "*,inf,2,3,4,5,6",
                                   "W,0,0,0,0,0,1\nW,0,0,0,0,0,0", "*,0,-3,4,5,6,=7"])
def test_bad_offset_csv(text):
    with pytest.raises(WeldError, match="ERR_INVALID_CSV"):
        load_offsets_csv(",".join(FIELDS)+"\n"+text)


def test_apply_selection_closure_and_world_rotation():
    parts, g, _ = import_assembly(EXAMPLES/"pipe_plate_assembly.step")
    weld, = detect_assembly_seams(parts, g)
    p = Project(parts=parts, welds=[weld])
    other = deepcopy(weld)
    other.id, other.part_ids, other.part_id = "free", (), None
    p.welds.append(other)
    original = deepcopy(p)
    offset = manual_correction(1, 2, 3, 45, -25, 90)
    m = matrix(offset.offset_matrix)
    a = apply_correction(p, offset, weld_ids=[weld.id])
    b = apply_correction(p, offset, part_ids=[parts[1].id])
    assert a == b and a.welds[1] == other and a.welds[1] is not other and p == original
    for past, moved in zip(parts, a.parts):
        assert np.allclose(matrix(moved.matrix), m @ matrix(past.matrix))
    for past, moved in zip(weld.points, a.welds[0].points):
        assert np.allclose(moved.xyz, transform(past.xyz, m))
        assert np.allclose(moved.approach_dir, m[:3, :3] @ past.approach_dir)
        assert np.allclose(moved.direction, m[:3, :3] @ past.direction)
    with pytest.raises(WeldError, match="ERR_REFERENCE"):
        apply_correction(p, offset, part_ids=["lost"])
    with pytest.raises(WeldError, match="ERR_INVALID_MATRIX"):
        apply_correction(p, replace(offset, offset_matrix=(-1., *IDENTITY[1:])))


def test_touch_rays_misses_and_six_dof(demo):
    _, part, geo = demo
    plan = plan_touch_points(part, geo)
    assert plan.rank == 6 and plan.translation_rank == 3
    truth = manual_correction(5., -3.5, 2., 1.5, -2., 3.)
    measurements = simulate_touch_probe(part, geo, truth.offset_matrix, plan)
    detail = solve_touch_correction(plan, measurements, mode="rigid")
    assert detail.converged and detail.mode == "rigid" and detail.result.method == "touch"
    assert 6 < detail.hit_count < len(measurements) and len(detail.residuals_mm) == detail.hit_count
    assert detail.max_residual_mm < 1e-6 and 0 < detail.result.confidence < 1.
    accuracy(truth, detail.result, .05, .1)
    for sample in measurements:
        if sample.hit:
            target = plan.points[sample.index]
            diff = np.subtract(sample.point, target.origin)
            assert np.linalg.norm(np.cross(diff, target.normal)) < 1e-5
            assert 0 < np.linalg.norm(diff) <= plan.travel_mm
    bad = simulate_touch_probe(part, geo, manual_correction(500).offset_matrix, plan)
    assert not any(m.hit for m in bad)
    with pytest.raises(WeldError, match="ERR_TOUCH_DEGENERATE"):
        solve_touch_correction(plan, bad)
    with pytest.raises(WeldError, match="ERR_TOUCH"):
        solve_touch_correction(plan, [*measurements, measurements[0]])


def test_touch_noise_translation_and_rank_rejection(demo):
    _, part, geo = demo
    plan = plan_touch_points(part, geo)
    truth = manual_correction(3, -2, 1)
    a, b = [simulate_touch_probe(part, geo, truth.offset_matrix, plan, noise_mm=.03) for _ in range(2)]
    assert a == b
    detail = solve_touch_correction(plan, a, mode="translation")
    accuracy(truth, detail.result, .05, 1e-9)
    assert detail.converged and 0 < detail.rms_mm < .06
    mesh = trimesh.Trimesh(vertices=[[0., 0., 0.], [20., 0., 0.], [0., 20., 0.]], faces=[[0, 1, 2]])
    with pytest.raises(WeldError, match="ERR_TOUCH_DEGENERATE"):
        plan_touch_points(part, Geometry(mesh, np.array([1])))
    with pytest.raises(WeldError, match="ERR_TOUCH"):
        plan_touch_points(part, geo, backoff_mm=20, travel_mm=10)


@pytest.mark.parametrize("seed,noise", [(20261223, .15), (31, .15), (1, .30), (42, .0)])
def test_trimmed_icp_outliers_and_independent_cloud(demo, seed, noise):
    _, part, g = demo
    truth = manual_correction(8., -6., 4., 2.5, -3., 5.)
    cloud = sample_cad_point_cloud(part, g, true_offset_matrix=truth.offset_matrix,
                                   noise_mm=noise, outlier_ratio=.1, seed=seed)
    detail = solve_icp_correction(part, g, cloud)
    assert detail.converged and detail.result.method == "icp" and detail.rms_mm < .4
    assert .85 < detail.inlier_ratio < .96 and 0 < detail.result.confidence < 1
    accuracy(truth, detail.result, .3, .3)


def test_axial_symmetry_is_not_a_verified_rotation():
    parts, geometries, _ = import_assembly(EXAMPLES/"pipe_plate_assembly.step")
    tube = parts[1]
    g = geometries[tube.id]
    with pytest.raises(WeldError, match="ERR_TOUCH_DEGENERATE"):
        plan_touch_points(tube, g)
    offset = manual_correction(8., -6., 4., 2.5, -3., 5.)
    points = sample_cad_point_cloud(tube, g, true_offset_matrix=offset.offset_matrix,
                                    noise_mm=.15, outlier_ratio=.1)
    detail = solve_icp_correction(tube, g, points)
    assert not detail.converged and detail.result.confidence == 0.


def test_no_false_icp_success_and_reflection(demo):
    _, part, g = demo
    cloud = sample_cad_point_cloud(part, g, n_points=150)
    for values in ([], np.zeros((3, 3)), np.zeros((100, 2)), np.full((20, 3), np.nan)):
        with pytest.raises(WeldError, match="ERR_ICP"):
            solve_icp_correction(part, g, values)
    for points, options in ((cloud+3000, {}), (cloud, {"max_iters": 1}), (np.zeros((50, 3)), {})):
        detail = solve_icp_correction(part, g, points, **options)
        assert not detail.converged and detail.result.confidence == 0.
    assert np.linalg.det(_kabsch(cloud, cloud*[-1, 1, 1])[:3, :3]) == pytest.approx(1.)


@pytest.mark.parametrize("method", ["manual", "touch", "icp"])
def test_plan_and_reports_use_one_world_offset(demo, method):
    p, part, g = demo
    before = deepcopy(p)
    m = p.robots[0]
    kin = load_urdf(m, p.assets)
    correction = manual_correction(3., -2., 1., 1., -1., 2.)
    if method == "touch":
        plan = plan_touch_points(part, g)
        measurements = simulate_touch_probe(part, g, correction.offset_matrix, plan)
        correction = solve_touch_correction(plan, measurements).result
    if method == "icp":
        points = sample_cad_point_cloud(part, g, true_offset_matrix=correction.offset_matrix, noise_mm=.15,
                                        outlier_ratio=.1)
        correction = solve_icp_correction(part, g, points).result
    solved = plan_program(p, m, kin, p.welds, correction=correction)
    assert p == before and solved.matches_source(p, m) and solved.correction.method == method
    assert solved.status == "CLEAR"
    frame = next(f for f in solved.frames if f.phase == "weld")
    assert np.allclose(frame.tcp_matrix[:3, 3], transform(p.welds[0].points[0].xyz,
                                                        matrix(correction.offset_matrix)), atol=.01)
    assert export_program("fanuc_ls", p, solved).is_complete
    data = json.loads(export_report(p, solved, fmt="json").content)["correction"]
    assert data["method"] == method and tuple(data["offset_matrix"]) == correction.offset_matrix
    assert data["confidence"] == correction.confidence
    csv_rows = list(csv.DictReader(StringIO(export_report(p, solved, fmt="csv").text)))
    assert all(row["correction_method"] == method for row in csv_rows)
    assert json.loads(csv_rows[0]["correction_offset_matrix"]) == data["offset_matrix"]
    assert "世界系偏移矩阵" in export_report(p, solved).text
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("fanuc_ls", p, replace(solved, correction=manual_correction(10)))


def test_displaced_scene_detects_collision_and_preserves_fixed_fixture(demo):
    p, _, _ = demo
    m = p.robots[0]
    k = load_urdf(m, p.assets)
    correction = manual_correction(dy_mm=-40.)
    moved = apply_correction(p, correction)
    assert p.fixtures == moved.fixtures
    a = plan_program(p, m, k, p.welds, correction=correction, rrt_max_iters=0)
    b = plan_program(moved, moved.robots[0], k, moved.welds, rrt_max_iters=0)
    assert a.status == b.status == "COLLISION" and a.report.code_counts == b.report.code_counts
    assert [s.hits for s in a.report.conflicts] == [s.hits for s in b.report.conflicts]
    with pytest.raises(WeldError, match="ERR_EXPORT_UNSAFE"):
        export_program("fanuc_ls", p, a)


def test_unverified_offset_rejected_and_nominal_output_unchanged(demo):
    p, _, _ = demo
    m = p.robots[0]
    k = load_urdf(m, p.assets)
    with pytest.raises(WeldError, match="ERR_CORRECTION"):
        plan_program(p, m, k, p.welds, correction=manual_correction(confidence=0.))
    solved = plan_program(p, m, k, p.welds)
    assert solved.correction is None and "correction" not in json.loads(export_report(p, solved, fmt="json").content)
    assert "correction_method" not in export_report(p, solved, fmt="csv").text
    assert "传感纠偏" not in export_report(p, solved).text
