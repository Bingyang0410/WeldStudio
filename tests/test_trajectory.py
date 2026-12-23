"""Real weld6_demo FK/IK and whole-cell planning, without a Qt event loop."""
from collections import Counter
from copy import deepcopy
from itertools import groupby
from zipfile import ZipFile

import numpy as np
import pytest

from weldstudio import EXAMPLES
from weldstudio.core.models import (
    Fixture, PE_COLLISION, PE_IK_UNREACHABLE, PE_JOINT_LIMIT, PE_NOT_CHECKED, WeldError,
)
from weldstudio.core.project_io import load_project, save_project
from weldstudio.robot.kinematics import world_tcp
from weldstudio.robot.urdf_loader import load_urdf
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.playback import evaluate_timeline


@pytest.fixture
def cell():
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    m = p.robots[0]
    return p, m, load_urdf(m, p.assets), p.welds


def test_demo_packages(cell, tmp_path):
    with ZipFile(EXAMPLES/"demo_project.weldproj") as z:
        assert len([n for n in z.namelist() if n.endswith(".json")]) == 4
    p = cell[0]
    path = tmp_path/"new.weldproj"
    save_project(p, path)
    with ZipFile(path) as z:
        assert {"robot.json", "program.json", *p.assets} <= set(z.namelist())
        assert not any(n.startswith("timeline") for n in z.namelist())
    assert p == load_project(path)


def test_reachable_ordered_weld_and_approach(cell):
    p, m, k, welds = cell
    before = deepcopy(p)
    solved = plan_program(*cell, program=p.programs[0])
    assert p == before and solved.program == p.programs[0]
    assert solved.status == "CLEAR" and solved.report.code_counts == {}
    assert all(f.status == "CLEAR" and not f.diagnostics for f in solved.frames)
    assert [key for key, _ in groupby(solved.frames, lambda f: f.phase)] == [
        "home", "transition", "approach", "weld", "retract"]
    assert solved.frames[0].t_s == 0. and np.all(np.diff([f.t_s for f in solved.frames]) > 0)
    assert len(solved.frames) == len(solved.report.samples)
    for f in solved.frames:
        assert np.allclose(f.tcp_matrix, world_tcp(k, f.joints_deg, m.base_matrix, p.cell.tcp_matrix))
    weld = [f for f in solved.frames if f.phase == "weld"]
    assert len(weld) == 31
    assert weld[-1].t_s-weld[0].t_s == pytest.approx(300./12.)
    assert np.allclose(weld[0].tcp_matrix[:3, 3], welds[0].points[0].xyz, atol=.1)
    pre = [f for f in solved.frames if f.phase == "transition"][-1]
    for a, b in ((pre, weld[0]), (solved.frames[-1], weld[-1])):
        delta = a.tcp_matrix[:3, 3]-b.tcp_matrix[:3, 3]
        assert np.allclose(delta, 30*b.tcp_matrix[:3, 2], atol=.1)


def test_concurrent_violations_global_indices(cell):
    cell[3][0].work_angle_deg = 45.
    s = plan_program(*cell, joint_limits={"J2": (-45., 150.)})
    assert s.status == "COLLISION"
    assert s.report.code_counts == {PE_JOINT_LIMIT: 51, PE_COLLISION: 45}
    assert len(s.report.conflicts) == 12
    sample = s.report.samples[30]
    assert sample.codes.count(PE_JOINT_LIMIT) == 1 and sample.codes.count(PE_COLLISION) == 5
    assert all(d.detail["station"] == 30 for d in sample.diagnostics)
    assert {"wrist_roll / 固定限位柱", "鹅颈 / t_joint_assembly.step", "枪体 / t_joint_assembly.step"} <= set(sample.hits)
    f = evaluate_timeline(s, s.frames[30].t_s)
    assert f.index == 30 and f.diagnostics == sample.diagnostics and f.status == "COLLISION"


def test_unreachable_never_interpolates_a_clear_pose(cell):
    for point in cell[3][0].points:
        point.xyz = (point.xyz[0]+2500., *point.xyz[1:])
    s = plan_program(*cell)
    assert s.status == "NOT_CHECKED" and s.report.code_counts == {PE_IK_UNREACHABLE: len(s.frames)-1}
    for f in s.frames[1:]:
        assert f.status == "NOT_CHECKED" and f.joints_deg is None
    midway = evaluate_timeline(s, s.frames[1].t_s/2)
    assert midway.status == "NOT_CHECKED" and not midway.link_matrices


def test_joint_ramp_and_positioner_reversible(cell):
    scans = [plan_program(*cell, positioner_joints={"A1": [a]}, max_joint_step_deg=3.) for a in (0, 90, 0)]
    assert [s.status for s in scans] == ["CLEAR", "COLLISION", "CLEAR"]
    turned = scans[1]
    assert set(turned.report.code_counts) == {PE_COLLISION}
    assert {h for s in turned.report.conflicts for h in s.hits} == {"wrist_roll / wrist_tool"}
    for a, b in zip(turned.frames, turned.frames[1:]):
        if b.phase == "transition":
            assert np.max(np.abs(np.subtract(a.joints_deg, b.joints_deg))) <= 3.+1e-9
            assert 0 < b.positioner_joints["A1"][0]-a.positioner_joints["A1"][0] <= 3.+1e-9
    first = next(f for f in turned.frames if f.phase == "weld")
    assert first.positioner_joints["A1"] == (90.,)
    assert np.allclose(first.tcp_matrix[:3, 3], [5, -150, 0], atol=.1)
    assert np.allclose(scans[0].frames[-1].tcp_matrix, scans[2].frames[-1].tcp_matrix)


def test_two_welds_with_optional_park(cell):
    p, m, k, welds = cell
    second = deepcopy(welds[0])
    second.id = "second"
    p.welds.append(second)
    s = plan_program(*cell, positioner_joints=[{"A1": [0.]}, {"A1": [10.]}], return_home=True)
    assert [i for i, _ in groupby(f.segment_index for f in s.frames)] == list(range(10))
    assert [f.weld_id for f in s.frames if f.phase == "weld"] == [welds[0].id]*31+["second"]*31
    assert s.frames[-1].phase == "park" and s.frames[-1].positioner_joints["A1"] == (0.,)
    assert s.frames[-1].joints_deg == m.joint_zeros
    assert all(s.index == i for i, s in enumerate(s.report.samples))


@pytest.mark.parametrize("index, can_avoid", [(2, True), (4, False)])
def test_lifted_via_or_preserved_obstacle(cell, index, can_avoid):
    # A tiny block intersects the nozzle at a real direct-transition station.
    pose = plan_program(*cell).frames[index].tcp_matrix.copy()
    pose[:3, 3] += pose[:3, 2]*30.
    cell[0].fixtures.append(Fixture("挡块", (), dict(kind="box", size_mm=[8]*3), tuple(pose.flat)))
    s = plan_program(*cell)
    assert s.transitions_retried == (1,)
    if can_avoid:
        assert s.status == "CLEAR" and s.transitions_lifted == (1,)
        assert max(f.tcp_matrix[2, 3] for f in s.frames) >= s.frames[0].tcp_matrix[2, 3]+29.9
    else:
        assert s.status == "COLLISION" and not s.transitions_lifted
        assert "喷嘴 / 挡块" in s.report.samples[index].hits


def test_cancel_during_planning(cell):
    progress = []
    s = plan_program(*cell, cancel_check=lambda: len(progress) == 2,
                     progress_cb=lambda n, total: progress.append((n, total)))
    assert progress == [(1, 5), (2, 5)]
    assert s.cancelled and s.status == "NOT_CHECKED"
    pending = [f for f in s.frames if f.segment_index >= 2]
    assert len(pending) == 37 and all(f.status == "NOT_CHECKED" and not f.joints_deg for f in pending)
    assert s.report.code_counts == {PE_NOT_CHECKED: len(pending)}


def test_interpolate_joint_then_fk_and_clamp_time(cell):
    p, m, k, _ = cell
    s = plan_program(*cell, positioner_joints={"A1": [90.]})
    for i, f in enumerate(s.frames):
        frame = evaluate_timeline(s, f.t_s)
        assert frame.index == i and frame.phase == f.phase and frame.joints_deg == f.joints_deg
    assert evaluate_timeline(s, -1.).index == 0
    assert evaluate_timeline(s, 1e4).index == len(s.frames)-1
    a, b = s.frames[:2]
    half = evaluate_timeline(s, b.t_s/2)
    q = np.mean([a.joints_deg, b.joints_deg], axis=0)
    assert np.allclose(half.joints_deg, q)
    assert np.allclose(half.tcp_matrix, world_tcp(k, q, m.base_matrix, p.cell.tcp_matrix))
    assert half.positioner_joints["A1"][0] == pytest.approx(b.positioner_joints["A1"][0]/2)
    assert Counter(d.code for f in s.frames for d in f.diagnostics) == s.report.code_counts


@pytest.mark.parametrize("option", [{"max_joint_step_deg": 0}, {"transition_speed_deg_s": -1},
                                    {"approach_mm": -1}, {"weld_speed_mm_s": 0}])
def test_bad_trajectory_inputs(cell, option):
    with pytest.raises(WeldError, match="ERR_PROGRAM"):
        plan_program(*cell, **option)
