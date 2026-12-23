"""Station planning in mm / deg / s. No viewer, Qt objects or controller I/O."""
from dataclasses import dataclass, replace
from math import ceil, isfinite

import numpy as np

from weldstudio.collision import torch
from weldstudio.collision.scene import Station, StaticScene, scan_stations, _add_wraps
from weldstudio.core.models import (
    CollisionReport, CollisionSample, Diagnostic, IDENTITY, PE_JOINT_WRAP,
    PE_NOT_CHECKED, Program, WeldError,
)
from weldstudio.robot.kinematics import joint_vector, solve_ik, world_tcp
from weldstudio.robot.urdf_loader import RobotKin
from .program import cell_mounts, home_axes, make_program


@dataclass(frozen=True)
class SolvedFrame:
    t_s: float
    segment_index: int
    phase: str
    weld_id: str | None
    joints_deg: tuple | None
    positioner_joints: dict
    tcp_matrix: np.ndarray
    diagnostics: tuple
    status: str


@dataclass(frozen=True)
class SolvedTrajectory:
    program: Program
    frames: tuple[SolvedFrame, ...]
    report: CollisionReport
    kin: RobotKin
    base: np.ndarray
    flange_tcp: np.ndarray
    cancelled: bool
    transitions_retried: tuple[int, ...]
    transitions_lifted: tuple[int, ...]

    @property
    def duration_s(self):
        return self.frames[-1].t_s

    @property
    def status(self):
        return self.report.status


def _offset(matrix, distance):
    pose = matrix.copy()
    pose[:3, 3] += pose[:3, 2]*distance
    return pose


def weld_targets(project, weld):
    """World TCP poses with the part at its home position."""
    tool = replace(project.cell, tcp_matrix=IDENTITY)
    frame = torch.work_frame(project, weld)
    return [(s, torch.pose(tool, weld, p, t, frame)) for s, p, t in torch.stations(weld, 10.)]


def _joint_distance(a, b):
    return float(np.max(np.abs(np.subtract(a, b))))


def _blend(a, b, fraction):
    return tuple((np.array(a)*(1-fraction)+np.array(b)*fraction).tolist())


def _motion(q0, q1, axes0, axes1, max_step, speed):
    travel = max([_joint_distance(q0, q1)] + [_joint_distance(axes0[k], v) for k, v in axes1.items()])
    count = max(1, ceil(travel/max_step))
    for i in range(1, count+1):
        u = i/count
        yield (_blend(q0, q1, u), {k: _blend(axes0[k], v, u) for k, v in axes1.items()},
               travel/speed/count)


def _joint_station(scene, q, axes):
    tcp = world_tcp(scene.kin, q, scene.base, scene.flange_tcp)
    return Station(tcp, positioner_joints=axes, joints_deg=q)


def _global_samples(samples, kin):
    # Segment-local wrap counts and indices must never leak into the whole program.
    for i, sample in enumerate(samples):
        events = tuple(Diagnostic(d.code, dict(d.detail, station=i)) for d in sample.diagnostics
                       if d.code != PE_JOINT_WRAP)
        samples[i] = replace(sample, index=i, diagnostics=events)
    _add_wraps(kin, samples)


class _Planner:
    def __init__(self, scene, program, max_step, speed, limits, cancel_check, progress_cb):
        self.scene, self.program = scene, program
        self.max_step, self.speed = max_step, speed
        self.limits, self.stop, self.progress = limits, cancel_check, progress_cb
        self.samples, self.metadata = [], []
        self.retried, self.lifted = [], []
        self.cancelled = False
        self.time = 0.
        self.previous = None
        self.axes = home_axes(scene.project)

    def cancelled_now(self):
        self.cancelled = self.cancelled or bool(self.stop and self.stop())
        return self.cancelled

    def check(self, requests):
        s = self.scene
        return scan_stations(s.project, s.robot, s.kin, requests, static_scene=s,
                             initial_q=self.previous, joint_limits=self.limits,
                             cancel_check=self.cancelled_now).samples

    def append(self, index, requests, durations, samples=None):
        if samples is None:
            samples = self.check(requests)
        for request, dt, sample in zip(requests, durations, samples, strict=True):
            if self.samples:
                self.time += max(float(dt), .001)
            self.samples.append(sample)
            self.previous = sample.joints
            self.axes = request.positioner_joints
            self.metadata.append((self.time, index, self.axes))
        if self.progress and not self.cancelled:
            self.progress(index+1, len(self.program.segments))

    def solve(self, tcp):
        s = self.scene
        goal = np.linalg.inv(s.base) @ tcp @ np.linalg.inv(s.flange_tcp)
        return solve_ik(s.kin, goal, prev_q=self.previous)

    def route(self, waypoints):
        q0, axes0 = self.previous, self.axes
        requests, durations = [], []
        for q1, axes1, goal in waypoints:
            for q, axes, dt in _motion(q0, q1, axes0, axes1, self.max_step, self.speed):
                requests.append(_joint_station(self.scene, q, axes))
                durations.append(dt)
            # Recheck the solved endpoint against its requested TCP, not only its FK.
            requests[-1] = replace(requests[-1], target_tcp=goal)
            q0, axes0 = q1, axes1
        return requests, durations, self.check(requests)

    def transition(self, index, tcp, axes, end_q=None):
        """Retry a blocked straight move once via a raised midpoint. Keep failed evidence."""
        if self.cancelled_now() or self.previous is None:
            reason = "cancelled" if self.cancelled else "unknown_start_pose"
            sample = CollisionSample(0, tuple(tcp[:3, 3]), 0., tuple(tcp.flat), (),
                                     diagnostics=(Diagnostic(PE_NOT_CHECKED, dict(reason=reason)),))
            self.append(index, [Station(tcp, positioner_joints=axes)], [0.], [sample])
            return
        if end_q is None:
            result = self.solve(tcp)
            if result.solution is None:
                diagnostics = tuple(Diagnostic(d.code, dict(d.detail, target_tcp_mm=tcp[:3, 3].tolist()))
                                    for d in result.diagnostics)
                sample = CollisionSample(0, tuple(tcp[:3, 3]), 0., tuple(tcp.flat), (),
                                         diagnostics=diagnostics)
                self.append(index, [Station(tcp, positioner_joints=axes)], [0.], [sample])
                return
            end_q = result.solution.q_deg
        route = self.route([(end_q, axes, tcp)])
        if any(s.hits for s in route[2]) and not self.cancelled_now():
            self.retried.append(index)
            start = np.reshape(self.samples[-1].matrix, (4, 4))
            via = tcp.copy()
            via[:3, 3] = (start[:3, 3]+tcp[:3, 3])*.5
            lift = max(30., self.program.segments[index].approach_mm)
            via[2, 3] = max(start[2, 3], tcp[2, 3])+lift
            raised = self.solve(via)
            if raised.solution is not None and not self.cancelled_now():
                mid = {k: _blend(self.axes[k], v, .5) for k, v in axes.items()}
                alternate = self.route([(raised.solution.q_deg, mid, via), (end_q, axes, tcp)])
                if not any(s.diagnostics for s in alternate[2]):
                    route = alternate
                    self.lifted.append(index)
        self.append(index, *route)

    def weld(self, index, weld, axes):
        segments = self.program.segments[index:index+4]
        if ([s.phase for s in segments] != ["transition", "approach", "weld", "retract"]
                or any(s.weld_id != weld.id or s.joint_mode != "ik" for s in segments)):
            raise WeldError("ERR_PROGRAM", "焊缝段序与程序不一致，请重新生成轨迹")
        _, approach, welding, retract = segments
        poses = weld_targets(self.scene.project, weld)
        if weld.part_id is not None and "part:"+weld.part_id not in self.scene.home:
            raise WeldError("ERR_REFERENCE", f"焊缝工件不存在 {weld.part_id}")
        if weld.part_id in self.scene.mounts:
            transform = self.scene.placement(axes)[1][self.scene.mounts[weld.part_id]]
            poses = [(d, transform @ pose) for d, pose in poses]
        start, end = poses[0][1], poses[-1][1]
        self.transition(index, _offset(start, approach.approach_mm), axes)
        for j, segment in enumerate((approach, welding, retract), 1):
            if segment.phase == "weld":
                points = poses
            else:
                distance = segment.approach_mm
                count = max(1, ceil(distance/10.))
                steps = [i*distance/count for i in range(1, count+1)]
                points = [(d, _offset(start, distance-d) if j == 1 else _offset(end, d)) for d in steps]
            requests = [Station(p, d, positioner_joints=axes) for d, p in points]
            durations = np.diff([0., *(d for d, _ in points)])/segment.speed_mm_s
            self.append(index+j, requests, durations)

    def finish(self):
        _global_samples(self.samples, self.scene.kin)
        frames = []
        for (t, i, axes), sample in zip(self.metadata, self.samples, strict=True):
            seg = self.program.segments[i]
            status = CollisionReport("", [sample]).status
            frames.append(SolvedFrame(t, i, seg.phase, seg.weld_id, sample.joints, axes,
                                      np.reshape(sample.matrix, (4, 4)), sample.diagnostics, status))
        return SolvedTrajectory(self.program, tuple(frames), CollisionReport(self.program.id, self.samples),
                                self.scene.kin, self.scene.base, self.scene.flange_tcp, self.cancelled,
                                tuple(self.retried), tuple(self.lifted))


def plan_program(project, robot_model, kin, welds, *, approach_mm=30., weld_speed_mm_s=None,
                 transition_speed_deg_s=60., max_joint_step_deg=5., positioner_joints=None,
                 cancel_check=None, progress_cb=None, joint_limits=None, mounts=None,
                 home_joints=None, return_home=False, program=None):
    """Solve a program using one local scene. Progress counts completed segments.

    positioner_joints can be one ID-to-vector mapping or a sequence of mappings
    in weld order. Axes travel from home to each target during transitions.
    Linear-axis increments/speed use the same numerical limits in mm and mm/s.
    """
    welds = list(welds)
    if not all(isfinite(v) and v > 0 for v in (max_joint_step_deg, transition_speed_deg_s)):
        raise WeldError("ERR_PROGRAM", "关节步长与转场速度必须为正")
    if program is None:
        program = make_program(project, robot_model, welds, approach_mm=approach_mm,
                               weld_speed_mm_s=weld_speed_mm_s, home_joints=home_joints
                               if home_joints is not None else (robot_model.joint_zeros or (0.,)*kin.dof),
                               return_home=return_home)
    segments = program.segments
    park = bool(segments and segments[-1].phase == "park")
    if (program.robot_id != robot_model.id or not welds or len(segments) != 1+4*len(welds)+park
            or segments[0].phase != "home" or segments[0].joints != program.home_joints):
        raise WeldError("ERR_PROGRAM", "仅支持标准段序，请重新生成轨迹")
    home = tuple(joint_vector(kin, program.home_joints).tolist())
    scene = StaticScene(project, robot_model, kin, mounts=cell_mounts(project) if mounts is None else mounts)
    planner = _Planner(scene, program, max_joint_step_deg, transition_speed_deg_s, joint_limits,
                       cancel_check, progress_cb)
    targets = positioner_joints or {}
    if isinstance(targets, dict):
        targets = [targets]*len(welds)
    if len(targets) != len(welds):
        raise WeldError("ERR_PROGRAM", "变位机目标数与焊缝数不一致")
    planner.append(0, [_joint_station(scene, home, planner.axes)], [0.])
    for i, (weld, values) in enumerate(zip(welds, targets)):
        axes = {**planner.axes, **{key: tuple(v) for key, v in values.items()}}
        scene.placement(axes)
        planner.weld(1+4*i, weld, axes)
    if park:
        q = tuple(joint_vector(kin, segments[-1].joints).tolist())
        tcp = world_tcp(kin, q, scene.base, scene.flange_tcp)
        planner.transition(len(segments)-1, tcp, home_axes(project), q)
    return planner.finish()
