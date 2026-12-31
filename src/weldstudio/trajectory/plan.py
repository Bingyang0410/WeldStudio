"""Station planning in mm / deg / s. No viewer, Qt objects or controller I/O."""
from copy import deepcopy
from dataclasses import dataclass, field, replace
from math import ceil, isfinite

import numpy as np

from weldstudio.collision import torch
from weldstudio.collision.scene import (
    CarrierMotion, Station, StaticScene, scan_stations, _add_wraps, _configuration, _scene, probe_contacts,
)
from weldstudio.core.models import (
    CollisionReport, CollisionSample, CorrectionResult, Diagnostic, IDENTITY, PE_COLLISION, PE_JOINT_FLIP,
    PE_JOINT_WRAP, PE_JOINT_LIMIT, PE_IK_NO_CONVERGE, PE_SINGULARITY,
    PE_NOT_CHECKED, Program, WeldError,
)
from weldstudio.core.schema import validate_rotary_target
from weldstudio.correction import apply_correction
from weldstudio.correction.apply import correction_targets
from weldstudio.welds.creator import transform_weld
from weldstudio.robot.kinematics import (
    dls_mode, joint_vector, solve_ik, world_tcp, wrist_branch_candidates,
)
from weldstudio.robot.urdf_loader import RobotKin
from weldstudio.robot.layout import (TRACKING_SPEED_MM_S, TRACKING_STEP_MM, carrier_tracking,
                                     compute_gantry_stationing)
from .program import cell_mounts, expand_legacy_program, home_axes, make_program, pass_weld, weld_runs
from .interpolation import blend as _blend, motion as _motion
from .rrt import EDGE_CHECK_STEP, check_joint_edge, plan_rrt_connect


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
    dwell_s: float = field(default=0., kw_only=True)
    sense_index: int | None = field(default=None, kw_only=True)


def _weld_geometry(project, welds):
    settings = {s.name: s for s in project.settings if s.kind == "weld_process"}
    poses = [(w.id, w.part_id, w.part_ids, w.needs_recompute, w.enabled, w.points, w.approach_dir,
              w.work_angle_deg, w.travel_angle_deg, w.sensing, settings.get(w.settings["weld_process"]))
             for w in welds]
    # Also invalidate an enabled-only plan when an excluded seam is switched back on.
    state = poses, tuple((w.id, w.enabled) for w in project.welds)
    if project.setups or project.active_setup_id:
        return (*state, project.active_setup_id, project.setups)
    return state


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
    # Retain only project data, never the worker's scene or its native R-trees.
    source_inputs: tuple = field(default=(), repr=False, compare=False)
    transitions_rrt: tuple[int, ...] = ()
    correction: CorrectionResult | None = None
    correction_weld_ids: tuple | None = None
    carrier: CarrierMotion | None = field(default=None, repr=False, compare=False)
    checked_axes: tuple = field(default=(), repr=False, compare=False)

    routes: tuple = field(default=(), compare=False)
    candidates: tuple = field(default=(), compare=False)
    weave_strategy: str = "native"
    verified_motion: tuple = field(default=(), repr=False, compare=False)
    planning_options: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def planning_details(self):
        return scan_details(self.report.samples, self.frames, self.routes, self.candidates, self.cancelled)

    def base_at(self, axes):
        return self.base if self.carrier is None else self.carrier.delta(axes) @ self.base

    def motion_record(self):
        return (self.weave_strategy, tuple((f.segment_index, f.t_s, f.joints_deg, f.dwell_s, f.sense_index,
                                           tuple((k, tuple(q)) for k, q in f.positioner_joints.items()))
                                          for f in self.frames))

    def matches_source(self, project, robot):
        if self.verified_motion and self.verified_motion != self.motion_record():
            return False
        if not self.source_inputs:
            return False
        if self.checked_axes:
            if len(self.checked_axes) != len(self.frames) or any(
                    dict(saved) != f.positioner_joints for saved, f in zip(self.checked_axes, self.frames)):
                return False
            if any(p.id == self.program.id and p != self.program for p in project.programs):
                return False
        welds = {w.id: w for w in project.welds}
        ids = [s.weld_id for s in self.program.segments if s.phase == "weld"]
        if any(uid not in welds or not welds[uid].enabled for uid in ids):
            return False
        poses = _weld_geometry(project, (welds[uid] for uid in ids))
        expected = (_configuration(project, robot), poses, self.program)
        if self.correction is not None:
            expected += (self.correction, self.correction_weld_ids)
        return self.source_inputs == expected

    @property
    def duration_s(self):
        return self.frames[-1].t_s

    @property
    def status(self):
        return self.report.status


def _contact_names(event):
    # Older diagnostics may contain only body keys without UI display names.
    return tuple(event.detail.get("names") or event.detail.get("pair") or ())


def scan_details(samples, frames, routes=(), candidates=(), cancelled=False):
    """Derive evidence from published samples, separate from rejected trial paths."""
    checked = 0
    first = None
    pairs = set()
    for index, (s, frame) in enumerate(zip(samples, frames, strict=True)):
        checked += int(s.joints is not None and PE_NOT_CHECKED not in s.codes)
        stage = {"transition": "entry_rrt", "park": "return_rrt"}.get(frame.phase, frame.phase)
        for d in s.diagnostics:
            if d.code == PE_COLLISION and (pair := _contact_names(d)):
                pairs.add(pair)
            if first is None:
                if frame.phase == "transition" and d.code.startswith("PE_IK_"):
                    stage = "approach"
                first = dict(index=index, t_s=frame.t_s, stage=stage, code=d.code, details=d.detail,
                             segment=frame.segment_index)
    reason = "cancelled" if cancelled else "not_entered"
    if not cancelled and routes:
        relevant = [r for r in routes if first and r["segment"] == first["segment"]]
        reason = (relevant or routes)[-1]["reason"]
    return dict(checked_frames=checked, total_frames=len(frames), first_error=first,
                failed_stage=first["stage"] if first else None, collision_pairs=sorted(pairs),
                rrt_reason=reason, routes=routes, candidates=candidates)


def _offset(matrix, distance):
    pose = matrix.copy()
    pose[:3, 3] += pose[:3, 2]*distance
    return pose


def weld_targets(project, weld, step_mm=10.):
    """World TCP poses with the part at its home position."""
    tool = replace(project.cell, tcp_matrix=IDENTITY)
    frame = torch.work_frame(project, weld)
    return [(s, torch.pose(tool, weld, p, t, frame, local))
            for s, p, t, local in torch.oriented_stations(weld, step_mm)]


def _joint_station(scene, q, axes):
    tcp = world_tcp(scene.kin, q, scene.base_at(axes), scene.flange_tcp)
    return Station(tcp, positioner_joints=axes, joints_deg=q)


def _global_samples(samples, kin):
    # Segment-local wrap counts and indices must never leak into the whole program.
    for i, sample in enumerate(samples):
        events = tuple(Diagnostic(d.code, dict(d.detail, station=i)) for d in sample.diagnostics
                       if d.code != PE_JOINT_WRAP)
        samples[i] = replace(sample, index=i, diagnostics=events)
    _add_wraps(kin, samples)


def screen_branch(scene, start_q, approach_tcp, poses, stations, retract_mm, stop):
    """Fast negative evidence only. Never approves a motion or substitutes a sample."""
    if start_q is None:
        return None
    n = len(poses)
    probes = [("approach", approach_tcp, stations[0])]
    probes.extend(("weld", poses[i][1], stations[i]) for i in sorted({0, n//2, n-1}))
    probes.append(("retract", _offset(poses[-1][1], retract_mm), stations[-1]))
    q = start_q
    inv_tcp = np.linalg.inv(scene.flange_tcp)
    for i, (phase, tcp, axes) in enumerate(probes):
        if stop():
            return None
        placement = scene.placement(axes)
        if i:
            goal = np.linalg.inv(scene.base_at(placement=placement)) @ tcp @ inv_tcp
            result = solve_ik(scene.kin, goal, prev_q=q, retry=False)
            if result.solution is None or result.diagnostics:
                # A sparse warm start can miss a solution reached on the full grid.
                continue
            q = result.solution.q_deg
        hits = probe_contacts(scene, q, placement)
        if hits:
            return dict(stage=phase, reason=PE_COLLISION, pairs=[h.names for h in hits], q=q)
    return None


def alternate_stations(scene, stations):
    """Translate the complete automatic saddle profile, preserving every sampled delta."""
    axis = scene.carrier.axes[0]
    key = scene.carrier.id
    lo, hi = axis.operating_limit
    original = [s[key][0] for s in stations]
    for delta in (-150., 150.):
        if lo <= min(original)+delta and max(original)+delta <= hi:
            yield delta, [{**s, key: (x+delta,)} for s, x in zip(stations, original)]


class _Planner:
    def __init__(self, scene, program, max_step, speed, limits, cancel_check, progress_cb, *,
                 use_rrt=True, rrt_seed=20261223, rrt_max_iters=600, step_mm=10.):
        self.scene, self.program = scene, program
        self.max_step, self.speed = max_step, speed
        self.limits, self.stop, self.progress = limits, cancel_check, progress_cb
        self.samples, self.metadata = [], []
        self.weave_strategy = "native"
        self.holds, self.sense_indices = {}, {}
        self.retried, self.lifted, self.rrt = [], [], []
        self.routes, self.candidates = [], []
        self.defer_search = False
        self.use_rrt, self.rrt_seed, self.rrt_max_iters = use_rrt, rrt_seed, rrt_max_iters
        self.step_mm = min(10., step_mm)
        self.cancelled = False
        self.tracked = False
        self.reported = 0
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

    def append(self, index, requests, durations, samples=None, *, notify=True):
        if samples is None:
            samples = self.check(requests)
        for request, dt, sample in zip(requests, durations, samples, strict=True):
            if self.samples:
                self.time += max(float(dt), .001)
            self.samples.append(sample)
            self.previous = sample.joints
            self.axes = request.positioner_joints
            self.metadata.append((self.time, index, self.axes))
        if notify:
            self.report_progress(index)

    def report_progress(self, index):
        # A speculative retry revisits earlier segments. Publish each completion once.
        if self.progress and not self.cancelled and index+1 > self.reported:
            self.reported = index+1
            self.progress(self.reported, len(self.program.segments))

    def solve(self, tcp, axes):
        s = self.scene
        goal = np.linalg.inv(s.base_at(axes)) @ tcp @ np.linalg.inv(s.flange_tcp)
        return solve_ik(s.kin, goal, prev_q=self.previous)

    def _wrist_candidates(self, approach_tcp, poses, axes):
        """Rank wrist-branch IK starts for a seam so J4/J6 do not hit ±180° stops mid-weld."""
        s = self.scene
        if s.kin.dof < 6 or self.previous is None or len(poses) < 2:
            return []
        if isinstance(axes, dict):
            axes = [axes]*len(poses)
        inv_base = np.linalg.inv(s.base_at(axes[0]))
        inv_tcp = np.linalg.inv(s.flange_tcp)
        goal0 = inv_base @ approach_tcp @ inv_tcp
        cands = wrist_branch_candidates(s.kin, goal0, prev_q=self.previous)
        if len(cands) < 2:
            return cands
        # Sample up to 5 evenly spaced stations along the seam to detect mid-weld branch cuts.
        n = len(poses)
        idxs = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})
        flanges = [(inv_base if axes[i] is axes[0] else np.linalg.inv(s.base_at(axes[i])))
                   @ poses[i][1] @ inv_tcp for i in idxs]
        active = s.kin.active
        scored = []
        for rank_idx, cand in enumerate(cands):
            q = cand.q_deg
            hard_err = 0
            flips = 0
            min_wrist_margin = 180.
            for j_idx in (3, 4, 5):
                j = active[j_idx]
                if j.kind != "prismatic" and isfinite(j.lower) and isfinite(j.upper):
                    min_wrist_margin = min(min_wrist_margin, q[j_idx] - j.lower, j.upper - q[j_idx])
            prev = q
            for fl in flanges:
                if self.cancelled_now():
                    return []
                res = solve_ik(s.kin, fl, prev_q=prev, retry=False)
                if res.solution is None:
                    hard_err += 1
                    continue
                prev = res.solution.q_deg
                if any(d.code == PE_JOINT_FLIP for d in res.diagnostics):
                    flips += 1
                for j_idx in (3, 4, 5):
                    j = active[j_idx]
                    if j.kind != "prismatic" and isfinite(j.lower) and isfinite(j.upper):
                        min_wrist_margin = min(min_wrist_margin, prev[j_idx] - j.lower, j.upper - prev[j_idx])
            # Only switch away from primary branch when it has flips, hard errors, or <20° stop margin.
            near_stop = 0 if min_wrist_margin >= 20. else 1
            unsafe_margin = 0. if min_wrist_margin >= 20. else (20. - min_wrist_margin)
            key = (hard_err, flips, near_stop, unsafe_margin, rank_idx)
            scored.append((key, cand))
            if rank_idx == 0 and not (hard_err or flips or near_stop):
                # The primary already has the best possible score, including the tie-break.
                return cands
        scored.sort(key=lambda item: item[0])
        return [cand for _, cand in scored]

    def _snapshot_state(self):
        return (
            len(self.samples),
            len(self.metadata),
            self.previous,
            dict(self.axes),
            self.time,
            len(self.retried),
            len(self.lifted),
            len(self.rrt),
        )

    def _restore_state(self, snap):
        ns, nm, prev, axes, t, nr, nl, nrrt = snap
        del self.samples[ns:]
        del self.metadata[nm:]
        self.previous = prev
        self.axes = axes
        self.time = t
        del self.retried[nr:]
        del self.lifted[nl:]
        del self.rrt[nrrt:]

    @staticmethod
    def _seam_score(samples):
        warn_codes = (PE_JOINT_FLIP, PE_JOINT_WRAP, PE_SINGULARITY)
        hard = 0
        hits = 0
        warns = 0
        for s in samples:
            hits += len(s.hits)
            for d in s.diagnostics:
                if d.code in warn_codes:
                    warns += 1
                else:
                    hard += 1
        return (hard, hits, warns)

    def route(self, waypoints, *, step=None):
        step = self.max_step if step is None else step
        q0, axes0 = self.previous, self.axes
        requests, durations = [], []
        for q1, axes1, goal in waypoints:
            for q, axes, dt in _motion(q0, q1, axes0, axes1, step, self.speed,
                                       linear_axes=self.scene.linear_axes):
                requests.append(_joint_station(self.scene, q, axes))
                durations.append(dt)
            # Recheck the solved endpoint against its requested TCP, not only its FK.
            requests[-1] = replace(requests[-1], target_tcp=goal)
            q0, axes0 = q1, axes1
        return requests, durations, self.check(requests)

    def fast_route(self, waypoints):
        """Check between commands too, retaining the original station count on success."""
        route = self.route(waypoints)
        if self.max_step <= EDGE_CHECK_STEP or any(s.hits or s.joints is None for s in route[2]):
            return route
        q, axes = self.previous, self.axes
        for goal, target_axes, _ in waypoints:
            # Soft limits are already diagnosed at the commands. Linear interpolation
            # stays within their extrema. Check mechanical stops and geometry here.
            if not check_joint_edge(self.scene, q, goal, axes, target_axes,
                                    max_step_deg=self.max_step, cancel_check=self.cancelled_now):
                # Keep original command endpoints when reproducing the finer grid
                # so scan_stations can report the exact hits or cancellation.
                commands = [(r.joints_deg, r.positioner_joints, r.target_tcp) for r in route[0]]
                return self.route(commands, step=EDGE_CHECK_STEP)
            q, axes = goal, target_axes
        return route

    def detour(self, index, end_q, axes, tcp):
        result = plan_rrt_connect(self.scene, self.previous, end_q, self.axes, axes,
                                  max_step_deg=self.max_step, max_iters=self.rrt_max_iters,
                                  joint_limits=self.limits, seed=self.rrt_seed,
                                  cancel_check=self.cancelled_now)
        self.routes.append(dict(segment=index, entered=True, iterations=result.iterations,
                                reason="max_iterations" if result.reason == "max_iters_exceeded" else result.reason))
        if not result.success:
            return None
        waypoints = [(q, x, world_tcp(self.scene.kin, q, self.scene.base_at(x), self.scene.flange_tcp))
                     for q, x in zip(result.simplified_waypoints[1:], result.simplified_axes[1:])]
        waypoints[-1] = (end_q, axes, tcp)
        verified = self.route(waypoints)
        if any(s.hits or s.joints is None or PE_JOINT_LIMIT in s.codes or
               PE_NOT_CHECKED in s.codes or PE_IK_NO_CONVERGE in s.codes for s in verified[2]):
            return None
        return verified

    def transition(self, index, tcp, axes, end_q=None):
        """Try direct, raised and finally RRT motion. Retain direct hits on failure."""
        if self.cancelled_now() or self.previous is None:
            reason = "cancelled" if self.cancelled else "unknown_start_pose"
            sample = CollisionSample(0, tuple(tcp[:3, 3]), 0., tuple(tcp.flat), (),
                                     diagnostics=(Diagnostic(PE_NOT_CHECKED, dict(reason=reason)),))
            self.append(index, [Station(tcp, positioner_joints=axes)], [0.], [sample])
            return
        if end_q is None:
            result = self.solve(tcp, axes)
            if result.solution is None:
                diagnostics = tuple(Diagnostic(d.code, dict(d.detail, target_tcp_mm=tcp[:3, 3].tolist()))
                                    for d in result.diagnostics)
                sample = CollisionSample(0, tuple(tcp[:3, 3]), 0., tuple(tcp.flat), (),
                                         diagnostics=diagnostics)
                self.append(index, [Station(tcp, positioner_joints=axes)], [0.], [sample])
                return
            end_q = result.solution.q_deg
        route = self.fast_route([(end_q, axes, tcp)])
        if any(s.hits for s in route[2]) and not self.cancelled_now():
            self.retried.append(index)
            # Neither a via point nor an RRT can repair a colliding fixed endpoint.
            blocked = ("start_in_collision" if self.samples[-1].hits else
                       "goal_in_collision" if route[2][-1].hits else None)
            if blocked or self.defer_search:
                self.routes.append(dict(segment=index, entered=False, reason=blocked or "not_entered"))
                self.append(index, *route)
                return
            start = np.reshape(self.samples[-1].matrix, (4, 4))
            via = tcp.copy()
            via[:3, 3] = (start[:3, 3]+tcp[:3, 3])*.5
            lift = max(30., self.program.segments[index].approach_mm)
            via[2, 3] = max(start[2, 3], tcp[2, 3])+lift
            mid = {k: _blend(self.axes[k], v, .5) for k, v in axes.items()}
            raised = self.solve(via, mid)
            if raised.solution is not None and not self.cancelled_now():
                alternate = self.fast_route([(raised.solution.q_deg, mid, via), (end_q, axes, tcp)])
                if not any(s.diagnostics for s in alternate[2]):
                    route = alternate
                    self.lifted.append(index)
            if self.use_rrt and any(s.hits for s in route[2]) and not self.cancelled_now():
                verified = self.detour(index, end_q, axes, tcp)
                if verified is not None:
                    route = verified
                    self.rrt.append(index)
            if self.cancelled:
                # A cancelled search must not play back the rejected straight candidate.
                self.append(index, route[0], route[1])
                return
        self.append(index, *route)

    def weld(self, index, weld, axes, pass_index, spec, *, automatic=False):
        segments = self.program.segments[index:index+4]
        if ([s.phase for s in segments] != ["transition", "approach", "weld", "retract"]
                or any(s.weld_id != weld.id or s.joint_mode != "ik" or s.pass_index != pass_index
                       for s in segments)):
            raise WeldError("ERR_PROGRAM", "焊缝段序与程序不一致，请重新生成轨迹")
        _, approach, welding, retract = segments
        if spec and (welding.process != weld.settings["weld_process"] or
                     (not welding.positioner_motion and spec.speed_mm_s is not None and welding.speed_mm_s != spec.speed_mm_s)):
            raise WeldError("ERR_PROGRAM", "道次工艺或速度已修改，请重新生成程序")
        seam = pass_weld(weld, spec)
        transforms = self.scene.placement(axes)[1]
        transform = transforms.get(self.scene.mounts.get(weld.part_id), np.eye(4))
        for pid in weld.part_ids or ((weld.part_id,) if weld.part_id else ()):
            if "part:"+pid not in self.scene.home:
                raise WeldError("ERR_REFERENCE", f"焊缝工件不存在 {pid}")
            other = transforms.get(self.scene.mounts.get(pid), np.eye(4))
            if not np.allclose(other, transform, rtol=0, atol=1e-7):
                raise WeldError("ERR_STALE_WELD", "关联部件转位不同步，须重新识缝")

        from weldstudio.welds.weave import pattern_for
        from .program import process_for
        from .weave_points import weave_points
        pattern = None
        if self.weave_strategy == "sampled":
            process = process_for(self.scene.project, weld)
            if not spec and process.weave:
                raise WeldError("ERR_WEAVE", "软件摆动须先在道次上指定摆幅")
            pattern = pattern_for(process, spec, welding.speed_mm_s)

        def path(step):
            points = weld_targets(self.scene.project, seam, step)
            if pattern:
                points, self.holds[index+2] = weave_points(seam, pattern, points)
            if weld.part_id in self.scene.mounts and not welding.positioner_motion:
                points = [(d, transform @ pose) for d, pose in points]
            return points

        poses = path(self.step_mm)
        motion = welding.positioner_motion
        tracking = carrier_tracking(self.scene.project, self.scene.kin, poses) if automatic and not motion else None
        if tracking is not None and self.step_mm > TRACKING_STEP_MM:
            poses = path(TRACKING_STEP_MM)
            tracking = carrier_tracking(self.scene.project, self.scene.kin, poses)
        if tracking is None:
            stations = [axes]*len(poses)
            if motion:
                from .coordination import plan_coordination
                key = motion["axis_id"]
                table = self.scene.options.get(key)
                if (not table or table.kind != "turntable" or len(table.axes) != 1
                        or table.axes[0].kind != "revolute" or len(self.scene.project.robots) != 1):
                    raise WeldError("ERR_SYNC", "协调运动需要单臂和单旋转轴")
                follows = self.scene.mounts.get(weld.part_id) == key
                if not follows and table.carries_robot != self.scene.robot.id:
                    raise WeldError("ERR_SYNC", "指定轴未承载当前机器人或焊接工件")
                if follows and any(self.scene.mounts.get(pid) != key for pid in weld.part_ids):
                    raise WeldError("ERR_SYNC", "多部件装夹不同步")
                if self.axes[key][0] != motion["start_deg"]:
                    raise WeldError("ERR_SYNC", "起始角与上一段或 Home 不连续")
                nominal = spec and spec.speed_mm_s or process_for(self.scene.project, weld).speed_mm_s
                def placement(angle):
                    delta = self.scene.placement({**axes, key: (angle,)})[1]
                    return delta.get(self.scene.mounts.get(weld.part_id), np.eye(4))
                preview = plan_coordination([p for _, p in poses], table.axes[0], motion["start_deg"],
                                            motion["end_deg"], welding.speed_mm_s/nominal,
                                            distances=[d for d, _ in poses], smooth=motion["smooth"],
                                            transform=placement, speed_mm_s=nominal)
                poses = [(s.t_s*welding.speed_mm_s, s.tcp) for s in preview.samples]
                stations = [{**axes, key: (s.positioner_deg,)} for s in preview.samples]
                if pattern:
                    self.holds[index+2] = {i: pattern.dwell_s for i in range(1, len(poses))
                                           if poses[i][0] == poses[i-1][0] and np.array_equal(poses[i][1], poses[i-1][1])}
                self.tracked = True
        else:
            self.tracked = True
            uid = self.scene.carrier.id
            stations = [{**axes, uid: (x,)} for x in tracking]
        start, end = poses[0][1], poses[-1][1]
        approach_start = _offset(start, approach.approach_mm)
        preview_axes = stations if tracking is not None or motion else axes
        cands = self._wrist_candidates(approach_start, poses, preview_axes) if not self.cancelled_now() else []

        from weldstudio.sensing.probe_plan import bound_plan
        last_pass = not any(s.phase == "weld" and s.weld_id == weld.id
                            for s in self.program.segments[index+4:])
        probe = bound_plan(weld) if last_pass else None

        def run_seam(end_q):
            self.transition(index, approach_start, stations[0], end_q=end_q)
            for j, segment in enumerate((approach, welding, retract), 1):
                if segment.phase == "weld":
                    points = poses
                else:
                    distance = segment.approach_mm
                    count = max(1, ceil(distance/self.step_mm))
                    steps = [i*distance/count for i in range(1, count+1)]
                    points = [(d, _offset(start, distance-d) if j == 1 else _offset(end, d)) for d in steps]
                if j == 3 and probe:
                    # Keep one verified path through the safety points, target
                    # and retreat of every search. No postprocessor-only moves.
                    delta = self.scene.placement(stations[-1])[1].get(
                        self.scene.mounts.get(weld.part_id), np.eye(4))
                    markers = self.sense_indices[index+j] = {}
                    for contact in probe.contact_points:
                        route = [(contact.origin, None), (contact.xyz, contact.index), (contact.origin, None)]
                        if contact.kind == "laser":
                            route = [(contact.origin, contact.index)]
                        for xyz, marker in route:
                            d0, initial = points[-1]
                            diff = (delta @ np.r_[xyz, 1.])[:3]-initial[:3, 3]
                            length = np.linalg.norm(diff)
                            if length > 100000:
                                raise WeldError("ERR_SENSE", "寻位路径超出工作范围")
                            steps = max(1, ceil(length/min(self.step_mm, 2.)))
                            for k in range(1, steps+1):
                                target = initial.copy()
                                target[:3, 3] += diff*(k/steps)
                                points.append((d0+length*k/steps, target))
                            if marker is not None:
                                markers[len(points)-1] = marker
                positions = stations if j == 2 else [stations[0 if j == 1 else -1]]*len(points)
                requests = [Station(p, d, positioner_joints=axis)
                            for (d, p), axis in zip(points, positions, strict=True)]
                durations = np.diff([0., *(d for d, _ in points)])/segment.speed_mm_s
                if j == 2 and pattern:
                    for ordinal, seconds in self.holds[index+2].items():
                        durations[ordinal] = seconds
                if j == 2 and tracking is not None:
                    travel = abs(np.diff(tracking, prepend=tracking[0]))
                    if travel.max() > TRACKING_STEP_MM+1e-7:
                        raise WeldError("ERR_PROGRAM", "焊中地轨步长超限")
                    durations = np.maximum(durations, travel/TRACKING_SPEED_MM_S)
                self.append(index+j, requests, durations, notify=j != 3 or len(cands) < 2 or bool(park))

            if park:
                home = home_axes(self.scene.project)
                q = tuple(joint_vector(self.scene.kin, park.joints).tolist())
                pose = world_tcp(self.scene.kin, q, self.scene.base_at(home), self.scene.flange_tcp)
                self.transition(index+4, pose, home, q)

        park = self.program.segments[-1] if (index+5 == len(self.program.segments)
                                             and self.program.segments[-1].phase == "park") else None
        snap = self._snapshot_state()
        route_start = len(self.routes)
        baseline = stations

        def reset():
            self._restore_state(snap)
            del self.routes[route_start:]
            self.defer_search = False

        def trial(q, branch, delta, primary):
            risk = None
            if self.use_rrt and q is not None and not self.cancelled:
                risk = screen_branch(self.scene, q, approach_start, poses, stations,
                                     retract.approach_mm, self.cancelled_now)
            record = dict(weld=seam.name, branch=branch, offset_mm=delta, screen=risk)
            self.candidates.append(record)
            if risk and not primary:
                record.update(rejected="probe_collision", pairs=risk["pairs"])
                return False
            self.defer_search = bool(risk)
            run_seam(q)
            self.defer_search = False
            samples = self.samples[snap[0]:]
            # Sparse IK may land on a different root. If detailed welding was
            # clean, never let the probe suppress a feasible transfer search.
            if risk and not self.cancelled and not any(
                    s.hits for s, (_, i, _) in zip(samples, self.metadata[snap[1]:])
                    if index < i <= index+3) and any(s.hits for s in samples):
                reset()
                run_seam(q)
                samples = self.samples[snap[0]:]
            record["routes"] = self.routes[route_start:]
            first = next((s for s in samples if s.codes), None)
            if first:
                record.update(rejected=first.codes[0], pairs=sorted({_contact_names(d) for s in samples
                              for d in s.diagnostics if d.code == PE_COLLISION}))
            return first is None and not self.cancelled

        def alternatives():
            if len(cands) > 1:
                yield 0., baseline, cands[1:]
            if automatic and self.use_rrt:
                for offset, positions in alternate_stations(self.scene, baseline):
                    reset()
                    starts = self._wrist_candidates(approach_start, poses, positions)
                    if not starts:
                        self.candidates.append(dict(weld=seam.name, offset_mm=offset, rejected="approach_ik"))
                    yield offset, positions, starts

        primary = cands[0].q_deg if cands else None
        if trial(primary, 0, 0., True) or self.cancelled:
            self.report_progress(index+3)
            return
        original = self.samples[snap[0]:]
        wrist = {j.name for j in self.scene.kin.active[3:6]}
        retry_wrist = any(
            (d.code in (PE_JOINT_FLIP, PE_JOINT_WRAP, PE_JOINT_LIMIT) and d.detail.get("joint") in wrist)
            or (d.code == PE_SINGULARITY and d.detail.get("type") == "wrist") or d.code == PE_IK_NO_CONVERGE
            for s, (_, i, _) in zip(original, self.metadata[snap[1]:]) if index < i <= index+3
            for d in s.diagnostics)
        retry_collision = self.use_rrt and any(s.hits for s in original)
        if not (retry_wrist or retry_collision) or self.previous is None and not cands:
            self.report_progress(index+3)
            return
        # Preserve the full diagnostic path on failure, never splice a clear
        # endpoint into a different approach or carry over an old RRT verdict.
        saved = (original, self.metadata[snap[1]:], self.previous, self.axes, self.time,
                 self.retried[snap[5]:], self.lifted[snap[6]:], self.rrt[snap[7]:], self.routes[route_start:])
        accepted = False
        for delta, stations, starts in alternatives():
            for branch, start_pose in enumerate(starts, int(not delta)):
                reset()
                if self.cancelled_now():
                    break
                if trial(start_pose.q_deg, branch, delta, False):
                    accepted = True
                    if delta:
                        self.tracked = True
                    break
                if retry_wrist and not delta and len(self.samples) > snap[0] and not self.cancelled:
                    alt = self.samples[snap[0]:]
                    if self._seam_score(alt) < self._seam_score(saved[0]):
                        saved = (alt, self.metadata[snap[1]:], self.previous, self.axes, self.time,
                                 self.retried[snap[5]:], self.lifted[snap[6]:],
                                 self.rrt[snap[7]:], self.routes[route_start:])
            if accepted or self.cancelled:
                break
        if not accepted:
            reset()
            if self.cancelled:
                stations = baseline
                run_seam(None)
            else:
                samples, metadata, self.previous, self.axes, self.time, retried, lifted, rrt, routes = saved
                self.samples.extend(samples)
                self.metadata.extend(metadata)
                self.retried.extend(retried)
                self.lifted.extend(lifted)
                self.rrt.extend(rrt)
                self.routes.extend(routes)
        self.report_progress(index+3)

    def finish(self, source_inputs):
        _global_samples(self.samples, self.scene.kin)
        frames = []
        counts = {}
        for (t, i, axes), sample in zip(self.metadata, self.samples, strict=True):
            seg = self.program.segments[i]
            status = CollisionReport("", [sample]).status
            ordinal = counts.get(i, 0)
            counts[i] = ordinal+1
            frames.append(SolvedFrame(t, i, seg.phase, seg.weld_id, sample.joints, axes,
                                      np.reshape(sample.matrix, (4, 4)), sample.diagnostics, status,
                                      dwell_s=self.holds.get(i, {}).get(ordinal, 0.),
                                      sense_index=self.sense_indices.get(i, {}).get(ordinal)))
        checked_axes = ()
        if self.tracked or any(s.positioner_targets or s.positioner_motion for s in self.program.segments):
            checked_axes = tuple(tuple((k, tuple(q)) for k, q in f.positioner_joints.items()) for f in frames)
        return SolvedTrajectory(self.program, tuple(frames), CollisionReport(self.program.id, self.samples),
                                self.scene.kin, self.scene.base, self.scene.flange_tcp, self.cancelled,
                                tuple(self.retried), tuple(self.lifted), source_inputs, tuple(self.rrt),
                                carrier=self.scene.carrier_motion, checked_axes=checked_axes,
                                routes=tuple(self.routes), candidates=tuple(self.candidates))


def plan_program(project, robot_model, kin, welds, *, approach_mm=30., weld_speed_mm_s=None,
                 transition_speed_deg_s=60., max_joint_step_deg=5., positioner_joints=None,
                 cancel_check=None, progress_cb=None, joint_limits=None, mounts=None,
                 home_joints=None, return_home=False, program=None, use_rrt=True,
                 rrt_seed=20261223, rrt_max_iters=600, static_scene=None, step_mm=10.,
                 correction: CorrectionResult | None = None, correction_weld_ids=None, use_dls=None,
                 weave_strategy="native"):
    """Solve a program using one local scene. Progress counts completed segments.

    positioner_joints can be one ID-to-vector mapping or a sequence of mappings
    in weld order. Axes travel from home to each target during transitions.
    Omit the carrier target for automatic stationing and long-seam tracking.
    use_dls overrides automatic selection for repeatable comparisons. Carrier slides use
    millimetres at 500 mm/s, with independent 5 mm collision sampling.
    """
    if weave_strategy not in ("native", "sampled"):
        raise WeldError("ERR_WEAVE", "摆动策略无效")
    welds = list(welds)
    selected_ids = tuple(w.id for w in welds)
    if project.active_setup_id:
        from weldstudio.welds.setups import require_setup_scope
        allowed = set(require_setup_scope(project).weld_ids)
        if any(w.id not in allowed for w in welds):
            raise WeldError("ERR_PROGRAM", "不能规划其他工步的焊缝")
    disabled = {w.id for w in project.welds if not w.enabled}
    if (any(not w.enabled or w.id in disabled for w in welds)
            or program and any(s.weld_id in disabled for s in program.segments)):
        raise WeldError("ERR_PROGRAM", "轨迹包含已禁用的焊缝，请重新生成程序")
    if not all(isfinite(v) and v > 0 for v in (max_joint_step_deg, transition_speed_deg_s, step_mm)):
        raise WeldError("ERR_PROGRAM", "关节步长与转场速度必须为正")
    if program is None:
        program = make_program(project, robot_model, welds, approach_mm=approach_mm,
                               weld_speed_mm_s=weld_speed_mm_s, home_joints=home_joints
                               if home_joints is not None else (robot_model.joint_zeros or (0.,)*kin.dof),
                               return_home=return_home)
    runs = list(weld_runs(project, welds))
    program = expand_legacy_program(program, runs, len(welds))
    segments = program.segments
    park = bool(segments and segments[-1].phase == "park")
    offset = 1
    while (offset < len(segments) and segments[offset].phase == "transition"
           and segments[offset].joint_mode == "explicit" and not segments[offset].weld_id):
        offset += 1
    if (program.robot_id != robot_model.id or not welds or len(segments) != offset+4*len(runs)+park
            or segments[0].phase != "home" or segments[0].joints != program.home_joints):
        raise WeldError("ERR_PROGRAM", "仅支持标准段序，请重新生成轨迹")
    home = tuple(joint_vector(kin, program.home_joints).tolist())
    geometry = _weld_geometry(project, (run[1] for run in runs))
    if correction is not None:
        if static_scene is not None:
            raise WeldError("ERR_SCENE", "纠偏后必须按新位姿构建场景，不能传入旧静态索引")
        # Exports compare against the nominal input and the exact offset. Neither
        # the project nor caller-supplied candidate seams are mutated.
        if correction_weld_ids is not None:
            correction_weld_ids = ((correction_weld_ids,) if isinstance(correction_weld_ids, str)
                                   else tuple(correction_weld_ids))
            selected, _ = correction_targets(project, correction_weld_ids)
        source_inputs = deepcopy((_configuration(project, robot_model), geometry, program,
                                  correction, correction_weld_ids))
        project = apply_correction(project, correction, weld_ids=correction_weld_ids)
        if correction.confidence <= 0:
            raise WeldError("ERR_CORRECTION", "不能使用未收敛或零置信度偏移规划")
        welds = [deepcopy(w) for w in welds]
        for weld in welds:
            if correction_weld_ids is None or weld.id in selected:
                transform_weld(weld, correction.offset_matrix)
        runs = list(weld_runs(project, welds))
    if static_scene is None:
        scene = StaticScene(project, robot_model, kin, mounts=cell_mounts(project) if mounts is None else mounts)
    else:
        scene = _scene(project, robot_model, kin, static_scene, {})
        if mounts is not None and any(scene.mounts.get(k) != v for k, v in mounts.items()):
            raise WeldError("ERR_SCENE", "挂载关系与静态场景不一致")
    if correction is None:
        source_inputs = (scene._snapshot, deepcopy(geometry), deepcopy(program))
    planner = _Planner(scene, program, max_joint_step_deg, transition_speed_deg_s, joint_limits,
                       cancel_check, progress_cb, use_rrt=use_rrt, rrt_seed=rrt_seed,
                       rrt_max_iters=rrt_max_iters, step_mm=step_mm)
    planner.weave_strategy = weave_strategy
    options = deepcopy(dict(selected_ids=selected_ids, max_joint_step_deg=max_joint_step_deg,
                            transition_speed_deg_s=transition_speed_deg_s, positioner_joints=positioner_joints,
                            joint_limits=joint_limits, mounts=scene.mounts, use_rrt=use_rrt, rrt_seed=rrt_seed,
                            rrt_max_iters=rrt_max_iters, step_mm=step_mm, use_dls=use_dls,
                            correction=correction, correction_weld_ids=correction_weld_ids))
    targets = positioner_joints or {}
    automatic = False
    if isinstance(targets, dict):
        if scene.carrier and scene.carrier.kind == "linear_track" and scene.carrier.id not in targets:
            automatic = True
            targets = [{**targets, **x} for x in compute_gantry_stationing(project, welds, kin)]
        else:
            targets = [targets]*len(welds)
    if len(targets) != len(welds):
        raise WeldError("ERR_PROGRAM", "变位机目标数与焊缝数不一致")
    # A stored rotary target overrides the panel's common angle for that weld
    # only. Keep independent carrier stationing and all other external axes.
    if any(s.positioner_targets for s in segments):
        by_weld = {}
        for segment in segments:
            saved = segment.positioner_targets
            if segment.phase == "weld":
                if by_weld.setdefault(segment.weld_id, saved) != saved:
                    raise WeldError("ERR_PROGRAM", "同缝多道角度不一致")
            elif saved:
                raise WeldError("ERR_PROGRAM", "分缝目标角只能写入焊接段")
        targets = [dict(t) for t in targets]
        for i, weld in enumerate(welds):
            for key, q in by_weld.get(weld.id, {}).items():
                pos = scene.options.get(key)
                if not pos or scene.mounts.get(weld.part_id) != key:
                    raise WeldError("ERR_REFERENCE", f"{weld.name} 未装夹在指定变位机上")
                validate_rotary_target(pos.kind, pos.carries_robot, list(map(vars, pos.axes)), q)
                targets[i][key] = tuple(q)
    if any(s.positioner_motion for s in segments):
        if any(s.positioner_targets and s.positioner_motion for s in segments):
            raise WeldError("ERR_PROGRAM", "positioner_targets 与 positioner_motion 互斥")
        for segment in segments:
            if segment.positioner_motion and (segment.phase != "weld" or not segment.weld_id):
                raise WeldError("ERR_PROGRAM", "positioner_motion 必须绑定焊接段")
    planner.append(0, [_joint_station(scene, home, planner.axes)], [0.])
    for i in range(1, offset):
        q = tuple(joint_vector(kin, segments[i].joints))
        pose = world_tcp(kin, q, scene.base_at(planner.axes), scene.flange_tcp)
        planner.transition(i, pose, planner.axes, q)
    for i, (source, weld, pass_index, spec) in enumerate(runs):
        axes = {**planner.axes, **{key: tuple(v) for key, v in targets[source].items()}}
        scene.placement(axes)
        # Short programs keep the existing numerical path and byte-stable exports.
        fast = weld.length/planner.step_mm > 32 if use_dls is None else use_dls
        with dls_mode(fast):
            planner.weld(offset+4*i, weld, axes, pass_index, spec, automatic=automatic)
    solved = replace(planner.finish(source_inputs), correction=correction, weave_strategy=weave_strategy,
                     planning_options=options, correction_weld_ids=correction_weld_ids)
    if (weave_strategy == "sampled" or any(w.sensing for w in welds)
            or any(s.positioner_motion for s in segments) or offset > 1):
        solved = replace(solved, verified_motion=solved.motion_record())
    return solved
