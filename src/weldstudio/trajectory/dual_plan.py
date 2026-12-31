"""Two independent environment solves and a shared, sampled world-space interlock.

The clearance is a lower bound from transformed body AABBs at sampled times.
It may be zero for disjoint meshes. This is not a continuous swept-volume proof.
All times are seconds, all world coordinates and rail positions millimetres.
"""
from bisect import bisect_left
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace
from math import floor, inf, isfinite

import numpy as np

from weldstudio.collision.scene import StaticScene, arm_key
from weldstudio.core.models import (
    Diagnostic, PE_ARM_INTERFERENCE, PE_COLLISION, PE_NOT_CHECKED, PE_SADDLE_GAP,
    Program, ProgramSegment, SYNC_WAIT_PHASE, WeldError,
)
from weldstudio.robot.dual_arm import DualAssignmentResult, _chains, _time, assign_dual_welds
from weldstudio.robot.layout import minimum_saddle_pitch
from .diagnostics import fully_clear
from .plan import SolvedTrajectory, _Planner, _joint_station, plan_program
from .playback import PlaybackFrame, evaluate_timeline
from .program import cell_mounts


@dataclass(frozen=True)
class SyncBarrier:
    sync_id: int
    waiting_robot_id: str
    releasing_robot_id: str
    wait_start_s: float
    wait_end_s: float
    trigger_time_s: float
    reason_zh: str
    before_weld_id: str | None
    after_weld_id: str | None


@dataclass(frozen=True)
class DualConflict:
    t_s: float
    code: str
    pair: tuple[str, str]
    names: tuple[str, str]
    point_mm: tuple[float, float, float] | None
    gap_mm: float | None
    min_gap_mm: float | None
    weld_ids: dict[str, str | None]
    detail: dict


@dataclass(frozen=True)
class DualSolvedTrajectory:
    robot_ids: tuple[str, str]
    arm_trajectories: dict[str, SolvedTrajectory]
    assignment: DualAssignmentResult
    sync_barriers: tuple[SyncBarrier, ...]
    conflicts: tuple[DualConflict, ...]
    sample_times_s: tuple[float, ...]
    duration_s: float
    single_arm_reference_s: float
    speedup_ratio: float
    min_saddle_gap_mm: float | None
    observed_min_saddle_gap_mm: float | None
    min_clearance_mm: float | None
    status: str
    cancelled: bool
    resolution_log: tuple[str, ...]
    code_counts: dict[str, int]
    strategy: str
    _source: object = field(repr=False, compare=False)

    # An editable program, axes dict or assignment must not inherit a previous
    # joint scan merely because the enclosing dataclass still says CLEAR.
    _verified: tuple = field(default=(), repr=False, compare=False)

    checked_frames: int = 0
    total_frames: int = 0

    @property
    def planning_details(self):
        arms = [a.planning_details for a in self.arm_trajectories.values()]
        errors = [a["first_error"] for a in arms if a["first_error"]]
        errors.extend(dict(stage="dual_sync", t_s=c.t_s, code=c.code, pairs=c.names) for c in self.conflicts)
        first = min(errors, key=lambda e: e["t_s"], default=None)
        stage = first["stage"] if first else ("dual_sync" if self.status != "CLEAR" else None)
        pairs = {c.names for c in self.conflicts}
        for a in arms:
            pairs.update(a["collision_pairs"])
        return dict(failed_stage=stage, first_error=first, checked_frames=self.checked_frames,
                    total_frames=self.total_frames, arms=arms, collision_pairs=sorted(pairs))

    def _scan_inputs(self):
        paths = []
        for rid in self.robot_ids:
            arm = self.arm_trajectories[rid]
            frames = tuple((f.t_s, f.segment_index, f.phase, f.weld_id, f.joints_deg,
                            tuple(sorted(f.positioner_joints.items())), tuple(f.tcp_matrix.flat))
                           for f in arm.frames)
            paths.append((arm.program, frames))
        return (self.robot_ids, self.assignment, self.strategy, self.sync_barriers, self.sample_times_s,
                self.duration_s, self.single_arm_reference_s, self.speedup_ratio, self.min_saddle_gap_mm,
                self.observed_min_saddle_gap_mm, self.min_clearance_mm, tuple(paths))

    def matches_verification(self):
        return bool(self._verified) and self._verified == self._scan_inputs()

    def matches_source(self, project):
        return self._source == project


@dataclass(frozen=True)
class DualPlaybackFrame:
    t_s: float
    arm_frames: dict[str, PlaybackFrame]
    positioner_joints: dict[str, tuple[float, ...]]
    conflicts: tuple[DualConflict, ...]
    diagnostics: tuple[Diagnostic, ...]
    status: str


def _frames(arms, t):
    frames = {rid: evaluate_timeline(arm, t) for rid, arm in arms.items()}
    axes = {}
    for f in frames.values():
        for key, q in f.positioner_joints.items():
            if key in axes and axes[key] != q:
                raise WeldError("ERR_PROGRAM", "两臂的共享外轴指令不同步")
            axes[key] = q
    return frames, axes


def arm_event(slot, event):
    d = event.detail
    detail = dict(d) if isinstance(d, dict) else dict(message=d)
    if "pair" in detail:
        detail["pair"] = tuple(arm_key(slot, k) for k in detail["pair"])
    return Diagnostic(event.code, dict(detail, arm=slot))


def evaluate_dual_timeline(dual_solved: DualSolvedTrajectory, t_s: float) -> DualPlaybackFrame:
    if not isfinite(t_s):
        raise ValueError("无效时间")
    s = dual_solved
    t = min(max(0., t_s), s.duration_s)
    frames, axes = _frames(s.arm_trajectories, t)
    i = bisect_left(s.conflicts, t-1e-9, key=lambda c: c.t_s)
    j = i
    while j < len(s.conflicts) and s.conflicts[j].t_s <= t+1e-9:
        j += 1
    hits = s.conflicts[i:j]
    events = [arm_event(slot, d) for slot, f in enumerate(frames.values(), 1) for d in f.diagnostics]
    events.extend(Diagnostic(c.code, c.detail) for c in hits)
    priority = ("CLEAR", "WARNING", "NOT_CHECKED", "COLLISION")
    state = max((f.status for f in frames.values()), key=priority.index)
    if s.cancelled or s.assignment.unassigned_weld_ids:
        state = "NOT_CHECKED"
    return DualPlaybackFrame(t, frames, axes, hits, tuple(events), "COLLISION" if hits else state)


def _scenes(project, chains, geometry):
    scenes = {}
    if geometry is None and project.parts:
        from weldstudio.cad.importer import read_geometry
        geometry = {p.id: read_geometry(p) for p in project.parts}
    for robot, kin in zip(project.robots, chains):
        # Retain both robot IDs for pedestal exemptions. The other saddle is
        # dynamic and belongs exclusively to the cross-arm query, never to Home.
        local = replace(project, positioners=[p for p in project.positioners
                                              if p.carries_robot in (None, robot.id)])
        scenes[robot.id] = StaticScene(local, robot, kin, geometry=geometry, mounts=cell_mounts(local))
    return scenes


class _Bodies:
    """One immutable index per link, torch envelope or carrier, reused across schedules."""
    def __init__(self, slot, scene):
        self.scene = scene
        self.track = scene.carrier
        self.keys = [k for k in scene.indices if k.startswith(("link:", "torch:"))]
        if self.track:
            self.keys.append("positioner:"+self.track.id)
        self.ids = [arm_key(slot, k) for k in self.keys]
        self.names = [f"Arm-{slot} · "+(self.track.name or self.track.id if k.startswith("positioner:")
                                       else scene.names[k]) for k in self.keys]
        self.obs = [scene.indices[k] for k in self.keys]
        self.centers = np.array([o.center for o in self.obs])[:, :, None]
        self.radii = np.array([o.radius for o in self.obs])[:, :, None]

    def place(self, f):
        mats = []
        available = []
        for i, key in enumerate(self.keys):
            kind, uid = key.split(":", 1)
            if kind == "positioner":
                mat = self.scene.placement(f.positioner_joints)[0][uid]
            elif not f.link_matrices:
                continue  # No invented pose on IK failure. Still test both saddles.
            else:
                mat = f.link_matrices[uid] if kind == "link" else f.tcp_matrix
            available.append(i)
            mats.append(mat)
        matrices = np.asarray(mats).reshape(-1, 4, 4)
        rot = matrices[:, :3, :3]
        centers = (rot @ self.centers[available])[:, :, 0]+matrices[:, :3, 3]
        radii = (abs(rot) @ self.radii[available])[:, :, 0]
        return available, matrices, centers, radii


@dataclass(frozen=True)
class SpacetimeCheck:
    conflicts: tuple[DualConflict, ...]
    sample_times_s: tuple[float, ...]
    min_saddle_gap_mm: float | None
    observed_min_saddle_gap_mm: float | None
    min_clearance_mm: float | None
    cancelled: bool
    incomplete: bool
    checked_frames: int = 0
    total_frames: int = 0


def _pitch(bodies, requested):
    tracks = [b.track for b in bodies]
    if not all(t and t.kind == "linear_track" for t in tracks):
        return None
    a, b = tracks
    if (any(len(t.axes) != 1 or t.axes[0].kind != "prismatic" for t in tracks)
            or a.parent != b.parent or not np.allclose(a.placement, b.placement, rtol=0, atol=1e-7)
            or not np.allclose(a.axes[0].axis_matrix, b.axes[0].axis_matrix, rtol=0, atol=1e-7)):
        raise WeldError("ERR_PROGRAM", "双滑鞍须共用同一梁原点与轴向")
    values = [v for v in (requested, a.min_saddle_gap_mm, b.min_saddle_gap_mm) if v is not None]
    if any(not isfinite(v) or v <= 0 for v in values):
        raise WeldError("ERR_PROGRAM", "滑鞍间距必须为正")
    return max([minimum_saddle_pitch([b.scene.kin for b in bodies]), *values])


def verify_dual_spacetime(project, arm_trajectories, *, dt_s=.05, min_saddle_gap_mm=None,
                          geometry=None, cancel_check=None, progress_cb=None, _bodies=None):
    """Full union of both command grids and a uniform time grid, including both endpoints."""
    if not isfinite(dt_s) or dt_s <= 0:
        raise WeldError("ERR_PROGRAM", "联合采样周期必须为正")
    ids = tuple(r.id for r in project.robots)
    arms = {rid: arm_trajectories[rid] for rid in ids}
    chains = _chains(project, [a.kin for a in arms.values()])
    if _bodies is None:
        scenes = _scenes(project, chains, geometry)
        _bodies = tuple(_Bodies(i, s) for i, s in enumerate(scenes.values(), 1))
    left, right = _bodies
    pitch = _pitch(_bodies, min_saddle_gap_mm)
    duration = max(a.duration_s for a in arms.values())
    times = {f.t_s for a in arms.values() for f in a.frames}
    times.update(i*dt_s for i in range(floor(duration/dt_s)+1) if i*dt_s <= duration)
    times = sorted(times)
    total, checked = len(times), 0
    gaps = clearance = inf
    cancelled = False
    incomplete = any(b.scene.missing_links for b in _bodies)
    hits = []

    for n, t in enumerate(times):
        if cancel_check and cancel_check():
            cancelled = True
            times = times[:n]
            break
        frames, axes = _frames(arms, t)
        f1, f2 = frames.values()
        incomplete |= f1.joints_deg is None or f2.joints_deg is None
        if f1.joints_deg is not None and f2.joints_deg is not None and not any(b.scene.missing_links for b in _bodies):
            checked += 1

        def record(code, i, j, point=None, gap=None, **extra):
            pair = left.ids[i], right.ids[j]
            names = left.names[i], right.names[j]
            welds = {rid: f.weld_id for rid, f in frames.items()}
            detail = dict(t_s=t, pair=pair, names=names, point_mm=point, weld_ids=welds,
                          gap_mm=gap, min_gap_mm=pitch, phases=(f1.phase, f2.phase), **extra)
            hits.append(DualConflict(t, code, pair, names, point, gap, pitch, welds, detail))

        if pitch is not None:
            gap = float(axes[right.track.id][0]-axes[left.track.id][0])
            gaps = min(gaps, gap)
            if gap < pitch:
                record(PE_SADDLE_GAP, -1, -1, gap=gap)
        ia, ma, ca, ra = left.place(f1)
        ib, mb, cb, rb = right.place(f2)
        sep = abs(ca[:, None]-cb)-ra[:, None]-rb
        if sep.size:
            clearance = min(clearance, float(np.linalg.norm(np.maximum(0., sep), axis=2).min()))
        for x, y in zip(*np.nonzero((sep <= 1e-7).all(axis=2))):
            i, j = ia[x], ib[y]
            tool, target = left.obs[i], right.obs[j]
            a, b = ma[x], mb[y]
            if len(tool.mesh.faces) > len(target.mesh.faces):
                tool, target, a, b = target, tool, b, a
            contact = target.contact(tool, np.linalg.inv(b) @ a)
            if contact is not None:
                point = contact.point
                if point is not None:
                    point = tuple((b[:3, :3] @ point+b[:3, 3]).tolist())
                record(PE_ARM_INTERFERENCE, i, j, point, kind=contact.kind,
                       penetration_mm=contact.penetration_mm)
        if progress_cb and (n % 32 == 0 or n+1 == len(times)):
            progress_cb(n+1, len(times))
    if hits:
        clearance = 0.
    elif cancelled or incomplete:
        clearance = inf
    return SpacetimeCheck(tuple(hits), tuple(times), pitch, gaps if gaps < inf else None,
                          clearance if clearance < inf else None, cancelled, incomplete, checked, total)


def _wait_at_home(arm, until, prefix=None):
    """Join verified paths only at an identical park/Home pose. Never teleport."""
    first, *rest = arm.frames
    if prefix:
        frames = prefix.frames
        segments = prefix.program.segments
        samples = prefix.report.samples
    else:
        frames = (first,)
        segments = arm.program.segments[:1]
        samples = arm.report.samples[:1]
    parked = frames[-1]
    if (parked.joints_deg != first.joints_deg or parked.positioner_joints != first.positioner_joints
            or until <= parked.t_s):
        raise WeldError("ERR_PROGRAM", "等待位与后续轨迹起点不一致或无等待时长")
    wait = ProgramSegment(SYNC_WAIT_PHASE, joint_mode="explicit", joints=first.joints_deg)
    offset = len(segments)
    program = replace(arm.program, segments=[*segments, wait, *arm.program.segments[1:]])
    frames = (*frames, replace(first, t_s=until, segment_index=offset, phase=SYNC_WAIT_PHASE),
              *(replace(f, t_s=f.t_s+until, segment_index=f.segment_index+offset) for f in rest))
    joined = [*samples, *arm.report.samples]
    report = replace(arm.report, samples=[replace(s, index=i) for i, s in enumerate(joined)])

    def shift(attr):
        return (*getattr(prefix, attr, ()), *(i+offset for i in getattr(arm, attr)))

    routes = (*getattr(prefix, "routes", ()), *(dict(r, segment=r["segment"]+offset) for r in arm.routes))
    return replace(arm, frames=frames, report=report, program=program, source_inputs=(),
                   routes=routes, candidates=(*getattr(prefix, "candidates", ()), *arm.candidates),
                   transitions_retried=shift("transitions_retried"),
                   transitions_lifted=shift("transitions_lifted"), transitions_rrt=shift("transitions_rrt"))


def _reroute(assignment, routes, seams):
    ids = assignment.robot_ids
    times = {rid: _time([seams[w] for w in routes[rid]], assignment.reach_info) for rid in ids}
    pairs = tuple(p for p in assignment.mirror_pairs
                  if (p.left_weld_id, p.right_weld_id) in zip(*routes.values()))
    owners = {w: rid for rid in ids for w in routes[rid]}
    ratio = 2*max(times.values())/sum(times.values()) if sum(times.values()) else 1.
    summary = "联合调度后    " + " / ".join(
        f"Arm-{i}  {len(routes[r])} 条  {times[r]:.1f} s" for i, r in enumerate(ids, 1))
    return replace(assignment, assignments=owners, arm_weld_ids=routes, mirror_pairs=pairs,
                   estimated_times_s=times, makespan_s=max(times.values()), balance_ratio=ratio,
                   summary_zh=summary)


def plan_dual_program(project, kins, *, strategy="spatial_split", welds=None, geometry=None,
                      dt_s=.05, resolve_conflicts=True, use_rrt=True, cancel_check=None, progress_cb=None,
                      min_saddle_gap_mm=None, positioner_joints=None, joint_limits=None,
                      approach_mm=30., step_mm=10., weld_speed_mm_s=None) -> DualSolvedTrajectory:
    """Plan the selected scope. A partial allocation can never authorize CLEAR."""
    if any(s.positioner_motion for p in project.programs for s in p.segments):
        raise WeldError("ERR_SYNC", "联合规划不允许混用单臂连续变位联动")
    if any(w.enabled and w.sensing and w.sensing.get("enabled", True) for w in project.welds):
        raise WeldError("ERR_SENSE", "含寻位运动时请使用单臂工作站逐点复验")
    chains = _chains(project, kins)
    source = deepcopy(project)
    if not isfinite(dt_s) or dt_s <= 0:
        raise WeldError("ERR_PROGRAM", "联合采样周期必须为正")
    selected = list(project.welds if welds is None else welds)
    if project.active_setup_id:
        from weldstudio.welds.setups import require_setup_scope
        allowed = set(require_setup_scope(project).weld_ids)
        if any(w.enabled and w.id not in allowed for w in selected):
            raise WeldError("ERR_PROGRAM", "不能规划其他工步的焊缝")
    original = {w.id: w for w in project.welds}
    if any(w.id in original and original[w.id] != w for w in selected):
        raise WeldError("ERR_PROGRAM", "选定焊缝已发生变化，请使用工程中的当前焊缝")
    assignment = assign_dual_welds(project, chains, strategy=strategy, welds=selected, geometry=geometry)
    if not assignment.assignments:
        raise WeldError("ERR_PROGRAM", "请先启用至少一条可分配的焊缝")
    seams = {w.id: w for w in selected}
    ids = assignment.robot_ids
    scenes = _scenes(project, chains, geometry)
    bodies = tuple(_Bodies(i, s) for i, s in enumerate(scenes.values(), 1))
    log = list(assignment.warnings)
    cache = {}
    cancelled = False
    targets = positioner_joints or {}
    for pos in project.positioners:
        if pos.id in targets and not pos.carries_robot and tuple(targets[pos.id]) != tuple(a.home for a in pos.axes):
            raise WeldError("ERR_PROGRAM", "双臂规划要求共享工件外轴保持 Home")
    if targets.keys()-{p.id for p in project.positioners}:
        raise WeldError("ERR_REFERENCE", "未知外轴")

    def stop():
        nonlocal cancelled
        cancelled = cancelled or bool(cancel_check and cancel_check())
        return cancelled

    def solve(rid, route):
        if (rid, route) in cache:
            return cache[rid, route]
        scene = scenes[rid]
        robot, kin = scene.robot, scene.kin
        home = next((p.home_joints for p in project.programs if p.robot_id == rid),
                    robot.joint_zeros or (0.,)*kin.dof)
        limits = (joint_limits or {}).get(rid)
        if route:
            arm = plan_program(
                scene.project, robot, kin, [seams[uid] for uid in route], static_scene=scene,
                home_joints=home, return_home=True, use_rrt=use_rrt, joint_limits=limits,
                positioner_joints={k: v for k, v in targets.items() if k in scene.options},
                approach_mm=approach_mm, step_mm=step_mm, weld_speed_mm_s=weld_speed_mm_s,
                cancel_check=stop, progress_cb=progress_cb)
        else:
            program = Program(rid, [ProgramSegment("home", joint_mode="explicit", joints=home)], home)
            planner = _Planner(scene, program, 5., 60., limits, stop, progress_cb)
            planner.append(0, [_joint_station(scene, home, planner.axes)], [0.])
            arm = planner.finish(())
        cache[rid, route] = arm
        return arm

    baseline = {r: solve(r, assignment.arm_weld_ids[r]) for r in ids}
    # Extra retreat/re-entry motion belongs to the joint schedule, not to
    # the original independent-work benchmark.
    reference = sum(a.duration_s for a in baseline.values())

    def attempt(label, allocation, barrier=None, split=None):
        arms = baseline.copy() if allocation is assignment else {
            r: solve(r, allocation.arm_weld_ids[r]) for r in ids}
        if barrier:
            rid = barrier.waiting_robot_id
            prefix, suffix = split or (None, arms[rid])
            arms[rid] = _wait_at_home(suffix, barrier.wait_end_s, prefix)
        result = verify_dual_spacetime(project, arms, dt_s=dt_s, min_saddle_gap_mm=min_saddle_gap_mm,
                                       cancel_check=stop, progress_cb=progress_cb, _bodies=bodies)
        counts = Counter(c.code for c in result.conflicts)
        for arm in arms.values():
            counts.update(arm.report.code_counts)
        missing = len(allocation.unassigned_weld_ids)
        interrupted = stop() or result.cancelled or any(a.cancelled for a in arms.values())
        if missing or interrupted or result.incomplete:
            counts[PE_NOT_CHECKED] += missing or 1
        if interrupted:
            state = "NOT_CHECKED"
        elif result.conflicts or counts[PE_COLLISION]:
            state = "COLLISION"
        elif missing or result.incomplete or any(a.status == "NOT_CHECKED" for a in arms.values()):
            state = "NOT_CHECKED"
        elif all(fully_clear(a) for a in arms.values()):
            state = "CLEAR"
        else:
            state = "WARNING"
        duration = max(a.duration_s for a in arms.values())
        log.append(f"{label} · {state} · 联合采样 {len(result.sample_times_s)} 帧，"
                   f"互碰 {counts[PE_ARM_INTERFERENCE]} 处，滑鞍间距不足 {counts[PE_SADDLE_GAP]} 处")
        solved = DualSolvedTrajectory(
            ids, arms, allocation, (barrier,) if barrier else (), result.conflicts, result.sample_times_s,
            duration, reference, reference/duration if duration else 0., result.min_saddle_gap_mm,
            result.observed_min_saddle_gap_mm, 0. if state == "COLLISION" else result.min_clearance_mm,
            state, interrupted, tuple(log), dict(counts), strategy, source,
            checked_frames=result.checked_frames, total_frames=result.total_frames)
        if state == "CLEAR":
            return replace(solved, _verified=deepcopy(solved._scan_inputs()))
        return solved

    initial = attempt("并行起焊", assignment)
    if initial.status == "CLEAR":
        return initial
    ready = all(fully_clear(a) for a in initial.arm_trajectories.values())
    if assignment.unassigned_weld_ids:
        log.append(f"{len(assignment.unassigned_weld_ids)} 条启用焊缝未分配，请调整站位并重新扫描。")
    elif not ready:
        log.append("单臂轨迹或停靠位未通过，请检查工件干涉、可达性与关节限位。")
    elif initial.conflicts and resolve_conflicts and not stop():
        routes = assignment.arm_weld_ids
        # For late conflicts solve the retreat and re-entry as independent
        # Home-to-Home paths before considering a delay of the complete route.
        first, last = initial.conflicts[0], initial.conflicts[-1]
        for high, low in (ids, ids[::-1]):
            leader = initial.arm_trajectories[high]
            if not routes[low] or not routes[high]:
                continue
            releases = [f.t_s for f in leader.frames if f.phase == "retract"
                        and f.weld_id == last.weld_ids[high] and f.t_s >= last.t_s]
            delays = sorted({max(releases, default=leader.duration_s), leader.duration_s})
            wid = first.weld_ids[low]
            if wid and routes[low].index(wid) > 0:
                cut = routes[low].index(wid)
                before, after = routes[low][:cut], routes[low][cut:]
                prefix, suffix = solve(low, before), solve(low, after)
                if fully_clear(prefix) and fully_clear(suffix):
                    for release in delays:
                        if release <= prefix.duration_s:
                            continue
                        barrier = SyncBarrier(1, low, high, prefix.duration_s, release, first.t_s,
                                              "前序焊缝完成后撤回 Home 再等待交接", before[-1], after[0])
                        trial = attempt(f"Arm-{ids.index(low)+1} 分段退回 Home，等待 "
                                        f"{release-prefix.duration_s:.3f} s", assignment, barrier, (prefix, suffix))
                        if trial.status == "CLEAR" or trial.cancelled:
                            return trial
            for delay in delays:
                reason = "优先臂回到 Home 后交接" if delay == leader.duration_s else "优先臂退枪后错峰启动"
                barrier = SyncBarrier(1, low, high, 0., delay, first.t_s, reason, None, routes[low][0])
                trial = attempt(f"Arm-{ids.index(low)+1} 在 Home 等待 {delay:.3f} s，{reason}", assignment, barrier)
                if trial.status == "CLEAR" or trial.cancelled:
                    return trial
        if len(routes[ids[1]]) > 1:
            flipped = {**routes, ids[1]: routes[ids[1]][::-1]}
            trial = attempt("Arm-2 逆序错峰", _reroute(assignment, flipped, seams))
            if trial.status == "CLEAR" or trial.cancelled:
                return trial
        involved = dict.fromkeys(w for c in initial.conflicts for w in c.weld_ids.values() if w)
        for wid in involved:
            if wid in assignment.manual_weld_ids or len(assignment.reach_info[wid].reachable_robot_ids) != 2:
                continue
            owner = assignment.assignments[wid]
            moved = {r: tuple(w for w in routes[r] if w != wid) if r == owner else (*routes[r], wid) for r in ids}
            trial = attempt(f"共享缝 {seams[wid].name} 跨臂移交", _reroute(assignment, moved, seams))
            if trial.status == "CLEAR" or trial.cancelled:
                return trial
    if initial.conflicts:
        log.append("保留原始冲突，禁止执行。请错开共享区焊缝并复核滑鞍间距与 Home 停靠位置。")
    if stop():
        log.append("扫描已取消，结果不完整。")
        return replace(initial, status="NOT_CHECKED", cancelled=True, resolution_log=tuple(log),
                       code_counts={**initial.code_counts, PE_NOT_CHECKED: 1})
    return replace(initial, resolution_log=tuple(log))
