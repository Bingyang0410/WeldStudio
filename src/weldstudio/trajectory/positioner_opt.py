"""Gravity-assisted workpiece positioning. Angles are absolute axis readings in degrees.

A ranked posture carries no safety claim. Only a successful isolated run AND the
complete sampled cycle, including its park motion, can produce a verified result.
"""
from dataclasses import dataclass
from itertools import product
from math import acos, ceil, degrees, dist, isfinite

import numpy as np

from weldstudio.collision.scene import StaticScene, _positioner_pose
from weldstudio.core.models import WeldError
from weldstudio.core.schema import validate_rotary_target
from weldstudio.welds.classify import _directions, _position
from .diagnostics import fully_clear
from .plan import SolvedTrajectory, plan_program
from .program import cell_mounts, make_program


@dataclass(frozen=True)
class PositionerWeldResult:
    weld_id: str
    weld_name: str
    before_position: str
    after_position: str
    before_approach_z_deg: float
    after_approach_z_deg: float
    before_angles_deg: tuple[float, ...]
    after_angles_deg: tuple[float, ...]
    verified_clear: bool
    note: str
    rejected: tuple[str, ...] = ()

    @property
    def summary_zh(self):
        angles = " / ".join(f"A{i} {v:+.3f}°" for i, v in enumerate(self.after_angles_deg, 1))
        return (f"{self.weld_name}    {self.before_position} → {self.after_position}    {angles}    "
                f"接近角 {self.before_approach_z_deg:.2f}° → {self.after_approach_z_deg:.2f}°    "
                + ("CLEAR" if self.verified_clear else self.note))


@dataclass(frozen=True)
class PositionerOptimizationResult:
    positioner_id: str | None
    weld_results: tuple[PositionerWeldResult, ...]
    solved: SolvedTrajectory | None
    message: str
    cancelled: bool = False
    attempts: int = 0

    @property
    def verified_clear(self):
        return not self.cancelled and fully_clear(self.solved)

    @property
    def program(self):
        return self.solved.program if self.solved else None


def workpiece_positioner(project):
    tables = [p for p in project.positioners if p.carries_robot is None
              and p.kind in ("turntable", "positioner_2axis")]
    return tables[0] if len(tables) == 1 else None


def _home(pos):
    q = tuple(a.home for a in pos.axes)
    if any(not all(map(isfinite, (*a.limit, *(a.soft_limit or ()))))
           or a.operating_limit[0] > a.operating_limit[1] for a in pos.axes):
        raise WeldError("ERR_PROGRAM", "变位机软硬限位交集为空或非有限值")
    validate_rotary_target(pos.kind, pos.carries_robot, list(map(vars, pos.axes)), q)
    return q


class _Orientation:
    def __init__(self, project, pos, weld):
        self.pos = pos
        self.parent = np.eye(4)
        if pos.parent is not None:
            parent = next((r for r in project.robots if r.id == pos.parent), None)
            if not parent:
                raise WeldError("ERR_REFERENCE", "变位机父坐标系不存在")
            self.parent = np.reshape(parent.base_matrix, (4, 4))
        self.home = _home(pos)
        self.inverse = np.linalg.inv(_positioner_pose(pos, self.parent, self.home))
        self.t, self.a = _directions(weld)

    def measure(self, q):
        rotation = (_positioner_pose(self.pos, self.parent, q) @ self.inverse)[:3, :3]
        t, a = rotation @ self.t, rotation @ self.a
        return degrees(acos(float(np.clip(a[2], -1., 1.)))), abs(float(t[2])), _position(t, a)[0]


def positioner_metrics(project, weld, key, q):
    pos = next(p for p in project.positioners if p.id == key)
    frame = _Orientation(project, pos, weld)
    before, _, origin = frame.measure(frame.home)
    after, _, target = frame.measure(q)
    return dict(positioner_id=key, positioner_angles_deg=tuple(q),
                before_position=origin, after_position=target,
                before_approach_z_deg=before, after_approach_z_deg=after)


def _ranked(frame, previous, count, stop):
    """Find distinct local basins, then retain nearby offsets for blocked minima."""
    bounds = [a.operating_limit for a in frame.pos.axes]
    grid = []
    for (lo, hi), start, last in zip(bounds, frame.home, previous):
        spacing = max(15., (hi-lo)/72)
        samples = range(ceil(lo/spacing), int(np.floor(hi/spacing))+1)
        angles = {i*spacing for i in samples if lo <= i*spacing <= hi}
        grid.append(sorted(angles | {lo, hi, start, last}))
    cache = {}

    def score(q):
        if q not in cache:
            angle, slope, _ = frame.measure(q)
            cache[q] = round(angle, 6), round(slope, 8), round(dist(q, previous), 7), q
        return cache[q]

    def offset(q, d):
        return tuple(float(min(hi, max(lo, v+x))) for v, x, (lo, hi) in zip(q, d, bounds))

    coarse = list(product(*grid))
    for q in coarse:
        if stop():
            return []
        score(q)
    coarse.sort(key=score)
    # Find discrete neighbourhood minima rather than taking K adjacent samples.
    minima = []
    for q in coarse:
        neighbours = []
        for g, x in zip(grid, q):
            i = g.index(x)
            neighbours.append(g[max(0, i-1):i+2])
        if all(score(q) <= score(n) for n in product(*neighbours)):
            minima.append(q)
            if len(minima) >= count:
                break
    refined = []
    for seed in minima:
        best = seed
        step = max(15., max((hi-lo)/72 for lo, hi in bounds))
        for _ in range(60):
            if stop():
                return []
            nearby = (offset(best, d) for d in product((-step, 0., step), repeat=len(seed)))
            new = min(nearby, key=score)
            if best == new:
                step *= .5
            best = new
            if step < 1e-6:
                break
        # Snap numerical residue at integer angles, never snap past a stop.
        exact = offset(best, [round(x)-x if abs(round(x)-x) < 2e-5 else 0. for x in best])
        refined.append(exact if score(exact)[:2] <= score(best)[:2] else best)
    pool = set(coarse + refined)
    for q in refined:
        for step in (5., 10., 20., 35.):
            for d in product((-step, 0., step), repeat=len(q)):
                pool.add(offset(q, d))
    # Keep alternatives from separated branches and from both sides of a peak.
    chosen = []
    original = score(frame.home)[:2]
    improved = any(score(q)[:2] < original for q in pool)
    for q in sorted(set(refined), key=score) + sorted(pool, key=score):
        if score(q)[:2] > original or (improved and score(q)[:2] == original):
            continue
        if all(dist(q, known) > 2. for known in chosen):
            chosen.append(q)
            if len(chosen) == count:
                break
    return sorted(chosen, key=score)


def optimize_positioner(project, robot_model=None, kin=None, welds=None, *, geometry=None,
                        max_candidates=12, max_combinations=12, joint_limits=None, home_joints=None,
                        cancel_check=None, progress_cb=None):
    """Plan on an unchanged single-arm cell. Publish no partial or cancelled program."""
    pos = workpiece_positioner(project)
    if pos is None:
        return PositionerOptimizationResult(None, (), None, "无可用工件变位机，请配置一台单轴转台或双轴变位机。")
    home = _home(pos)
    if kin is None and hasattr(robot_model, "model"):
        kin, robot_model = robot_model, robot_model.model
    if len(project.robots) != 1:
        return PositionerOptimizationResult(pos.id, (), None, "变位机分缝优化需要单机器人工作站。")
    robot_model = robot_model or project.robots[0]
    if kin is None:
        from weldstudio.robot import load_robot
        kin = load_robot(robot_model, project.assets)
    if robot_model != project.robots[0] or kin.model != robot_model:
        raise WeldError("ERR_REFERENCE", "运动学模型与工作站不一致")
    mounts = cell_mounts(project)
    ordered = [w for w in (project.welds if welds is None else welds) if w.enabled]
    if not ordered:
        return PositionerOptimizationResult(pos.id, (), None, "请先启用待优化的焊缝。")
    if max_candidates < 1 or max_combinations < 1:
        raise WeldError("ERR_PROGRAM", "候选数与组合复验次数必须为正")
    current = {w.id: w for w in project.welds}
    if len({w.id for w in ordered}) != len(ordered) or any(current.get(w.id) != w for w in ordered):
        raise WeldError("ERR_PROGRAM", "请使用当前工程中不重复的启用焊缝")
    if any(mounts.get(pid) != pos.id for w in ordered for pid in (w.part_ids or (w.part_id,))):
        return PositionerOptimizationResult(pos.id, (), None, "请用夹具将全部待焊工件装夹在同一工件变位机上。")
    if home_joints is None:
        home_joints = next((p.home_joints for p in project.programs if p.robot_id == robot_model.id),
                           robot_model.joint_zeros or (0.,)*kin.dof)
    stop = cancel_check or (lambda: False)
    frames = [_Orientation(project, pos, w) for w in ordered]
    rejected = [[] for w in ordered]
    attempts = 0

    def finish(note, solved=None, qs=None):
        cancelled = bool(stop())
        if cancelled:
            solved, note = None, "寻优已取消，保留原程序"
        ok = fully_clear(solved)
        items = []
        for i, w in enumerate(ordered):
            q = qs[i] if ok else home
            data = positioner_metrics(project, w, pos.id, q)
            items.append(PositionerWeldResult(
                w.id, w.name, data["before_position"], data["after_position"],
                data["before_approach_z_deg"], data["after_approach_z_deg"], home, q, ok,
                note, tuple(rejected[i])))
        return PositionerOptimizationResult(pos.id, tuple(items), solved if ok else None, note, cancelled, attempts)

    if stop():
        return finish("已取消")
    scene = StaticScene(project, robot_model, kin, geometry=geometry, mounts=mounts)
    if scene.missing_links:
        return finish("缺少连杆碰撞网格，无法确认安全")

    def verify(seams, angles):
        nonlocal attempts
        attempts += 1
        program = make_program(project, robot_model, seams, home_joints=home_joints, return_home=True)
        targets = {w.id: q for w, q in zip(seams, angles, strict=True)}
        for segment in program.segments:
            if segment.phase == "weld":
                segment.positioner_targets = {pos.id: targets[segment.weld_id]}
        return plan_program(project, robot_model, kin, seams, program=program, static_scene=scene,
                            use_rrt=True, joint_limits=joint_limits, cancel_check=stop)

    # Lazily verify single runs. A blocked inter-weld move can require a different
    # branch even when both runs individually passed their Home-to-Home checks.
    seen = [dict() for w in ordered]
    rankings = {}
    combined = visits = 0
    budget = len(ordered)*max_candidates+max_combinations
    prefix, stack = [], []
    while combined < max_combinations and attempts < budget and not stop():
        visits += 1
        if visits > budget*max_combinations:
            break
        i = len(prefix)
        if progress_cb:
            progress_cb(i, len(ordered)+1)
        if i == len(ordered):
            final = verify(ordered, prefix)
            combined += 1
            if fully_clear(final):
                if progress_cb:
                    progress_cb(len(ordered)+1, len(ordered)+1)
                return finish("单缝与整套转场、回零复验通过", final, prefix)
            for notes in rejected:
                notes.append(f"组合复验 {final.status} {final.report.code_counts}")
            prefix.pop()
            continue
        if len(stack) == i:
            previous = prefix[-1] if i else home
            if (i, previous) not in rankings:
                rankings[i, previous] = _ranked(frames[i], previous, max_candidates, stop)
            stack.append(iter(rankings[i, previous]))
        q = next(stack[-1], None)
        if q is None:
            stack.pop()
            if not prefix:
                break
            prefix.pop()
            continue
        if q not in seen[i]:
            run = verify([ordered[i]], [q])
            seen[i][q] = fully_clear(run)
            if not seen[i][q]:
                rejected[i].append(f"{q} {run.status} {run.report.code_counts}")
        if seen[i][q]:
            prefix.append(q)
    return finish("候选未通过整机复验，保留原程序，请检查装夹、轴限位和可达性。")
