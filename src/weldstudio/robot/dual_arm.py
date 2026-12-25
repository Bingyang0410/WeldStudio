"""Dual-arm ownership estimates. No IK, collision clearance or motion commands."""
from dataclasses import dataclass
from math import dist, isfinite

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

from weldstudio.core.models import WeldError
from weldstudio.trajectory.program import process_for
from weldstudio.welds.classify import classify_weld
from weldstudio.welds.sequencing import _centroid
from .layout import rail_geometry

STRATEGY_SPATIAL = "spatial_split"
STRATEGY_MIRROR = "thermal_mirror"
STRATEGY_MAKESPAN = "makespan_balance"
DUAL_STRATEGIES = (STRATEGY_SPATIAL, STRATEGY_MIRROR, STRATEGY_MAKESPAN)
STRATEGY_NAMES = dict(zip(DUAL_STRATEGIES, ("空间分区", "对称热平衡", "节拍均衡")))

# Match make_program's approach, retract and non-welding speeds.
_APPROACH_MM = 30.
_TRAVEL_MM_S = 100.
_MIRROR_TOL_MM = 5.


@dataclass(frozen=True)
class SeamReachInfo:
    weld_id: str
    reachable_robot_ids: tuple[str, ...]
    preferred_robot_id: str | None
    distances_mm: dict[str, float]  # maximum point-to-shoulder (or swept axis) distance
    estimated_time_s: float


@dataclass(frozen=True)
class MirrorPair:
    left_weld_id: str
    right_weld_id: str
    position_code: str
    symmetry_error_mm: float


@dataclass(frozen=True)
class DualAssignmentResult:
    strategy: str
    robot_ids: tuple[str, str]
    assignments: dict[str, str]
    manual_weld_ids: tuple[str, ...]
    auto_locked_weld_ids: tuple[str, ...]
    unassigned_weld_ids: tuple[str, ...]
    disabled_weld_ids: tuple[str, ...]
    arm_weld_ids: dict[str, tuple[str, ...]]
    mirror_pairs: tuple[MirrorPair, ...]
    estimated_times_s: dict[str, float]
    makespan_s: float
    balance_ratio: float
    reach_info: dict[str, SeamReachInfo]
    warnings: tuple[str, ...]
    summary_zh: str


def estimate_weld_time_s(project, weld):
    """Nominal root length per pass, including arc waits, approach and return to start."""
    if not weld.enabled:
        return 0.
    process = process_for(project, weld)
    passes = process.passes or (None,)
    length = weld.length
    total = 0.
    for spec in passes:
        speed = spec.speed_mm_s if spec and spec.speed_mm_s is not None else process.speed_mm_s
        if not isfinite(speed) or speed <= 0:
            raise WeldError("ERR_SETTING", f"{weld.name} 焊速无效")
        total += length/speed + process.arc_start_s + process.arc_end_s + 2*_APPROACH_MM/_TRAVEL_MM_S
    return total + (len(passes)-1)*dist(weld.points[-1].xyz, weld.points[0].xyz)/_TRAVEL_MM_S


def _chains(project, kins):
    ids = tuple(r.id for r in project.robots)
    chains = list(kins.values() if isinstance(kins, dict) else kins)
    by_id = {k.model.id: k for k in chains}
    if len(ids) != 2 or len(chains) != 2 or len(by_id) != 2 or set(ids) != set(by_id):
        raise WeldError("ERR_REFERENCE", "焊缝分配需要两台独立机器人和对应的运动链")
    return tuple(by_id[uid] for uid in ids)


def assess_dual_reach(project, kins, welds=None) -> dict[str, SeamReachInfo]:
    """Test every point against a floor shell or the closest allowed slide station."""
    arms = _chains(project, kins)
    centers = {}
    rails = {}
    for k, robot in zip(arms, project.robots):
        base = np.reshape(robot.base_matrix, (4, 4))
        centers[robot.id] = base[:3, 3] + base[:3, :3] @ k.reach_center_mm
        if any(p.carries_robot == robot.id for p in project.positioners):
            direction, _, limits = rail_geometry(project, k)
            rails[robot.id] = direction, limits
    result = {}
    for weld in project.welds if welds is None else welds:
        if not weld.enabled:
            continue
        points = np.array([p.xyz for p in weld.points], dtype=float)
        if len(points) < 2 or not np.isfinite(points).all():
            raise WeldError("ERR_GEOMETRY", f"{weld.name} 点列无效")
        distances, reachable = {}, []
        for k in arms:
            uid = k.model.id
            delta = points-centers[uid]
            inner = .18*k.reach_mm  # Same shoulder plane dead radius as compute_reach_envelope.
            if uid in rails:
                direction, limits = rails[uid]
                along = np.clip(delta @ direction, *limits)
                delta -= along[:, None]*direction
                inner = 0.
            radii = np.linalg.norm(delta, axis=1)
            distances[uid] = float(radii.max())
            if radii.min() >= inner-1e-9 and distances[uid] <= k.reach_mm+1e-9:
                reachable.append(uid)
        preferred = min(reachable, key=distances.get, default=None)
        result[weld.id] = SeamReachInfo(weld.id, tuple(reachable), preferred, distances,
                                        estimate_weld_time_s(project, weld))
    return result


def _partition(project, welds):
    # The gantry placement is shared. Its two base matrices already include Home offsets.
    a, b = (np.reshape(r.base_matrix, (4, 4))[:3, 3] for r in project.robots)
    axis = b-a
    axis[2] = 0.
    length = np.linalg.norm(axis)
    axis = axis/length if length > 1e-9 else np.array([1., 0., 0.])
    centers = {w.id: np.asarray(_centroid(w)) for w in welds}
    side = {key: float((pt-(a+b)/2) @ axis) for key, pt in centers.items()}
    return centers, side, axis


def _mirror_pairs(welds, info, ids, centers, side, axis):
    """Maximize admissible pair count first, then minimize total reflection error."""
    def candidates(slot, sign):
        return [w for w in welds if sign*side[w.id] > 1e-7 and w.robot_id in (None, ids[slot])
                and ids[slot] in info[w.id].reachable_robot_ids]

    left, right = candidates(0, -1), candidates(1, 1)
    if not left or not right:
        return ()
    codes = {w.id: classify_weld(w).position_code for w in left+right}
    lengths = {w.id: w.length for w in left+right}
    tree = cKDTree([centers[w.id] for w in right])
    rows, cols, costs = [], [], []
    # A private dummy column allows an unmatched seam. Strictly positive weights
    # preserve exact mirror edges in the sparse graph, even at zero error.
    penalty = (len(left)+1)*(_MIRROR_TOL_MM+1.)
    for i, w in enumerate(left):
        reflected = centers[w.id]-2*side[w.id]*axis
        for j in sorted(tree.query_ball_point(reflected, _MIRROR_TOL_MM)):
            other = right[j].id
            a, b = lengths[w.id], lengths[other]
            if codes[w.id] != codes[other] or abs(a-b) > max(.05*max(a, b), 2.)+1e-9:
                continue
            rows.append(i)
            cols.append(j)
            costs.append(1.+dist(reflected, centers[other]))
        rows.append(i)
        cols.append(len(right)+i)
        costs.append(penalty)
    graph = csr_matrix((costs, (rows, cols)), shape=(len(left), len(right)+len(left)))
    pairs = []
    for i, j in zip(*min_weight_full_bipartite_matching(graph)):
        if j < len(right):
            a, b = left[i].id, right[j].id
            pairs.append(MirrorPair(a, b, codes[a], float(graph[i, j]-1.)))
    return tuple(pairs)


def _travel(a, b):
    return dist(a.points[-1].xyz, b.points[0].xyz)/_TRAVEL_MM_S if a and b else 0.


def _time(route, info):
    return (sum(info[w.id].estimated_time_s for w in route)
            + sum(_travel(a, b) for a, b in zip(route, route[1:])))


def _distribute(routes, free, ids, info, *, longest_first):
    """Account for all fixed loads before assigning any shared seam."""
    loads = [_time(route, info) for route in routes]
    if longest_first:
        free = sorted(free, key=lambda w: -info[w.id].estimated_time_s)
    for w in free:
        item = info[w.id]
        arrivals = [loads[i]+(_travel(route[-1], w) if route else 0.) for i, route in enumerate(routes)]
        slot = min(range(2), key=lambda i: (arrivals[i], item.distances_mm[ids[i]], len(routes[i]), i))
        routes[slot].append(w)
        loads[slot] = arrivals[slot]+item.estimated_time_s


def _compact(route, info):
    """Keep welding directions fixed. Try a shorter transfer order before exchanging jobs."""
    if len(route) < 3:
        return route
    # Start near the outermost endpoint to avoid first jumping across the cell.
    center = np.mean([w.points[0].xyz for w in route], axis=0)
    start = max(range(len(route)), key=lambda i: dist(route[i].points[0].xyz, center))
    remaining = list(route)
    candidate = [remaining.pop(start)]
    while remaining:
        j = min(range(len(remaining)), key=lambda j: _travel(candidate[-1], remaining[j]))
        candidate.append(remaining.pop(j))
    return min((route, candidate), key=lambda seq: _time(seq, info))


def _improve(routes, movable, info):
    """Try one relocation or pair exchange per round, costing just the changed edges."""
    def contribution(route, i, weld):
        prev = route[i-1] if i else None
        nxt = route[i+1] if i+1 < len(route) else None
        if weld is None:
            return _travel(prev, nxt)
        return info[weld.id].estimated_time_s + _travel(prev, weld) + _travel(weld, nxt)

    def score(a, b):
        return round(max(a, b), 9), round(abs(a-b), 9)

    for _ in range(min(len(movable), 32)):
        a, b = sorted(routes, key=lambda route: -_time(route, info))
        ta, tb = _time(a, info), _time(b, info)
        best, move = score(ta, tb), None
        options = [(j, w, tb-contribution(b, j, w)) for j, w in enumerate(b) if w.id in movable]
        for i, w in enumerate(a):
            if w.id not in movable:
                continue
            base = ta-contribution(a, i, w)
            candidate = score(base+contribution(a, i, None),
                              tb+info[w.id].estimated_time_s+(_travel(b[-1], w) if b else 0.))
            if candidate < best:
                best, move = candidate, (i, None)
            for j, other, rest in options:
                candidate = score(base+contribution(a, i, other), rest+contribution(b, j, w))
                if candidate < best:
                    best, move = candidate, (i, j)
        if move is None:
            break
        i, j = move
        if j is None:
            b.append(a.pop(i))
        else:
            a[i], b[j] = b[j], a[i]


def assign_dual_welds(project, kins, *, strategy=STRATEGY_SPATIAL, welds=None,
                      geometry=None) -> DualAssignmentResult:
    """Estimate ownership without writing back to seams. Coordinates are already world-space."""
    if strategy not in DUAL_STRATEGIES:
        raise WeldError("ERR_PROGRAM", f"未知双臂分配策略 {strategy}")
    seams = list(project.welds if welds is None else welds)
    if len({w.id for w in seams}) != len(seams):
        raise WeldError("ERR_REFERENCE", "分配列表中焊缝 ID 重复")
    enabled = [w for w in seams if w.enabled]
    disabled = tuple(w.id for w in seams if not w.enabled)
    info = assess_dual_reach(project, kins, enabled)
    ids = tuple(r.id for r in project.robots)
    centers, side, axis = _partition(project, enabled)
    fixed, manual, locked, missing, warnings = {}, [], [], [], []
    for w in enabled:
        reachable = info[w.id].reachable_robot_ids
        if w.robot_id is not None:
            if w.robot_id not in ids:
                raise WeldError("ERR_REFERENCE", f"{w.name} 指派的机器人不存在")
            manual.append(w.id)
            if w.robot_id not in reachable:
                warnings.append(f"{w.name} 手动指派的 Arm-{ids.index(w.robot_id)+1} 几何不可达，请复核归属")
        if not reachable:
            missing.append(w.id)
            warnings.append(f"{w.name} 双臂均不可达，未分配，请调整工作站或工件位置")
        elif w.robot_id is not None:
            fixed[w.id] = ids.index(w.robot_id)
        elif len(reachable) == 1:
            fixed[w.id] = ids.index(reachable[0])
            locked.append(w.id)

    pairs = _mirror_pairs(enabled, info, ids, centers, side, axis) if strategy == STRATEGY_MIRROR else ()
    by_id = {w.id: w for w in enabled}
    routes = [[by_id[p.left_weld_id] for p in pairs], [by_id[p.right_weld_id] for p in pairs]]
    excluded = set(missing) | {w.id for route in routes for w in route}
    free = []
    for w in enabled:
        if w.id in excluded:
            continue
        if w.id in fixed:
            routes[fixed[w.id]].append(w)
        elif strategy == STRATEGY_SPATIAL and abs(side[w.id]) > 1e-7:
            routes[int(side[w.id] > 0)].append(w)
        else:
            free.append(w)
    _distribute(routes, free, ids, info, longest_first=strategy != STRATEGY_SPATIAL)
    if strategy == STRATEGY_MAKESPAN:
        movable = {w.id for w in free}
        routes = [_compact(route, info) for route in routes]
        _improve(routes, movable, info)
    ordered = {rid: tuple(w.id for w in route) for rid, route in zip(ids, routes)}
    assignments = {wid: rid for rid in ids for wid in ordered[rid]}
    times = {rid: _time(route, info) for rid, route in zip(ids, routes)}
    makespan = max(times.values())
    total = sum(times.values())
    ratio = 2*makespan/total if total else 1.
    summary = (f"{STRATEGY_NAMES[strategy]}    ·    " + "    /    ".join(
        f"Arm-{i}  {len(ordered[rid])} 条  {times[rid]:.1f} s" for i, rid in enumerate(ids, 1))
        + f"    ·    配对 {len(pairs)}    ·    均衡比 {ratio:.3f}    ·    未分配 {len(missing)}")
    return DualAssignmentResult(strategy, ids, assignments, tuple(manual), tuple(locked), tuple(missing),
                                disabled, ordered, pairs, times, makespan, ratio, info, tuple(warnings), summary)
