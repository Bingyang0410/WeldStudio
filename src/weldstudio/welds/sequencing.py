"""Deterministic ordering of enabled seams. All distances are in world mm."""
from copy import deepcopy
from dataclasses import dataclass
from math import dist, isfinite
from statistics import fmean

from weldstudio.core.models import WeldError, WeldSeam


@dataclass(frozen=True)
class SequenceResult:
    strategy: str
    ordered_ids: tuple[str, ...]
    flipped_ids: tuple[str, ...]
    ordered_welds: tuple[WeldSeam, ...]
    enabled_count: int
    disabled_count: int
    before_travel_mm: float
    after_travel_mm: float
    travel_reduction_mm: float
    travel_reduction_pct: float
    before_min_spacing_mm: float
    after_min_spacing_mm: float
    before_mean_spacing_mm: float
    after_mean_spacing_mm: float
    summary_zh: str


def _centroid(weld):
    total = 0.
    moment = [0., 0., 0.]
    for p, q in zip(weld.points, weld.points[1:]):
        length = dist(p.xyz, q.xyz)
        total += length
        for i in range(3):
            moment[i] += length*(p.xyz[i]+q.xyz[i])*.5
    return tuple(x/total for x in moment) if total else weld.points[0].xyz


def _spacing(order, centers):
    gaps = [dist(centers[i], centers[j]) for i, j in zip(order, order[1:])]
    return (min(gaps), fmean(gaps)) if gaps else (0., 0.)


def _orient(order, ends, start, allow_flip):
    """Exact two-state shortest path for the chosen permutation."""
    if not order:
        return 0., ()
    choices = range(2 if allow_flip else 1)
    costs = [dist(start, ends[order[0]][d]) if start is not None else 0. for d in choices]
    parents = []
    for i, j in zip(order, order[1:]):
        row = [min((costs[p]+dist(ends[i][1-p], ends[j][d]), p) for p in choices) for d in choices]
        costs = [v for v, _ in row]
        parents.append([p for _, p in row])
    cost, d = min((c, i) for i, c in enumerate(costs))
    directions = [d]
    for row in reversed(parents):
        directions.append(row[directions[-1]])
    return cost, tuple(reversed(directions))


def _seeds(size):
    # Bound multi-start cost for large assemblies, keeping the original first.
    return range(0, size, max(1, (size+11)//12))


def _nearest(ends, first, direction, allow_flip):
    remaining = set(range(len(ends)))
    order = [first]
    remaining.remove(first)
    point = ends[first][1-direction]
    while remaining:
        _, i, d = min((dist(point, ends[i][d]), i, d) for i in remaining
                      for d in range(2 if allow_flip else 1))
        order.append(i)
        remaining.remove(i)
        point = ends[i][1-d]
    return order


def _shortest(ends, start, flip):
    n = len(ends)
    order = list(range(n))
    best, directions = _orient(order, ends, start, flip)
    seeds = set(_seeds(n))
    if start is not None and n:
        seeds.add(min(order, key=lambda i: min(dist(start, p) for p in ends[i])))
    for seed in sorted(seeds):
        for d in range(2 if flip else 1):
            candidate = _nearest(ends, seed, d, flip)
            cost, flags = _orient(candidate, ends, start, flip)
            if cost < best:
                best, order, directions = cost, candidate, flags

    # 2-opt: reversing and flipping a block preserves its internal distances.
    # Without flips, prefix sums account for directed internal edge changes.
    for _ in range(min(n, 32)):
        a = [ends[i][d] for i, d in zip(order, directions)]
        b = [ends[i][1-d] for i, d in zip(order, directions)]
        prefix = [0.]
        for k in range(1, n):
            prefix.append(prefix[-1]+(0. if flip else dist(b[k], a[k-1])-dist(b[k-1], a[k])))
        gain, move = 1e-10, None
        for i in range(n-1):
            prev = b[i-1] if i else start
            for j in range(i+1, n):
                change = prefix[j]-prefix[i]
                if prev is not None:
                    change += dist(prev, b[j] if flip else a[j])-dist(prev, a[i])
                if j+1 < n:
                    change += dist(a[i] if flip else b[i], a[j+1])-dist(b[j], a[j+1])
                if -change > gain:
                    gain, move = -change, (i, j+1)
        if move is None:
            break
        i, stop = move
        candidate = order[:i]+order[i:stop][::-1]+order[stop:]
        cost, flags = _orient(candidate, ends, start, flip)
        if cost >= best:
            break
        best, order, directions = cost, candidate, flags
    return order, best, directions


def _thermal(centers, start):
    """Alternate about the centroid while keeping clear of the last two hot zones."""
    order = list(range(len(centers)))
    if len(order) < 3:
        return order
    center = tuple(map(fmean, zip(*centers)))
    baseline = _spacing(order, centers)

    def score(path):
        minimum, mean = _spacing(path, centers)
        return (minimum > baseline[0] and mean > baseline[1], minimum, mean)

    best = score(order)
    # For rows of parallel ribs, jumping by half a panel avoids a local
    # cluster at the end of a greedy route. Compare all spatial axes.
    if start is None:
        for axis in range(3):
            rows = sorted(order, key=lambda i: (centers[i][axis], i))
            half = len(rows)//2
            path = [i for pair in zip(rows[half:], rows[:half]) for i in pair]
            if len(rows) % 2:
                path.append(rows[-1])
            rank = score(path)
            if rank > best:
                best, order = rank, path
    anchors = _seeds(len(order)) if start is None else [min(order, key=lambda i: dist(start, centers[i]))]
    for first in anchors:
        path = [first]
        remaining = set(order)-{first}
        while remaining:
            previous = centers[path[-1]]
            opposite = tuple(2*c-x for c, x in zip(center, previous))

            def preference(i):
                gap = dist(centers[i], previous)
                recent = min(gap, dist(centers[i], centers[path[-2]])) if len(path) > 1 else gap
                return gap+.3*recent-.2*dist(centers[i], opposite), -i

            path.append(max(remaining, key=preference))
            remaining.remove(path[-1])
        rank = score(path)
        if rank > best:
            best, order = rank, path
    # Greedy jumps can leave two hot neighbours at the tail. Reinsert
    # either end of the closest pair where the bottleneck improves.
    for _ in range(min(len(order), 12)):
        k = min(range(1, len(order)), key=lambda j: dist(centers[order[j-1]], centers[order[j]]))
        previous = order
        for index in (k-1, k):
            if start is not None and index == 0:
                continue
            rest = previous[:index]+previous[index+1:]
            for slot in range(int(start is not None), len(order)):
                path = rest[:slot]+[previous[index]]+rest[slot:]
                rank = score(path)
                if rank > best:
                    best, order = rank, path
        if previous == order:
            break
    return order


def order_welds(welds, *, strategy="shortest_travel", start_xyz=None, allow_flip=True) -> SequenceResult:
    if strategy not in ("shortest_travel", "thermal_balanced"):
        raise WeldError("ERR_PROGRAM", "未知焊缝顺序策略")
    if start_xyz is not None:
        start_xyz = tuple(start_xyz)
        if len(start_xyz) != 3 or not all(map(isfinite, start_xyz)):
            raise WeldError("ERR_PROGRAM", "起点必须是有效的三维坐标")
    active, disabled = [], []
    for w in welds:
        (active if w.enabled else disabled).append(w)
    n = len(active)
    ends = [(w.points[0].xyz, w.points[-1].xyz) for w in active]
    centers = [_centroid(w) for w in active]
    before, _ = _orient(list(range(n)), ends, start_xyz, False)
    minimum, mean = _spacing(list(range(n)), centers)
    if strategy == "shortest_travel":
        order, after, directions = _shortest(ends, start_xyz, allow_flip)
    else:
        order = _thermal(centers, start_xyz)
        after, directions = _orient(order, ends, start_xyz, allow_flip)
    new_min, new_mean = _spacing(order, centers)
    reduction = before-after
    pct = 100*reduction/before if before else 0.
    ordered = tuple(deepcopy(w) for w in [active[i] for i in order]+disabled)
    flipped = []
    for w, d in zip(ordered, directions):
        if d:
            w.flip()
            flipped.append(w.id)
    if strategy == "shortest_travel":
        summary = f"最短空程    {before:.1f} → {after:.1f} mm    减少 {reduction:.1f} mm（{pct:.1f}%）"
    else:
        summary = (f"热分散防变形    相邻质心最小间距 {minimum:.1f} → {new_min:.1f} mm"
                   f"    平均间距 {mean:.1f} → {new_mean:.1f} mm")
    summary += f"    ·    启用 {n} 条，翻转 {len(flipped)} 条，禁用 {len(disabled)} 条"
    return SequenceResult(strategy, tuple(w.id for w in ordered), tuple(flipped), ordered, n, len(disabled),
                          before, after, reduction, pct, minimum, new_min, mean, new_mean, summary)


def apply_weld_order(project, result) -> list[WeldSeam]:
    """Apply only the order and direction, keeping existing editor references."""
    by_id = {w.id: w for w in project.welds}
    if len(result.ordered_ids) != len(by_id) or set(result.ordered_ids) != by_id.keys():
        raise WeldError("ERR_PROGRAM", "焊缝列表已改变，请重新排序")
    ordered = [by_id[i] for i in result.ordered_ids]
    flips = set(result.flipped_ids)
    for w, proposed in zip(ordered, result.ordered_welds):
        points = list(reversed(w.points)) if w.id in flips else w.points
        if (w.enabled != proposed.enabled or (not w.enabled and w.id in flips)
                or [p.xyz for p in points] != [p.xyz for p in proposed.points]):
            raise WeldError("ERR_PROGRAM", "焊缝几何或启用状态已改变，请重新排序")
    if flips or project.welds != ordered:
        for uid in flips:
            by_id[uid].flip()
        project.welds[:] = ordered
        project.programs[:] = [p for p in project.programs if not any(s.weld_id in by_id for s in p.segments)]
    return project.welds
