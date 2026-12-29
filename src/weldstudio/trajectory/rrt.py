"""Bidirectional RRT-Connect for a fixed scene. Checks are discrete, not swept-volume proofs."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from weldstudio.collision.scene import _operating_limits, build_world, check_world
from weldstudio.core.models import WeldError
from weldstudio.robot.kinematics import joint_vector
from weldstudio.robot.limits import check_limits
from .interpolation import blend, motion
from .program import home_axes

EDGE_CHECK_STEP = .5


@dataclass(frozen=True)
class RRTPlanResult:
    success: bool
    reason: str
    iterations: int = 0
    raw_waypoints: tuple = ()
    raw_axes: tuple = ()
    pruned_waypoints: tuple = ()
    pruned_axes: tuple = ()
    simplified_waypoints: tuple = ()
    simplified_axes: tuple = ()
    dense_waypoints: tuple = ()
    dense_axes: tuple = ()
    raw_length_deg: float = 0.
    pruned_length_deg: float = 0.
    simplified_length_deg: float = 0.


def _axes(scene, values):
    axes = home_axes(scene.project)
    for uid, q in (values or {}).items():
        axes[uid] = tuple(q)
    scene.placement(axes)  # enforce dimensions, IDs and finite values
    return axes


def _invalid(scene, limits, q, axes, allowed_pairs):
    if check_limits(limits, q):
        return "out_of_limits"
    if scene.missing_links:
        return "missing_geometry"
    world = build_world(scene.project, scene.robot, scene.kin, q,
                        static_scene=scene, positioner_joints=axes)
    if world.diagnostics:
        return "out_of_limits"
    return "in_collision" if check_world(world, allowed_pairs) else None


def check_joint_edge(scene, q_a, q_b, axes_a, axes_b, *, max_step_deg=5., joint_limits=None,
                     allowed_pairs=None, cancel_check=None) -> bool:
    """Check a complete edge. Public callers never supply or reuse cached verdicts."""
    return _check_joint_edge(scene, q_a, q_b, axes_a, axes_b, max_step_deg=max_step_deg,
                             joint_limits=joint_limits, allowed_pairs=allowed_pairs, cancel_check=cancel_check)


def _check_joint_edge(scene, q_a, q_b, axes_a, axes_b, *, max_step_deg, joint_limits,
                      allowed_pairs, cancel_check, _poses=None):
    """Check all commands and subdivisions at <=0.5° or <=5 mm for carrier slides."""
    if not isfinite(max_step_deg) or max_step_deg <= 0:
        raise WeldError("ERR_PROGRAM", "转场采样步长必须为正")
    a, b = (tuple(joint_vector(scene.kin, q)) for q in (q_a, q_b))
    x, y = _axes(scene, axes_a), _axes(scene, axes_b)
    limits = _operating_limits(scene.kin, joint_limits)
    pairs = None if allowed_pairs is None else tuple(allowed_pairs)

    def invalid(q, axes):
        if cancel_check and cancel_check():
            return True
        if _poses is None:
            return _invalid(scene, limits, q, axes, pairs)
        key = (tuple(q), tuple(axes.items()))
        if key not in _poses:
            if len(_poses) >= 32768:
                _poses.clear()
            _poses[key] = _invalid(scene, limits, q, axes, pairs)
        return _poses[key]

    if invalid(a, x):
        return False
    # Preserve BOTH original grids, including command endpoints. During RRT,
    # probe the actual middle command first, never an off-grid interpolation.
    previous, external = a, x
    commands = motion(a, b, x, y, max_step_deg, 1., linear_axes=scene.linear_axes)
    if _poses is not None:
        commands = list(commands)
        q, axes, _ = commands[len(commands)//2]
        if invalid(q, axes) or invalid(b, y):
            return False
    for q, axes, _ in commands:
        for point, pose, _ in motion(previous, q, external, axes, EDGE_CHECK_STEP, 1.,
                                     linear_axes=scene.linear_axes):
            if invalid(point, pose):
                return False
        previous, external = q, axes
    return True


class _Cancelled(Exception):
    pass


class _Tree:
    def __init__(self, root, forward):
        self.nodes = [root]
        self.parents = [-1]
        self.forward = forward

    def branch(self, tip):
        path = []
        while tip >= 0:
            path.append(self.nodes[tip])
            tip = self.parents[tip]
        return path[::-1]

    def extend(self, target, step, edge, *, connect=False):
        # The final coordinate is monotone external-axis progress in native units.
        # Equal progress permits the arm to move while the table is stationary.
        diff = np.asarray(self.nodes)-target
        valid = diff[:, -1] <= 0 if self.forward else diff[:, -1] >= 0
        if not valid.any():
            return None
        nearest = int(np.argmin(np.where(valid, np.linalg.norm(diff, axis=1), np.inf)))
        while True:
            start = self.nodes[nearest]
            length = np.linalg.norm(target-start)
            if length == 0:
                return nearest
            reached = length <= step
            end = target if reached else start+(target-start)*(step/length)
            if not (edge(start, end) if self.forward else edge(end, start)):
                return None
            self.nodes.append(end)
            self.parents.append(nearest)
            nearest = len(self.nodes)-1
            if reached or not connect:
                return nearest


def _length(path):
    """Sum of Euclidean robot joint distances. External travel is separately synchronized."""
    return float(np.linalg.norm(np.diff(np.asarray(path)[:, :-1], axis=0), axis=1).sum())


def _prune(path, edge):
    result, start = [path[0]], 0
    while start < len(path)-1:
        for end in range(len(path)-1, start, -1):
            if edge(path[start], path[end]):
                result.append(path[end])
                start = end
                break
        else:
            return None
    return result


def _shortcuts(path, edge, rng, budget, poll):
    """Cut corners between samples on two edges, checking all changed spans."""
    length = _length(path)
    for _ in range(budget):
        poll()
        if len(path) < 3:
            break
        i, j = sorted(rng.choice(len(path)-1, size=2, replace=False))
        a = path[i]+rng.random()*(path[i+1]-path[i])
        b = path[j]+rng.random()*(path[j+1]-path[j])
        # On adjacent edges use an endpoint and a sampled point, never add nodes.
        middle = [a, b] if j-i > 1 else [a if rng.random() < .5 else b]
        candidate = [*path[:i+1], *middle, *path[j+1:]]
        distance = _length(candidate)
        if distance >= length-1e-9:
            continue
        local = [path[i], *middle, path[j+1]]
        if all(edge(u, v) for u, v in zip(local, local[1:])):
            path, length = candidate, distance
    return path


def plan_rrt_connect(scene, q_start, q_goal, axes_start, axes_goal, *, max_step_deg=5.,
                     extend_step_deg=15., max_iters=600, goal_bias=.15, shortcut_iters=60,
                     joint_limits=None, allowed_pairs=None, seed=20261223, cancel_check=None):
    """Find a route including the exact physical start/goal, without modulo aliases.

    The search state is unwrapped arm joints and one scalar external progress.
    External joints stay on their common start-to-goal line, never independently
    changing direction. No path is returned on failure or cancellation.
    """
    if (not all(isfinite(v) and v > 0 for v in (max_step_deg, extend_step_deg))
            or not 0 <= goal_bias <= 1 or any(type(n) is not int or n < 0
                                            for n in (max_iters, shortcut_iters))):
        raise WeldError("ERR_PROGRAM", "RRT 步长、目标采样概率或迭代预算无效")
    limits = _operating_limits(scene.kin, joint_limits)
    pairs = None if allowed_pairs is None else tuple(allowed_pairs)
    qs, qg = (joint_vector(scene.kin, q) for q in (q_start, q_goal))
    xs, xg = _axes(scene, axes_start), _axes(scene, axes_goal)
    travel = max((abs(a-b)/(10. if (k, i) in scene.linear_axes else 1.)
                  for k in xs for i, (a, b) in enumerate(zip(xs[k], xg[k]))), default=0.)
    start, goal = np.r_[qs, 0.], np.r_[qg, travel]
    rng = np.random.default_rng(seed)
    iteration = 0

    def poll():
        if cancel_check and cancel_check():
            raise _Cancelled

    def external(node):
        u = node[-1]/travel if travel else 0.
        return {k: blend(xs[k], xg[k], u) for k in xs}

    # Search-local caches. Coordinates are unrounded, edges directed; limits,
    # exemptions, external interpolation and geometry are fixed for one search.
    poses, edges = {}, {}

    def edge(a, b):
        poll()
        scene.ensure_current()
        key = a.tobytes(), b.tobytes()
        if key not in edges:
            edges[key] = _check_joint_edge(scene, a[:-1], b[:-1], external(a), external(b),
                                          max_step_deg=max_step_deg, joint_limits=joint_limits,
                                          allowed_pairs=pairs, cancel_check=poll, _poses=poses)
        return edges[key]

    def unpack(path):
        return tuple(tuple(node[:-1].tolist()) for node in path), tuple(external(node) for node in path)

    try:
        for which, q, axes in (("start", qs, xs), ("goal", qg, xg)):
            poll()
            problem = _invalid(scene, limits, q, axes, pairs)
            if problem:
                return RRTPlanResult(False, which+"_"+problem)
        bounds = []
        for joint, a, b in zip(limits.active, qs, qg):
            lo, hi = joint.lower, joint.upper
            if joint.kind == "continuous":
                # A single-turn window about the two endpoints, keeping both exact.
                mid = (a+b)/2
                lo = max(lo, min(a, b, mid-180.))
                hi = min(hi, max(a, b, mid+180.))
            bounds.append((lo, hi))
        lower, upper = np.array([*bounds, (0., travel)]).T
        local_lo = np.maximum(lower, np.minimum(start, goal)-3*extend_step_deg)
        local_hi = np.minimum(upper, np.maximum(start, goal)+3*extend_step_deg)
        if edge(start, goal):
            raw = [start, goal]
        else:
            left, right = _Tree(start, True), _Tree(goal, False)
            for iteration in range(1, max_iters+1):
                poll()
                if rng.random() < goal_bias:
                    target = right.nodes[0]
                elif rng.random() < .75:
                    target = rng.uniform(local_lo, local_hi)
                else:
                    target = rng.uniform(lower, upper)
                i = left.extend(target, extend_step_deg, edge)
                if i is not None:
                    j = right.extend(left.nodes[i], extend_step_deg, edge, connect=True)
                    if j is not None:
                        raw = left.branch(i)+right.branch(j)[-2::-1]
                        if not left.forward:
                            raw.reverse()
                        break
                left, right = right, left
            else:
                return RRTPlanResult(False, "max_iters_exceeded", max_iters)
        pruned = _prune(raw, edge)
        if not pruned:
            return RRTPlanResult(False, "edge_recheck_failed", iteration)
        simple = _shortcuts(pruned, edge, rng, shortcut_iters, poll)
        if (len(simple) > len(raw) or _length(simple) > _length(raw)
                or not np.array_equal(simple[0], start) or not np.array_equal(simple[-1], goal)
                or not all(edge(a, b) for a, b in zip(simple, simple[1:]))):
            return RRTPlanResult(False, "edge_recheck_failed", iteration)
        waypoints, axes = unpack(simple)
        dense, dense_axes = [waypoints[0]], [axes[0]]
        for i in range(1, len(simple)):
            for q, x, _ in motion(waypoints[i-1], waypoints[i], axes[i-1], axes[i], max_step_deg, 1.,
                                  linear_axes=scene.linear_axes):
                poll()
                dense.append(q)
                dense_axes.append(x)
        return RRTPlanResult(True, "success", iteration, *unpack(raw), *unpack(pruned),
                             waypoints, axes, tuple(dense), tuple(dense_axes), _length(raw),
                             _length(pruned), _length(simple))
    except _Cancelled:
        return RRTPlanResult(False, "cancelled", iteration)
