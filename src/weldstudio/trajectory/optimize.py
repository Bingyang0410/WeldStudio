"""Bounded, deterministic torch search. No project edits or UI dependency."""
from dataclasses import dataclass, replace
from itertools import product
from math import hypot, isfinite

import numpy as np

from weldstudio.collision.scene import StaticScene, _operating_limits
from weldstudio.core.models import (
    PE_JOINT_FLIP, PE_JOINT_WRAP, PE_SINGULARITY, WeldError,
)
from weldstudio.robot.limits import manipulability_ratio
from .plan import plan_program
from .program import cell_mounts

WARNINGS = frozenset((PE_JOINT_FLIP, PE_JOINT_WRAP, PE_SINGULARITY))


@dataclass(frozen=True)
class AngleCandidate:
    work_angle_deg: float
    travel_angle_deg: float
    status: str
    code_counts: dict[str, int]
    min_manipulability: float
    min_joint_margin: float
    max_joint_delta_deg: float
    score: float
    stations: int

    @property
    def rank(self):
        # Unknown diagnostics fail closed. Smoothness can never buy off a hard error.
        hard = sum(n for code, n in self.code_counts.items() if code not in WARNINGS)
        warnings = sum(n for code, n in self.code_counts.items() if code in WARNINGS)
        return hard, warnings, -self.score


@dataclass(frozen=True)
class AngleOptimizationResult:
    feasible: bool
    reason: str
    work_angle_deg: float | None
    travel_angle_deg: float | None
    min_manipulability: float
    min_joint_margin: float
    code_counts: dict[str, int]
    candidates: tuple[AngleCandidate, ...]

    @property
    def evaluations(self):
        return len(self.candidates)

    @property
    def cancelled(self):
        return self.reason == "cancelled"


def _quality(kin, limits, frames, nominal_distance):
    # Only compare metrics for fully solved candidates. Margins are fractions
    # of bounded joint span. Unbounded continuous joints have no finite stop.
    if not frames or any(f.joints_deg is None for f in frames):
        return 0., 0., 0., 0.
    q = np.array([f.joints_deg for f in frames])
    ratio = min(manipulability_ratio(kin, row) for row in q)
    margin = .5
    for i, j in enumerate(limits.active):
        span = j.upper-j.lower
        if isfinite(span):
            remaining = min(float(q[:, i].min())-j.lower, j.upper-float(q[:, i].max()))
            margin = min(margin, remaining/span if span else 0.)
    delta = float(np.max(abs(np.diff(q, axis=0)))) if len(q) > 1 else 0.
    score = ratio+.08*margin-.002*(delta/30.)-.003*nominal_distance
    return ratio, margin, delta, score


def optimize_torch_angles(project, robot_model, kin, weld, *, work_angle_range=(25., 80.),
                          travel_angle_range=(-25., 25.), positioner_joints=None, joint_limits=None,
                          static_scene=None, mounts=None, approach_mm=30., step_mm=10., seed=20261223,
                          cancel_check=None, max_evaluations=20, progress_cb=None) -> AngleOptimizationResult:
    """Rank all stations, including approach, weld, retract and nominal transfer.

    Evaluate the clipped nominal and a 5-by-3 grid, then refine locally. Each
    candidate uses the same single static index snapshot. RRT is reserved for
    final program planning, not repeated for every angle pair. An unsuccessful
    finite search is not a proof of infeasibility between sampled angles.
    """
    bounds = np.asarray([work_angle_range, travel_angle_range], dtype=float)
    if (bounds.shape != (2, 2) or not np.isfinite(bounds).all() or
            np.any(bounds[:, 1] < bounds[:, 0]) or bounds[0, 0] < 0 or bounds[0, 1] > 90 or
            bounds[1, 0] < -85 or bounds[1, 1] > 85 or not isfinite(step_mm) or step_mm <= 0
            or type(max_evaluations) is not int or max_evaluations < 1):
        raise WeldError("ERR_PROGRAM", "姿态边界、采样间距或评估预算无效")
    limits = _operating_limits(kin, joint_limits)
    records, seen = [], set()

    def cancelled(counts=None):
        return AngleOptimizationResult(False, "cancelled", None, None, 0., 0.,
                                       counts or {}, tuple(records))

    if cancel_check and cancel_check():
        return cancelled()
    scene = static_scene if static_scene is not None else StaticScene(
        project, robot_model, kin, mounts=cell_mounts(project) if mounts is None else mounts)
    nominal = (weld.work_angle_deg, weld.travel_angle_deg)
    lo, hi = bounds.T
    center = np.clip(nominal, lo, hi)
    span = np.maximum(hi-lo, 1.)
    rng = np.random.default_rng(seed)
    work, travel = (np.linspace(*b, n) for b, n in zip(bounds, (5, 3)))
    # Sample across the work-angle span before testing the outer travel angles.
    queue = [center, *((a, center[1]) for a in work), *product(work, travel)]
    step = (hi-lo)/[8., 4.]
    while len(records) < max_evaluations:
        if cancel_check and cancel_check():
            return cancelled()
        if not queue:
            if np.max(step) < .05:
                break
            best = min(records, key=lambda item: item.rank)
            origin = (best.work_angle_deg, best.travel_angle_deg)
            offsets = [(a, b) for a, b in product((-1, 0, 1), repeat=2) if a or b]
            rng.shuffle(offsets)
            queue.extend(origin+step*offset for offset in offsets)
            step = step/2
        angles = tuple(np.clip(queue.pop(0), lo, hi).tolist())
        if angles in seen:
            continue
        seen.add(angles)
        candidate = replace(weld, work_angle_deg=angles[0], travel_angle_deg=angles[1])
        solved = plan_program(project, robot_model, kin, [candidate], approach_mm=approach_mm,
                              positioner_joints=positioner_joints, joint_limits=joint_limits,
                              static_scene=scene, mounts=mounts, step_mm=step_mm, use_rrt=False,
                              cancel_check=cancel_check)
        if solved.cancelled or (cancel_check and cancel_check()):
            return cancelled(solved.report.code_counts)
        distance = hypot(*((np.array(angles)-nominal)/span))
        quality = _quality(kin, limits, solved.frames, distance)
        records.append(AngleCandidate(*angles, solved.status, solved.report.code_counts,
                                      *quality, len(solved.frames)))
        if progress_cb:
            progress_cb(len(records), max_evaluations)
    best = min(records, key=lambda item: item.rank)
    feasible = best.rank[0] == 0 and best.status in ("CLEAR", "WARNING")
    return AngleOptimizationResult(feasible, "success" if feasible else "no_feasible_candidate",
                                   best.work_angle_deg, best.travel_angle_deg, best.min_manipulability,
                                   best.min_joint_margin, best.code_counts, tuple(records))
