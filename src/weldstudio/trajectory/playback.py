"""Evaluate scanned joint trajectories without repeating IK or collision checks."""
from bisect import bisect_left
from dataclasses import dataclass
from math import isfinite

import numpy as np

from weldstudio.robot.kinematics import link_transforms
from .plan import SolvedFrame, SolvedTrajectory, _blend


@dataclass(frozen=True)
class PlaybackFrame(SolvedFrame):
    index: int
    link_matrices: dict[str, np.ndarray]


def evaluate_timeline(solved: SolvedTrajectory, t_s: float) -> PlaybackFrame:
    """Use the inbound segment and both bounding samples' warnings between stations."""
    if not isfinite(t_s):
        raise ValueError("无效时间")
    t = max(0., min(t_s, solved.duration_s))
    i = bisect_left(solved.frames, t, key=lambda f: f.t_s)
    b = solved.frames[i]
    q, axes, status, events = b.joints_deg, b.positioner_joints, b.status, b.diagnostics
    if t < b.t_s:
        a = solved.frames[i-1]
        u = (t-a.t_s)/(b.t_s-a.t_s)
        # Identical endpoints must stay bit-exact through a hold, including the rail.
        axes = {k: v if a.positioner_joints[k] == v else _blend(a.positioner_joints[k], v, u)
                for k, v in axes.items()}
        if q != a.joints_deg:
            q = None if q is None or a.joints_deg is None else _blend(a.joints_deg, q, u)
        events = (*a.diagnostics, *events)
        priority = ("CLEAR", "WARNING", "COLLISION", "NOT_CHECKED")
        status = max((a.status, b.status), key=priority.index)
    links = {}
    if q is None:
        # Only the target is known. A viewer must not display an invented robot pose.
        tcp, status = b.tcp_matrix, "NOT_CHECKED"
    else:
        base = solved.base_at(axes)
        links = {k: base @ v for k, v in link_transforms(solved.kin, q).items()}
        tcp = links["tool_flange"] @ solved.flange_tcp
    return PlaybackFrame(t, b.segment_index, b.phase, b.weld_id, q, axes, tcp,
                         events, status, i, links)
