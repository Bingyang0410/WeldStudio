"""Offline HECZ motion previews. No collision clearance or executable weld program."""
from math import ceil

import numpy as np

from weldstudio.core.models import (
    CollisionReport, CollisionSample, Diagnostic, PE_IK_NO_CONVERGE, PE_NOT_CHECKED,
    Program, ProgramSegment, WeldError,
)
from weldstudio.robot.kinematics import (
    ORIENTATION_RAD, POSITION_MM, fk, joint_vector, residuals, solve_ik,
)
from .interpolation import blend
from .plan import SolvedFrame, SolvedTrajectory


def _teach(kin, target, guess, movable):
    # Use a nearby, deliberately perturbed seed. Check the pose again after
    # holding any joints with a zero velocity rating at their starting value.
    seed = [np.clip(v + (2 if i % 2 else -2), j.lower, j.upper) if movable[i] else v
            for i, (v, j) in enumerate(zip(guess, kin.active))]
    solution = solve_ik(kin, target, seeds_deg=[seed], retry=False).solution
    if solution is not None:
        q = np.where(movable, solution.q_deg, guess)
        mm, rad = residuals(fk(kin, q), target)
        if mm <= POSITION_MM and rad <= ORIENTATION_RAD:
            return q
    raise WeldError(PE_IK_NO_CONVERGE, "示教点未通过逆解复核，请使用关节演示")


def generate_demo(kin, info, base, start, mode="joint") -> SolvedTrajectory:
    """Start and finish at the selected pose. IK solves reachable flange poses in CAD space."""
    if mode not in ("joint", "ik"):
        raise ValueError("演示模式应为 joint 或 ik")
    base = np.asarray(base, dtype=float).reshape(4, 4)
    lo, hi, speed = np.array([(j.lower, j.upper, j.max_velocity) for j in info.active]).T
    q0 = np.clip(joint_vector(kin, start), lo, hi)
    movable = speed > 0
    if not movable.any():
        raise WeldError("ERR_JOINT_VECTOR", "没有可运动的关节")
    center = np.where(movable, info.reset_joints, q0)

    def posture(pattern):
        delta = np.resize(np.array(pattern, dtype=float), kin.dof)
        delta = np.sign(delta)*np.minimum(abs(delta), .23*(hi-lo))
        return np.clip(center + delta*movable, lo, hi)

    sweep = [posture(pattern) for pattern in (
        (-32, 12, 16, 22, 25, 38), (-8, 26, -31, -12, 22, -17),
        (32, 10, -32, -36, -24, -40), (25, -14, 28, 26, -32, 36))]
    if mode == "ik":
        # Teach four Cartesian targets at a common orientation. A reduced
        # chain may not span this plane. In that case use known reachable
        # targets, still solved and audited by the same inverse solver.
        seed = posture((0, 18, -17, -6, 27, 12))
        targets = []
        if movable.sum() >= 6:
            for offset in ((-.9, -2.1, -1.6), (-.2, -1.6, .45), (.1, 1.75, .45), (-.7, 2, -1.85)):
                target = fk(kin, seed)
                target[:3, 3] += np.array(offset)*kin.reach_mm*.127
                targets.append(target)
        try:
            taught = [_teach(kin, t, seed, movable) for t in targets]
        except WeldError as exc:
            if exc.code != PE_IK_NO_CONVERGE:
                raise
            taught = []
        sweep = taught or [_teach(kin, fk(kin, q), q, movable) for q in sweep]
    keys = [q0, *sweep, q0]

    segments, frames, samples = [], [], []
    diagnostics = (Diagnostic(PE_NOT_CHECKED, {"reason": "kinematic_preview"}),)

    def append(t, q):
        q = tuple(q)
        tcp = base @ fk(kin, q) @ info.tool_frame
        frames.append(SolvedFrame(t, len(segments)-1, segments[-1].phase, None, q, {},
                                  tcp, diagnostics, "NOT_CHECKED"))
        samples.append(CollisionSample(len(samples), tuple(tcp[:3, 3]), float("inf"),
                                       tuple(tcp.flat), (), q, diagnostics))

    segments.append(ProgramSegment("home", joint_mode="explicit", joints=tuple(q0)))
    append(0., q0)
    for i, (a, b) in enumerate(zip(keys, keys[1:]), 1):
        phase = "park" if i == len(keys)-1 else "transition"
        segments.append(ProgramSegment(phase, joint_mode="explicit", joints=tuple(b)))
        # The peak slope of 3u² - 2u³ is 1.5. Linear playback of sampled
        # stations cannot exceed this bound, even during timeline scrubbing.
        duration = max(1.65, float(1.5*np.max(abs(b-a)[movable]/speed[movable])))
        if not np.isfinite(duration) or duration > 600:
            raise WeldError("ERR_JOINT_VECTOR", "关节速度过低，演示时长超限")
        n = min(600, ceil(30*duration))
        t0 = frames[-1].t_s
        for k in range(1, n+1):
            u = k/n
            q = blend(a, b, u*u*(3-2*u))
            append(t0+duration*u, np.where(a == b, a, np.clip(q, lo, hi)))
    program = Program(kin.model.id, segments, tuple(q0))
    return SolvedTrajectory(program, tuple(frames), CollisionReport("", samples), kin, base,
                            info.tool_frame, False, (), ())
