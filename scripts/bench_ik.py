"""Run the serial CPU IK benchmark. Excludes URDF loading, collisions and GUI."""
import json
from pathlib import Path
from time import perf_counter_ns
import sys

import ikpy
import numpy as np
import scipy

from weldstudio.core.models import PE_IK_NO_CONVERGE
from weldstudio.robot.examples import demo_chain, proxy_chain
from weldstudio.robot.kinematics import (
    DEFAULT_BUDGET, ORIENTATION_RAD, POSITION_MM, default_seeds, fk, ik_all, solve_ik,
)

DEST = Path(__file__).resolve().parents[1]/"outputs"/"mvp2_verification"/"bench_ik.json"
START_DEG = [15., -55., 90., 20., -40., 15.]
SEED = 20261223


def round_trips(kin):
    rng = np.random.default_rng(SEED)
    truth = rng.uniform(-2., 2., (200, 6))
    perturbed = truth + rng.normal(0., .08, truth.shape)
    targets = [fk(kin, np.rad2deg(row)) for row in truth]
    stats = {}
    for name, initials in (("perturbed", perturbed), ("zero", np.zeros_like(truth))):
        runs = [ik_all(kin, target, [guess])[0]
                for target, guess in zip(targets, np.rad2deg(initials))]
        valid = [s for s in runs if s.converged]
        stats[name] = {
            "targets": len(targets), "passed": len(valid),
            "failed_indices": [i for i, s in enumerate(runs) if not s.converged],
            "no_converge": sum(s.code == PE_IK_NO_CONVERGE for s in runs),
            "max_pass_error_mm": max((s.residual_mm for s in valid), default=None),
            "max_pass_angle_rad": max((s.orientation_error_rad for s in valid), default=None),
        }
    return stats


def scan(kin, targets, multi):
    q = START_DEG
    seeds = default_seeds(kin)
    elapsed_ms, errors, calls = [], [], []
    t0 = perf_counter_ns()
    for i, target in enumerate(targets):
        start = perf_counter_ns()
        if multi:
            result = solve_ik(kin, target, [q, *seeds], retry=False)
        else:
            result = solve_ik(kin, target, prev_q=q, retry=False)
        elapsed_ms.append((perf_counter_ns()-start)/1e6)
        if result.solution is None or result.attempts != (5 if multi else 1):
            raise RuntimeError(f"{kin.model.name} station {i}: {result}")
        sol = result.solution
        calls.append(result.attempts)
        errors.append([sol.residual_mm, sol.orientation_error_rad])
        q = sol.q_deg
    wall_s = (perf_counter_ns()-t0)/1e9
    return dict(stations=len(targets), solver_calls=sum(calls), total_s=wall_s,
                median_ms=float(np.median(elapsed_ms)), p95_ms=float(np.percentile(elapsed_ms, 95)),
                max_residual_mm=max(x[0] for x in errors),
                max_orientation_error_rad=max(x[1] for x in errors))


def benchmark(kin):
    targets = np.repeat(fk(kin, START_DEG)[None], 300, axis=0)
    targets[:, 1, 3] += np.linspace(0., 120., len(targets))
    for target in targets[:8]:
        solve_ik(kin, target, prev_q=START_DEG)
    return dict(start_flange_mm=targets[0, :3, 3].tolist(),
                warm_single=scan(kin, targets, False),
                previous_plus_four=scan(kin, targets, True))


def main():
    proxy, demo = proxy_chain(), demo_chain()
    report = {
        "versions": {"python": sys.version.split()[0], "ikpy": ikpy.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__},
        "conditions": dict(optimizer_budget=DEFAULT_BUDGET, orientation_mode="all", backend="numpy",
                           target_seed=SEED, position_mm=POSITION_MM, orientation_rad=ORIENTATION_RAD,
                           start_deg=START_DEG, displacement_mm=[0., 120., 0.], warmup=8,
                           includes="IK, independent FK, selection. No mesh checks or rendering."),
        "proxy_round_trips": round_trips(proxy),
        "proxy_6r": benchmark(proxy),
        "weld6_demo": benchmark(demo),
    }
    DEST.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(report, indent=2, allow_nan=False)
    DEST.write_text(raw+"\n", encoding="utf-8")
    print(raw)
    print(DEST)
    if any(report[k]["warm_single"]["median_ms"] >= 5 for k in ("proxy_6r", "weld6_demo")):
        raise SystemExit("Warm single seed median target missed")


if __name__ == "__main__":
    main()
