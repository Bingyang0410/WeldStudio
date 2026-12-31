"""Measurement -> correction -> apply -> replan sensing orchestration."""
from dataclasses import dataclass
from weldstudio.correction.apply import correction_targets
import csv
from pathlib import Path
import numpy as np

from weldstudio.core.models import WeldError
from weldstudio.correction.touch import TouchMeasurement, solve_touch_correction, simulate_touch_probe
from weldstudio.correction.apply import apply_correction
from weldstudio.correction.cloud_io import load_point_cloud
from .probe_plan import plan_weld_probe, sensing_block


@dataclass(frozen=True)
class SensingLoopResult:
    project: object
    plan: object
    detail: object | None
    measurements: tuple
    replanned: bool
    needs_recompute: bool
    diagnosis: str = ""
    solved: object = None

    @property
    def correction(self):
        return None if self.detail is None else self.detail.result


def measurements_from_points(plan, points, *, tolerance_mm=1.0):
    arr = np.asarray(points, dtype=float)
    contacts = plan.contact_points
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise WeldError("ERR_TOUCH", "测量点必须为 N×3 坐标")
    from scipy.optimize import linear_sum_assignment
    if not np.isfinite(arr).all():
        raise WeldError("ERR_SENSE", "测量点必须为有限值")
    from scipy.spatial import cKDTree
    if len(arr) > 1024:
        _, nearest = cKDTree(arr).query([p.xyz for p in contacts], k=len(contacts))
        arr = arr[np.unique(nearest)]
    costs = np.linalg.norm(arr[None, :, :]-np.asarray([p.xyz for p in contacts])[:, None, :], axis=-1)
    assignments = dict(zip(*linear_sum_assignment(costs)))
    out = []
    for i, p in enumerate(contacts):
        if i not in assignments:
            out.append(TouchMeasurement(i, False, None, "miss")); continue
        distances = np.linalg.norm(arr - np.asarray(p.xyz), axis=1)
        j = assignments[i]
        hit = bool(distances[j] <= tolerance_mm)
        out.append(TouchMeasurement(i, hit, tuple(map(float, arr[j])) if hit else None,
                                    "" if hit else "outside_tolerance"))
    return tuple(out)


def import_measurements(path, *, unit="mm"):
    suffix = Path(path).suffix.lower()
    if suffix in (".ply", ".pcd", ".xyz"):
        return load_point_cloud(path, unit=unit)
    if suffix != ".csv":
        raise WeldError("ERR_TOUCH", "测量文件仅支持 CSV、PLY、PCD 或 XYZ")
    rows = []
    try:
        with Path(path).open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.reader(stream):
                if not row or row[0].strip().startswith("#"): continue
                if not rows and [k.lower().strip() for k in row] == ["x", "y", "z"]:
                    continue
                if len(row) < 3: raise ValueError("列数不足")
                rows.append(tuple(float(row[i]) for i in range(3)))
    except (OSError, ValueError, TypeError) as exc:
        raise WeldError("ERR_TOUCH", f"测量数据导入失败，{exc}") from exc
    arr = np.asarray(rows, dtype=float)
    if len(arr) < 3 or not np.isfinite(arr).all():
        raise WeldError("ERR_TOUCH_DEGENERATE", "测量点不足或包含无效坐标")
    if unit == "m": arr *= 1000.
    elif unit != "mm": raise WeldError("ERR_TOUCH", "测量单位必须为 mm 或 m")
    return arr


def run_sensing_loop(project, weld, part, geometry, *, mode="contact", true_offset_matrix=None,
                     measurements=None, cloud=None, correction_mode="auto", plan=None,
                     replan=None, backoff_mm=15.0, travel_mm=40.0, collision_check=None,
                     noise_mm=0.0, seed=20261223):
    if plan is None:
        plan = plan_weld_probe(weld, mode=mode, backoff_mm=backoff_mm, travel_mm=travel_mm,
                               collision_check=collision_check, part=part, geometry=geometry)
    touch_plan = plan.as_touch_plan(part.id, part.matrix)
    if plan.weld_id != weld.id or weld.part_id and weld.part_id != part.id:
        raise WeldError("ERR_SENSE", "计划与工件或焊缝不匹配")
    if cloud is not None:
        measurements = measurements_from_points(plan, cloud, tolerance_mm=min(plan.backoff_mm, plan.travel_mm-plan.backoff_mm))
    if measurements is None:
        if true_offset_matrix is None:
            raise WeldError("ERR_TOUCH", "缺少触测测量或仿真偏移")
        measurements = simulate_touch_probe(part, geometry, true_offset_matrix, touch_plan,
                                            noise_mm=noise_mm, seed=seed)
    detail = solve_touch_correction(touch_plan, tuple(measurements), mode=correction_mode)
    if not detail.converged:
        raise WeldError("ERR_TOUCH_DEGENERATE", "寻位解算未收敛")
    from copy import deepcopy
    candidate = deepcopy(project)
    target = next((w for w in candidate.welds if w.id == weld.id), None)
    if target != weld or part not in project.parts:
        raise WeldError("ERR_SENSE", "测量目标已变化，请重新生成计划")
    if not target.sensing or not target.sensing.get("enabled", True):
        target.sensing = sensing_block(plan)
    corrected = apply_correction(candidate, detail.result, weld_ids=[weld.id], part_ids=[part.id])
    selected, _ = correction_targets(project, [weld.id], [part.id])
    if any(w.needs_recompute for w in project.welds if w.id in selected):
        raise WeldError("ERR_STALE_WELD", "原工程焊缝已失效，请先重新识缝")
    affected = [w for w in corrected.welds if w.id in selected]
    for item in affected:
        item.needs_recompute = True
    solved = None
    if replan:
        from weldstudio.trajectory.plan import SolvedTrajectory
        from weldstudio.export.ir import build_ir
        # Only the isolated, rigidly transformed candidate may enter F8.
        for item in affected:
            item.needs_recompute = False
        solved = replan(corrected)
        if not isinstance(solved, SolvedTrajectory):
            raise WeldError("ERR_SENSE", "缺少完整的重规划结果")
        planned = {s.weld_id for s in solved.program.segments if s.phase == "weld"}
        if any(w.enabled and w.id not in planned for w in affected):
            raise WeldError("ERR_SENSE", "未复验所有受影响焊缝")
        build_ir(corrected, solved, weave_strategy=solved.weave_strategy)
    return SensingLoopResult(corrected, plan, detail, tuple(measurements), solved is not None,
                             any(w.needs_recompute for w in corrected.welds),
                             f"触测拟合 RMS {detail.rms_mm:.4g} mm", solved)
