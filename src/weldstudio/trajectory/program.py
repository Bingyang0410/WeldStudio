"""Generate persistent intent. The project owns the only Program schema."""
from dataclasses import asdict, replace
from math import isfinite

import numpy as np

from weldstudio.core.models import PassSpec, Program, ProgramSegment, WeldError, uid, unit
from weldstudio.core.schema import validate_pass
from weldstudio.robot.platforms import is_platform, is_standard_support


def process_for(project, weld):
    name = weld.settings["weld_process"]
    for setting in project.settings:
        if setting.kind == "weld_process" and setting.name == name:
            return setting
    raise WeldError("ERR_REFERENCE", f"缺少焊接工艺 {name}")


def weld_runs(project, welds):
    """Yield (original seam index, original seam, optional pass index, spec)."""
    for i, weld in enumerate(welds):
        if weld.needs_recompute:
            raise WeldError("ERR_STALE_WELD", f"{weld.name} 须重新识缝")
        passes = process_for(project, weld).passes
        if not passes:
            yield i, weld, None, None
        for j, spec in enumerate(passes):
            if not isinstance(spec, PassSpec):
                raise WeldError("ERR_SCHEMA", "道次规格无效")
            validate_pass(asdict(spec), weld.work_angle_deg, weld.travel_angle_deg)
            yield i, weld, j, spec


def pass_weld(weld, spec):
    """Offset the root in its local tangent/bisector frame before tilting the torch."""
    if spec is None:
        return weld
    points = []
    for point in weld.points:
        tangent = np.array(unit(point.direction))
        approach = np.array(point.approach_dir or weld.approach_dir)
        normal = np.array(unit(approach - tangent*(tangent @ approach)))
        lateral = np.cross(tangent, normal)
        offset = spec.height_offset_mm*normal + spec.lateral_offset_mm*lateral
        points.append(replace(point, xyz=tuple((point.xyz+offset).tolist())))
    return replace(weld, points=points, work_angle_deg=weld.work_angle_deg+spec.work_angle_delta_deg,
                   travel_angle_deg=weld.travel_angle_deg+spec.travel_angle_delta_deg)


def make_program(project, robot_model, welds, *, approach_mm=30., weld_speed_mm_s=None,
                 home_joints=None, return_home=False):
    disabled = {w.id for w in project.welds if not w.enabled}
    welds = [w for w in welds if w.enabled and w.id not in disabled]
    if not welds:
        raise WeldError("ERR_PROGRAM", "请先启用至少一条焊缝")
    home = tuple(robot_model.joint_zeros if home_joints is None else home_joints)
    if not home or not isfinite(approach_mm) or approach_mm < 0:
        raise WeldError("ERR_PROGRAM", "需要 Home 关节向量与有效进退距离")
    speeds = {s.name: s.speed_mm_s for s in project.settings if s.kind == "weld_process"}
    segments = [ProgramSegment("home", joint_mode="explicit", joints=home)]
    for _, weld, index, spec in weld_runs(project, welds):
        process = weld.settings["weld_process"]
        speed = speeds.get(process) if weld_speed_mm_s is None else weld_speed_mm_s
        if spec and spec.speed_mm_s is not None:
            speed = spec.speed_mm_s
        if speed is None or not isfinite(speed) or speed <= 0:
            raise WeldError("ERR_PROGRAM", f"{weld.name} 焊速无效")
        for phase in ("transition", "approach", "weld", "retract"):
            segments.append(ProgramSegment(
                phase, weld.id, approach_mm=approach_mm,
                speed_mm_s=speed if phase == "weld" else 100.,
                process=process if phase == "weld" else None, pass_index=index))
    if return_home:
        segments.append(ProgramSegment("park", joint_mode="explicit", joints=home))
    return Program(robot_model.id, segments, home)


def expand_legacy_program(program, runs, weld_count):
    """Apply newly bound passes to an existing unindexed program, without editing it."""
    segments = program.segments
    if (not any(spec for _, _, _, spec in runs)
            or any(segment.pass_index is not None for segment in segments)):
        return program
    park = bool(segments and segments[-1].phase == "park")
    if len(segments) != 1+4*weld_count+park:
        raise WeldError("ERR_PROGRAM", "原程序与焊缝数量不符")
    expanded = [segments[0]]
    for source, weld, index, spec in runs:
        for segment in segments[1+4*source:5+4*source]:
            if spec is None:
                expanded.append(segment)
                continue
            speed, process = segment.speed_mm_s, segment.process
            if segment.phase == "weld":
                process = process or weld.settings["weld_process"]
                if spec.speed_mm_s is not None:
                    speed = spec.speed_mm_s
            expanded.append(replace(segment, pass_index=index, process=process, speed_mm_s=speed,
                                    id=uid() if index else segment.id))
    if park:
        expanded.append(segments[-1])
    return replace(program, segments=expanded)


def cell_mounts(project):
    """In a single-table cell the clamped assembly rides on that table.

    Unattached obstacles remain fixed. More complex cells pass explicit mounts.
    """
    tables = [p for p in project.positioners if p.carries_robot is None]
    if len(tables) != 1:
        return {}
    uid = tables[0].id
    # Floor-mounted supports never ride on a rotary axis. Only an explicit
    # workholding fixture can carry a workpiece on the positioner.
    return {key: uid for f in project.fixtures if f.holds and not is_platform(f) and not is_standard_support(f)
            for key in (f.id, *f.holds)}


def home_axes(project):
    return {p.id: tuple(a.home for a in p.axes) for p in project.positioners}
