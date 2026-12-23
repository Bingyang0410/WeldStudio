"""Generate persistent intent. The project owns the only Program schema."""
from math import isfinite

from weldstudio.core.models import Program, ProgramSegment, WeldError


def make_program(project, robot_model, welds, *, approach_mm=30., weld_speed_mm_s=None,
                 home_joints=None, return_home=False):
    home = tuple(robot_model.joint_zeros if home_joints is None else home_joints)
    if not home or not isfinite(approach_mm) or approach_mm < 0:
        raise WeldError("ERR_PROGRAM", "需要 Home 关节向量与有效进退距离")
    speeds = {s.name: s.speed_mm_s for s in project.settings if s.kind == "weld_process"}
    segments = [ProgramSegment("home", joint_mode="explicit", joints=home)]
    for weld in welds:
        process = weld.settings["weld_process"]
        speed = speeds.get(process) if weld_speed_mm_s is None else weld_speed_mm_s
        if speed is None or not isfinite(speed) or speed <= 0:
            raise WeldError("ERR_PROGRAM", f"{weld.name} 焊速无效")
        for phase in ("transition", "approach", "weld", "retract"):
            segments.append(ProgramSegment(
                phase, weld.id, approach_mm=approach_mm,
                speed_mm_s=speed if phase == "weld" else 100.,
                process=process if phase == "weld" else None))
    if len(segments) == 1:
        raise WeldError("ERR_PROGRAM", "请先选择焊缝")
    if return_home:
        segments.append(ProgramSegment("park", joint_mode="explicit", joints=home))
    return Program(robot_model.id, segments, home)


def cell_mounts(project):
    """In a single-table cell the clamped assembly rides on that table.

    Unattached obstacles remain fixed. More complex cells pass explicit mounts.
    """
    if len(project.positioners) != 1:
        return {}
    uid = project.positioners[0].id
    return {key: uid for f in project.fixtures if f.holds for key in (f.id, *f.holds)}


def home_axes(project):
    return {p.id: tuple(a.home for a in p.axes) for p in project.positioners}
