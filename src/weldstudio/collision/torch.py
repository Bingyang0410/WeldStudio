"""Local +Z points from the TCP towards the torch handle."""
from math import sin, cos, radians, ceil

import numpy as np
import trimesh

from weldstudio.core.models import WeldError, unit
from weldstudio.core.schema import check_matrix


def envelopes(cell):
    z = cell.stickout_clearance_mm
    length, radius = cell.length_mm, cell.nozzle_radius_mm
    nozzle = trimesh.creation.revolve(
        [[0, z], [radius*.8, z], [radius, z+.08*length], [radius, z+.24*length],
         [0, z+.24*length]], sections=24)
    bend = np.array([.09*length, 0., z+.54*length])
    neck = trimesh.creation.cylinder(radius*.78, segment=[[0., 0., z+.22*length], bend], sections=24)
    handle = trimesh.creation.cylinder(cell.body_radius_mm, sections=24,
                                       segment=[bend-[0., 0., .02*length], bend+[0., 0., .46*length]])
    return {"喷嘴": nozzle, "鹅颈": neck, "枪体": handle}


def work_frame(project, weld):
    for part in project.parts:
        if part.id == weld.part_id:
            return np.reshape(part.matrix, (4, 4))[:3, :3]
    return np.eye(3)


def pose(cell, weld, position, tangent, frame=None, approach=None):
    check_matrix(cell.tcp_matrix)
    frame = np.eye(3) if frame is None else frame
    t = frame.T @ unit(tangent)
    a = frame.T @ (weld.approach_dir if approach is None else approach)
    if abs(a @ t) > .999999:
        a = np.eye(3)[np.argmin(abs(t))]
    normal = np.array(unit(a - t*(a @ t)))
    lateral = np.cross(t, normal)
    # Choose the positive work-angle side in the part's own coordinates.
    if approach is None and next(c for c in lateral[::-1] if abs(c) > 1e-8) < 0:
        lateral *= -1
    tilt, lead = radians(weld.work_angle_deg-45), radians(weld.travel_angle_deg)
    up = normal*cos(tilt) + lateral*sin(tilt)
    z = up*cos(lead) - t*sin(lead)
    x = t*cos(lead) + up*sin(lead)
    matrix = np.eye(4)
    matrix[:3, :3] = frame @ np.column_stack([x, np.cross(z, x), z])
    matrix[:3, 3] = position
    return matrix @ np.reshape(cell.tcp_matrix, (4, 4))


def stations(weld, step_mm):
    for s, p, tangent, _ in oriented_stations(weld, step_mm):
        yield s, p, tangent


def oriented_stations(weld, step_mm):
    if weld.needs_recompute:
        raise WeldError("ERR_STALE_WELD", f"{weld.name} 关联部件已移动，须重新识缝")
    if not 0 < step_mm < float("inf"):
        raise ValueError("步长应为正值")
    offset = 0.
    step = min(step_mm, weld.length/4)
    for start, end in zip(weld.points, weld.points[1:]):
        vec = np.subtract(end.xyz, start.xyz)
        length = np.linalg.norm(vec)
        if length < 1e-8:
            raise WeldError("ERR_POINTS", "零长焊段")
        count = ceil(length/step)
        # Sample both orientations at a polyline corner.
        for j in range(count+1):
            p = np.array(start.xyz) + vec*(j/count)
            tangent, approach = unit(vec), None
            if start.approach_dir is not None:
                if j == 0 and offset > 0:
                    continue
                t = j/count
                tangent = unit((1-t)*np.array(start.direction)+t*np.array(end.direction))
                approach = unit((1-t)*np.array(start.approach_dir)+t*np.array(end.approach_dir))
            yield float(offset + length*j/count), tuple(p.tolist()), tangent, approach
        offset += length
