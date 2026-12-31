from dataclasses import dataclass

import numpy as np

from weldstudio.core.models import Vec, WeldSeam, WeldPoint, WeldError, unit
from weldstudio.core.schema import check_matrix


def from_polyline(name, coords, approach=None, angle=90., part_id=None, cell=None):
    coords = np.asarray(coords, dtype=float)
    if len(coords) < 2:
        raise WeldError("ERR_POINTS", "至少需要两个点")
    tangents = [unit(v) for v in np.diff(coords, axis=0)]
    points = [WeldPoint(tuple(map(float, x)), t, angle)
              for x, t in zip(coords, [*tangents, tangents[-1]])]
    if approach is None:
        approach = (0, 0, 1) if abs(tangents[0][2]) < .98 else (0, 1, 0)
    weld = WeldSeam(name, points, unit(approach), part_id=part_id)
    if cell:
        weld.work_angle_deg, weld.travel_angle_deg = cell.work_angle_deg, cell.travel_angle_deg
    return weld


def from_edge(part, geometry, edge_id, name, cell=None):
    edge = geometry.edges[edge_id]
    if edge.straight and geometry.solids:
        # A plate's bottom edge alone has a downward normal. At a joint use both
        # exposed parent faces so a manually selected root has the same pose as detection.
        from .detector import detect_fillets
        for candidate in detect_fillets(geometry, cell=cell):
            root = np.array([p.xyz for p in candidate.points])
            if (np.allclose(edge.points, root, atol=1e-6, rtol=0)
                    or np.allclose(edge.points, root[::-1], atol=1e-6, rtol=0)):
                candidate.name = name
                candidate.part_id = part.id
                candidate.part_ids = (part.id,)
                transform_weld(candidate, part.matrix)
                return candidate
    normals = [f.normal for f in geometry.faces.values()
               if edge_id in f.edge_ids and f.normal is not None]
    axis = np.sum(normals, axis=0) if normals else None
    if axis is not None and np.linalg.norm(axis) < 1e-8:
        axis = None
    weld = from_polyline(name, edge.points, axis, part_id=part.id, cell=cell)
    transform_weld(weld, part.matrix)
    return weld


def transform_weld(weld, matrix):
    check_matrix(matrix)
    m = np.asarray(matrix).reshape(4, 4)
    for p in weld.points:
        p.xyz = tuple(map(float, m[:3, :3] @ p.xyz + m[:3, 3]))
        p.direction = unit(m[:3, :3] @ p.direction)
        if p.approach_dir is not None:
            p.approach_dir = unit(m[:3, :3] @ p.approach_dir)
    weld.approach_dir = unit(m[:3, :3] @ weld.approach_dir)
    for point in (weld.sensing or {}).get("points", ()):
        point["xyz"] = tuple(map(float, m[:3, :3] @ point["xyz"]+m[:3, 3]))
        point["normal"] = unit(m[:3, :3] @ point["normal"])


def affected_welds(project, previous_matrices):
    """Mark multi-part roots for re-detection after a change in relative placement.

    Call once per update with a before-move snapshot. Omitted parts are stationary.
    When all dependencies move together the seam follows their common transform.
    """
    deltas = {}
    for part in project.parts:
        previous = previous_matrices.get(part.id, part.matrix)
        deltas[part.id] = np.reshape(part.matrix, (4, 4)) @ np.linalg.inv(np.reshape(previous, (4, 4)))
    affected = []
    for weld in project.welds:
        if len(weld.part_ids) < 2:
            continue
        changes = [deltas.get(pid) for pid in weld.part_ids]
        if any(d is None or changes[0] is None or not np.allclose(d, changes[0], rtol=0, atol=1e-8)
               for d in changes):
            weld.needs_recompute = True
            affected.append(weld.id)
        elif not weld.needs_recompute and not np.allclose(changes[0], np.eye(4), rtol=0, atol=1e-8):
            transform_weld(weld, tuple(changes[0].ravel().tolist()))
    return tuple(affected)


def move_part(project, part, matrix):
    check_matrix(matrix)
    delta = np.reshape(matrix, (4, 4)) @ np.linalg.inv(np.reshape(part.matrix, (4, 4)))
    for weld in project.welds:
        if weld.part_id == part.id and len(weld.part_ids) <= 1:
            transform_weld(weld, tuple(delta.ravel().tolist()))
    previous = {part.id: part.matrix}
    part.matrix = tuple(map(float, matrix))
    return affected_welds(project, previous)


@dataclass(frozen=True)
class GroundingResult:
    shift_mm: Vec
    before_bounds: tuple[Vec, Vec]
    after_bounds: tuple[Vec, Vec]
    part_ids: tuple[str, ...]
    affected_weld_ids: tuple[str, ...]


def target_bounds(project, geometries, parts=None):
    """Validate membership before computing the combined world bounds."""
    targets = [p for p in project.parts if p.visible] if parts is None else list(parts)
    if not targets:
        raise WeldError("ERR_REFERENCE", "没有可落台的部件，请显示或选择工件")
    members = {id(p) for p in project.parts}
    if any(id(p) not in members for p in targets):
        raise WeldError("ERR_REFERENCE", "落台部件不属于当前工程")
    ids = tuple(p.id for p in targets)
    moved = set(ids)
    if len(moved) != len(ids):
        raise WeldError("ERR_REFERENCE", "请勿重复选择同一部件")

    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for part in targets:
        geometry = geometries.get(part.id)
        if geometry is None:
            raise WeldError("ERR_REFERENCE", f"{part.name} 缺少几何数据")
        mesh = geometry.world_mesh(part)
        box = mesh.bounds
        if (mesh.is_empty or box is None or np.shape(box) != (2, 3)
                or not np.isfinite(box).all() or not np.isfinite(mesh.vertices).all()):
            raise WeldError("ERR_GEOMETRY", f"{part.name} 网格为空或坐标无效，无法落台")
        lo, hi = np.minimum(lo, box[0]), np.maximum(hi, box[1])
    return targets, lo, hi


def transform_parts(project, targets, transform, before_bounds, after_bounds):
    """Apply one world-space rigid motion to all targets and dependent seams."""
    matrix = tuple(transform.ravel().tolist())
    check_matrix(matrix)
    ids = tuple(p.id for p in targets)
    moved = set(ids)

    # Compare all dependent parts against the same snapshot, never an intermediate pose.
    previous = {p.id: p.matrix for p in project.parts}
    for part in targets:
        pose = transform @ np.reshape(previous[part.id], (4, 4))
        part.matrix = tuple(pose.ravel().tolist())
    for weld in project.welds:
        if len(weld.part_ids) <= 1 and weld.part_id in moved:
            transform_weld(weld, matrix)
    affected = affected_welds(project, previous)
    before = tuple(tuple(v.tolist()) for v in before_bounds)
    after = tuple(tuple(v.tolist()) for v in after_bounds)
    shift = np.mean(np.subtract(after_bounds, before_bounds), axis=0)
    return GroundingResult(tuple(shift.tolist()), before, after, ids, affected)


def translate_to_surface(project, geometries, parts, center_xy, top_z):
    targets, lo, hi = target_bounds(project, geometries, parts)
    shift = np.array([0., 0., top_z-lo[2]])
    if center_xy is not None:
        shift[:2] = center_xy-(.5*lo[:2] + .5*hi[:2])
    translation = np.eye(4)
    translation[:3, 3] = shift
    return transform_parts(project, targets, translation, (lo, hi), (lo+shift, hi+shift))


def center_and_ground_parts(project, geometries, parts=None):
    """Translate one assembly in world coordinates, preserving its relative poses."""
    return translate_to_surface(project, geometries, parts, (0., 0.), 0.)
