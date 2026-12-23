import numpy as np

from weldstudio.core.models import WeldSeam, WeldPoint, WeldError, unit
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
    weld.approach_dir = unit(m[:3, :3] @ weld.approach_dir)


def move_part(project, part, matrix):
    check_matrix(matrix)
    delta = np.reshape(matrix, (4, 4)) @ np.linalg.inv(np.reshape(part.matrix, (4, 4)))
    for weld in project.welds:
        if weld.part_id == part.id:
            transform_weld(weld, tuple(delta.ravel().tolist()))
    part.matrix = tuple(map(float, matrix))
