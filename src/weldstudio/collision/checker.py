"""R-tree broad phase, exact triangle SAT narrow phase, and enclosed solids."""
import numpy as np

from weldstudio.core.models import CollisionReport, CollisionSample
from .torch import envelopes, pose, stations, work_frame


def triangle_hits(a, b, eps=1e-7):
    """Paired (N,3,3) triangles. Extra in-plane axes handle coplanar triangles."""
    ea, eb = np.roll(a, -1, axis=1)-a, np.roll(b, -1, axis=1)-b
    na = np.cross(ea[:, 0], ea[:, 1])[:, None]
    nb = np.cross(eb[:, 0], eb[:, 1])[:, None]
    axes = np.concatenate((na, nb, np.cross(ea[:, :, None], eb[:, None]).reshape(-1, 9, 3),
                           np.cross(na, ea), np.cross(nb, eb)), axis=1)
    pa, pb = axes @ a.transpose(0, 2, 1), axes @ b.transpose(0, 2, 1)
    slack = eps*np.linalg.norm(axes, axis=2)
    return ((pa.max(2)+slack >= pb.min(2)) & (pb.max(2)+slack >= pa.min(2))).all(1)


class Obstacle:
    def __init__(self, mesh):
        self.mesh = mesh
        self.tree = mesh.triangles_tree
        self.solids = [s for s in mesh.split(only_watertight=False) if s.is_watertight]

    def intersects(self, tool):
        lo, hi = tool.bounds
        if np.any(self.mesh.bounds[0] > hi) or np.any(self.mesh.bounds[1] < lo):
            return False
        candidates = list(self.tree.intersection(np.r_[lo-1e-7, hi+1e-7]))
        tri = tool.triangles
        lower, upper = tri.min(1), tri.max(1)
        for start in range(0, len(candidates), 128):
            other = self.mesh.triangles[candidates[start:start+128]]
            i, j = np.where(((lower[:, None] <= other.max(1)+1e-7) &
                             (upper[:, None] >= other.min(1)-1e-7)).all(2))
            if len(i) and triangle_hits(tri[i], other[j]).any():
                return True
        # A connected envelope wholly inside a closed workpiece has no surface hit.
        point = tool.vertices[0]
        for solid in self.solids:
            if (np.all(point >= solid.bounds[0]) and np.all(point <= solid.bounds[1])
                    and solid.contains([point])[0]):
                return True
        if candidates:
            seeds = self.mesh.triangles[candidates, 0, :]
            seeds = seeds[((seeds >= lo) & (seeds <= hi)).all(1)]
            if len(seeds) and tool.contains(seeds).any():
                return True
        return False


def check_weld(weld, cell, scene, step_mm=10., frame=None):
    tools = envelopes(cell)
    samples = []
    for index, (distance, point, tangent) in enumerate(stations(weld, step_mm)):
        m = pose(cell, weld, point, tangent, frame)
        hits = []
        for label, mesh in tools.items():
            moved = mesh.copy().apply_transform(m)
            for name, obstacle in scene:
                if obstacle.intersects(moved):
                    hits.append(f"{name} / {label}")
        samples.append(CollisionSample(index, point, distance, tuple(m.ravel().tolist()), tuple(hits)))
    return CollisionReport(weld.id, samples)


def check_project(project, geometry, step_mm=10.):
    # Hidden parts remain physical obstacles.
    scene = [(p.name, Obstacle(geometry[p.id].world_mesh(p))) for p in project.parts]
    return {w.id: check_weld(w, project.cell, scene, step_mm, work_frame(project, w))
            for w in project.welds}
