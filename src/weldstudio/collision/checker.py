"""R-tree broad phase, exact triangle SAT narrow phase, and enclosed solids."""
from dataclasses import dataclass

import numpy as np

from weldstudio.core.models import CollisionReport, CollisionSample
from .torch import envelopes, oriented_stations, pose, work_frame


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


@dataclass(frozen=True)
class Contact:
    point: tuple[float, float, float] | None  # local witness, None for a degenerate face
    kind: str
    penetration_mm: float | None = None  # SAT establishes overlap, not penetration depth


def _witness(a, b):
    """Recover a point after SAT, including edge crossings and coplanar overlaps.

    Clip triangle A against B's triangular prism, then intersect with B's plane.
    This only locates the witness and never overrides the SAT verdict.
    """
    normal = np.cross(b[1]-b[0], b[2]-b[0])
    norm = np.linalg.norm(normal)
    if norm == 0:
        return None
    normal /= norm
    polygon = list(a)
    for i in range(3):
        axis = np.cross(normal, b[i]-b[i-1])
        threshold = -1e-7*np.linalg.norm(axis)
        clipped = []
        p = polygon[-1]
        dp = (p-b[i]) @ axis
        for q in polygon:
            dq = (q-b[i]) @ axis
            if (dp < threshold) != (dq < threshold):
                clipped.append(p+(q-p)*np.clip(dp/(dp-dq), 0., 1.))
            if dq >= threshold:
                clipped.append(q)
            p, dp = q, dq
        if not clipped:
            return None
        polygon = clipped
    points = np.asarray(polygon)
    d = (points-b[0]) @ normal
    if max(abs(d)) <= 1e-7:
        return tuple(points.mean(axis=0).tolist())
    i, j = int(d.argmin()), int(d.argmax())
    if d[i] < 0 < d[j]:
        return tuple((points[i]+(points[j]-points[i])*(d[i]/(d[i]-d[j]))).tolist())
    return tuple(points[np.argmin(abs(d))].tolist())


def _inside(solids, seeds):
    for solid in solids:
        lo, hi = solid.bounds
        subset = seeds[((seeds >= lo) & (seeds <= hi)).all(1)]
        if len(subset):
            inner = subset[solid.contains(subset)]
            if len(inner):
                return inner[0]
    return None


class Obstacle:
    """Index once in mesh-local coordinates; query many different rigid poses."""
    def __init__(self, mesh):
        self.mesh = mesh
        self.tree = mesh.triangles_tree
        components = mesh.split(only_watertight=False, repair=False)
        if len(components) == 1 and mesh.is_watertight:
            components = [mesh]  # contains() can share the surface R-tree
        self.solids = [s for s in components if s.is_watertight]
        # Multi-solid STEP assemblies need a separate ray index per closed component.
        # Prime these once, before any station invokes contains().
        self.solid_trees = tuple(s.triangles_tree for s in self.solids)
        self.seeds = np.array([s.vertices[0] for s in components]).reshape(-1, 3)
        self.bounds = np.asarray(mesh.bounds)
        self.center = self.bounds.mean(axis=0)
        self.radius = (self.bounds[1]-self.bounds[0])*.5

    def intersects(self, tool):
        """Legacy Boolean interface for an already placed tool mesh."""
        return self.contact(tool) is not None

    def contact(self, tool, transform=None) -> Contact | None:
        """Query a mesh or cached Obstacle. transform maps tool-local points into this frame."""
        cached = isinstance(tool, Obstacle)
        mesh = tool.mesh if cached else tool
        m = np.eye(4) if transform is None else transform
        rotation, offset = m[:3, :3], m[:3, 3]
        vertices = np.asarray(mesh.vertices) @ rotation.T + offset
        lo, hi = vertices.min(0), vertices.max(0)
        if np.any(self.bounds[0] > hi+1e-7) or np.any(self.bounds[1] < lo-1e-7):
            return None
        candidates = list(self.tree.intersection(np.r_[lo-1e-7, hi+1e-7]))
        if candidates:
            tri = vertices[mesh.faces]
            lower, upper = tri.min(1), tri.max(1)
            # Industrial links can have tens of thousands of triangles. Narrow
            # the other side of the same AABB test before forming pair batches.
            if len(tri) > 256:
                mask = ((lower <= self.bounds[1]+1e-7) & (upper >= self.bounds[0]-1e-7)).all(1)
                tri, lower, upper = tri[mask], lower[mask], upper[mask]
            for start in range(0, len(candidates), 128):
                other = self.mesh.triangles[candidates[start:start+128]]
                i, j = np.where(((lower[:, None] <= other.max(1)+1e-7) &
                                 (upper[:, None] >= other.min(1)-1e-7)).all(2))
                if len(i):
                    hits = np.flatnonzero(triangle_hits(tri[i], other[j]))
                    if len(hits):
                        k = hits[0]
                        return Contact(_witness(tri[i[k]], other[j[k]]), "surface")
        # One vertex per connected component witnesses complete enclosure in either direction.
        if cached:
            seeds, solids = tool.seeds, tool.solids
        else:
            components = [mesh] if mesh.body_count == 1 else mesh.split(only_watertight=False, repair=False)
            seeds = np.array([s.vertices[0] for s in components]).reshape(-1, 3)
            solids = [s for s in components if s.is_watertight]
        point = _inside(self.solids, seeds @ rotation.T+offset)
        if point is None:
            inverse_point = _inside(solids, (self.seeds-offset) @ rotation)
            if inverse_point is not None:
                point = inverse_point @ rotation.T+offset
        if point is not None:
            return Contact(tuple(point.tolist()), "contained")
        return None


def check_weld(weld, cell, scene, step_mm=10., frame=None):
    tools = envelopes(cell)
    samples = []
    for index, (distance, point, tangent, approach) in enumerate(oriented_stations(weld, step_mm)):
        m = pose(cell, weld, point, tangent, frame, approach)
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
