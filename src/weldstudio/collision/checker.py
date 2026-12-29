"""Local AABB hierarchy, exact triangle SAT narrow phase, and enclosed solids."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from weakref import WeakKeyDictionary

import numpy as np
from rtree import index as rtree_index
from rtree.exceptions import RTreeError
from scipy.spatial import cKDTree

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


_EPS = 1e-7
_ROUNDING = 64*np.finfo(float).eps
_REFERENCE = ContextVar("reference_collision", default=False)


@contextmanager
def reference_collision():
    """Use the original R-tree scan for local, synchronous A/B validation only."""
    token = _REFERENCE.set(True)
    try:
        yield
    finally:
        _REFERENCE.reset(token)


def _overlap(lo, hi, lower, upper):
    """Inclusive axis tests, avoiding a final (..., 3) broadcast and reduction."""
    return ((lo[..., 0] <= upper[..., 0]) & (hi[..., 0] >= lower[..., 0]) &
            (lo[..., 1] <= upper[..., 1]) & (hi[..., 1] >= lower[..., 1]) &
            (lo[..., 2] <= upper[..., 2]) & (hi[..., 2] >= lower[..., 2]))


def _bounds(tri):
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    return np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)


class _Surface:
    """Packed local AABB hierarchy. Every leaf indexes an original triangle."""
    fanout = 16

    def __init__(self, mesh):
        self.tri = np.asarray(mesh.triangles)
        self.lo, self.hi = lo, hi = _bounds(self.tri)
        self.scale = float(abs(self.tri).max())
        self.lower, self.upper = lo-_EPS, hi+_EPS
        self.normals = np.cross(self.tri[:, 1]-self.tri[:, 0], self.tri[:, 2]-self.tri[:, 1])
        self.levels = []
        if len(lo) > 256:
            # Only a permutation. Bounds cover entire triangles, not centroids.
            self.order = cKDTree((lo+hi)*.5, leafsize=8).indices
            low, high = self.lower[self.order], self.upper[self.order]
            while len(low) > 256:
                padding = ((0, -len(low) % self.fanout), (0, 0))
                low = np.pad(low, padding, constant_values=np.inf).reshape(-1, self.fanout, 3)
                high = np.pad(high, padding, constant_values=-np.inf).reshape(-1, self.fanout, 3)
                self.levels.append((low, high))
                low, high = low.min(1), high.max(1)
            self.root = low, high
        else:
            self.root = self.lower, self.upper

    def moving_faces(self, target, rotation, offset, guard):
        """Cull *groups* of moving triangles against the other local hierarchy.

        Both trees already include EPS. Transform the entire node box, not its
        centroid alone. Restore mesh order for R-tree witness tie breaking.
        This is surface-only: closed-solid containment still runs in both directions.
        """
        low, high = self.root
        lower, upper = target.root
        center = (low+high)*.5 @ rotation.T + offset
        radius = (high-low)*.5 @ abs(rotation).T + guard
        i, j = np.nonzero(_overlap((center-radius)[:, None], (center+radius)[:, None], lower, upper))
        # If the pair is deep in overlap, the regular packed scan is cheaper.
        if len(i) > 512:
            return None
        if not len(i):
            return i
        size = self.fanout**len(self.levels)
        if len(self.levels) > 1:
            # Each parent pair gives 16 children vs one *specific* target
            # node. Do not merge separated target boxes into a single slab.
            lo, hi = self.levels[-1]
            rows, cols = np.nonzero(np.isfinite(lo[i, :, 0]))
            low, high = lo[i[rows], cols], hi[i[rows], cols]
            center = (low+high)*.5 @ rotation.T + offset
            radius = (high-low)*.5 @ abs(rotation).T + guard
            selected = _overlap(center-radius, center+radius, lower[j[rows]], upper[j[rows]])
            i = (i[rows]*self.fanout+cols)[selected]
            size //= self.fanout
        indices = (np.unique(i)[:, None]*size+np.arange(size)).ravel()
        return np.sort(self.order[indices[indices < len(self.order)]])

    def pairs(self, lower, upper, triangles=None, tolerance=None):
        """Descend only overlapping nodes. Infinite empty slots never reach SAT."""
        lo, hi = self.root
        i, j = np.nonzero(_overlap(lower[:, None], upper[:, None], lo, hi))
        if triangles is not None and len(i):
            # Large thin plates often have a huge rotated AABB. An entire node
            # strictly outside the tool-face SAT slab cannot contribute a hit.
            edge = np.roll(triangles, -1, axis=1)-triangles
            normals = np.cross(edge[:, 0], edge[:, 1])[:, None]
            axes = np.concatenate((normals, np.cross(normals, edge)), axis=1)
            proj = axes @ triangles.transpose(0, 2, 1)
            slack = tolerance*np.linalg.norm(axes, axis=2)
            minimum, maximum = proj.min(2)-slack, proj.max(2)+slack
        parent_lo, parent_hi = self.root
        for lo, hi in reversed(self.levels):
            if triangles is not None and len(i) > 16:
                for axis in range(4):
                    if len(i) <= 16:
                        break
                    normal = axes[i, axis]
                    a, b = parent_lo[j]*normal, parent_hi[j]*normal
                    inside = ~((np.minimum(a, b).sum(1) > maximum[i, axis]) |
                               (np.maximum(a, b).sum(1) < minimum[i, axis]))
                    i, j = i[inside], j[inside]
            parent_lo, parent_hi = lo.reshape(-1, 3), hi.reshape(-1, 3)
            if not len(i):
                return i, j
            if len(i) > 16384:
                return None  # excessive overlap, fall back to the original bounded batches
            rows, cols = np.nonzero(_overlap(lower[i, None], upper[i, None], lo[j], hi[j]))
            i, j = i[rows], j[rows]*self.fanout+cols
        return i, self.order[j] if self.levels else j

    def neighborhood(self, vertices, faces, cache, tool):
        """Reuse only a superset of candidates, never a contact or a clear verdict."""
        pad = 2.0  # mm of motion admitted by this particular broad-phase list
        saved = cache.get(tool)
        if saved is not None:
            origin, i, j = saved
            if np.max(abs(vertices-origin)) < pad:
                return i, j
        lo, hi = _bounds(vertices[faces])
        pairs = self.pairs(np.nextafter(lo-pad, -np.inf), np.nextafter(hi+pad, np.inf))
        if pairs is not None and len(pairs[0]) <= 4096:
            cache[tool] = (vertices, *pairs)
            return pairs
        return None


def _plane_overlap(a, b, normals, tolerance):
    """Reject only strict separation along a face axis already tested by triangle_hits."""
    # Include the full interval on both sides (also for nearly degenerate faces).
    axes = normals[:, None, :]
    pa = (axes @ a.transpose(0, 2, 1))[:, 0]
    pb = (axes @ b.transpose(0, 2, 1))[:, 0]
    slack = tolerance*np.linalg.norm(normals, axis=1)
    # Inconclusive arithmetic always proceeds to the full paired test.
    return ~((pa.max(1)+slack < pb.min(1)) | (pb.max(1)+slack < pa.min(1)))


class Obstacle:
    """Index once in mesh-local coordinates; query many different rigid poses."""
    def __init__(self, mesh):
        self.mesh = mesh
        components = mesh.split(only_watertight=False, repair=False)
        if len(components) == 1 and mesh.is_watertight:
            components = [mesh]  # contains() can share the surface R-tree
        self.solids = [s for s in components if s.is_watertight]
        self._surface = None if _REFERENCE.get() else _Surface(mesh)
        self._nearby = WeakKeyDictionary()
        if self._surface is not None and len(components) > 1 and len(mesh.faces) > 256:
            # Same unexpanded boxes and insertion order, via libspatialindex's
            # bulk array loader. Single closed meshes share the Trimesh ray tree.
            lo, hi = self._surface.lo, self._surface.hi
            try:
                self.tree = rtree_index.Index((np.arange(len(lo), dtype=np.int64), lo, hi),
                                              properties=rtree_index.Property(dimension=3))
            except (AttributeError, TypeError, ValueError, NotImplementedError, RTreeError):
                self.tree = mesh.triangles_tree
        else:
            self.tree = mesh.triangles_tree
        # Multi-solid STEP assemblies need a separate ray index per closed component.
        # Prime these once, before any station invokes contains().
        self.solid_trees = tuple(s.triangles_tree for s in self.solids)
        self.seeds = np.array([s.vertices[0] for s in components]).reshape(-1, 3)
        self.bounds = np.asarray(mesh.bounds)
        self.center = self.bounds.mean(axis=0)
        self.radius = (self.bounds[1]-self.bounds[0])*.5
        self._scale = float(abs(self.bounds).max())
        self._solid_bounds = np.asarray([s.bounds for s in self.solids]).reshape(-1, 2, 3)

    def _contains(self, seeds):
        if not self.solids:
            return None
        if len(self.solids) < 3:
            return _inside(self.solids, seeds)
        lo, hi = self._solid_bounds[:, 0], self._solid_bounds[:, 1]
        # Keep seed and solid order, including open components inside closed ones.
        possible = _overlap(lo, hi, seeds.min(0), seeds.max(0))
        return _inside((self.solids[i] for i in np.flatnonzero(possible)), seeds)

    def _surface_hit(self, vertices, faces, lo, hi, tool):
        surface = self._surface
        if surface is None:
            self._surface = surface = _Surface(self.mesh)
        # Account for roundoff between the single-axis and full 17-axis products.
        tolerance = _EPS+_ROUNDING*max(surface.scale, abs(lo).max(), abs(hi).max())
        # The baseline visits blocks of 128 R-tree entries, then tool face,
        # then target face. Resolve ties in that same order on actual contact.
        neighborhood = None
        if (isinstance(tool, Obstacle) and 256 < len(faces) <= 1024
                and len(tool.mesh.faces) == len(faces) and len(surface.tri) < 4096):
            neighborhood = surface.neighborhood(vertices, faces, self._nearby, tool)
        best = ranks = None
        # A wide plate face can span an entire dense robot link. Subdivide
        # overloaded batches in the original face order, without dropping
        # candidates or changing witness priority across R-tree blocks.
        pending = [(i, min(i+1024, len(faces))) for i in reversed(range(0, len(faces), 1024))]
        while pending:
            start, stop = pending.pop()
            tri = vertices[faces[start:stop]]
            lower, upper = _bounds(tri)
            if neighborhood is not None:
                i, j = neighborhood
                mask = _overlap(lower[i], upper[i], surface.lower[j], surface.upper[j])
                i, j = i[mask], j[mask]
            else:
                if len(faces) > 256 or isinstance(tool, Obstacle) and len(tool.mesh.faces) > 256:
                    mask = _overlap(lower, upper, self.bounds[0]-_EPS, self.bounds[1]+_EPS)
                    if not mask.any():
                        continue
                    tri, lower, upper = tri[mask], lower[mask], upper[mask]
                wide = len(surface.tri) >= 4096 and len(faces) <= 2048
                pairs = surface.pairs(lower, upper, tri, tolerance) if wide else surface.pairs(lower, upper)
                if pairs is None or len(pairs[0]) > 65536:
                    if stop-start > 1:
                        mid = (start+stop)//2
                        pending.extend(((mid, stop), (start, mid)))
                        continue
                    # Allow one wide triangle through the existing plane tests.
                    # Keep the original allocation bound on full 17-axis SAT.
                    if pairs is None or len(pairs[0]) > 131072:
                        return NotImplemented
                i, j = pairs
            if not len(i):
                continue
            if len(i) > 32:
                normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 1])
                keep = _plane_overlap(tri[i], surface.tri[j], normals[i], tolerance)
                i, j = i[keep], j[keep]
                if not len(i):
                    continue
                keep = _plane_overlap(tri[i], surface.tri[j], surface.normals[j], tolerance)
                i, j = i[keep], j[keep]
                if not len(i):
                    continue
            if len(i) > 65536:
                return NotImplemented
            hits = np.flatnonzero(triangle_hits(tri[i], surface.tri[j]))
            if not len(hits):
                continue
            if ranks is None:
                candidates = np.fromiter(self.tree.intersection(np.r_[lo-_EPS, hi+_EPS]), dtype=np.intp)
                ranks = np.full(len(surface.tri), len(surface.tri), dtype=np.intp)
                ranks[candidates] = np.arange(len(candidates))
            # Respect the exact legacy root query even on an epsilon boundary.
            hits = hits[ranks[j[hits]] < len(surface.tri)]
            if not len(hits):
                continue
            order = ranks[j[hits]]
            k = hits[np.lexsort((order, i[hits], order//128))[0]]
            block = ranks[j[k]]//128
            if best is None or block < best[0]:
                best = (block, tri[i[k]], surface.tri[j[k]])
                if block == 0:
                    break
        if best is not None:
            return Contact(_witness(best[1], best[2]), "surface")
        return None

    def intersects(self, tool):
        """Legacy Boolean interface for an already placed tool mesh."""
        return self.contact(tool) is not None

    def contact(self, tool, transform=None) -> Contact | None:
        """Query a mesh or cached Obstacle. transform maps tool-local points into this frame."""
        if _REFERENCE.get():
            return self.reference_contact(tool, transform)
        cached = isinstance(tool, Obstacle)
        mesh = tool.mesh if cached else tool
        m = np.eye(4) if transform is None else transform
        rotation, offset = m[:3, :3], m[:3, 3]
        if cached and len(mesh.faces) > 256:
            center = rotation @ tool.center+offset
            radius = abs(rotation) @ tool.radius
            guard = _ROUNDING*(self._scale + tool._scale + abs(offset).max())
            if np.any(abs(self.center-center) > self.radius+radius+_EPS+guard):
                return None
        faces = np.asarray(mesh.faces)
        if cached and len(faces) > 4096 and tool._surface is not None and self._surface is not None:
            selected = tool._surface.moving_faces(self._surface, rotation, offset, guard)
            if selected is not None:
                faces = faces[selected]
                if not len(faces):
                    # Test both directions with exactly the oracle seed transforms.
                    # Skip vertex expansion only if even the enclosing boxes rule
                    # out every seed; otherwise retain the original solid tests.
                    forward = tool.seeds @ rotation.T+offset
                    reverse = (self.seeds-offset) @ rotation
                    if (not _overlap(forward, forward, *self.bounds).any() and
                            not _overlap(reverse, reverse, *tool.bounds).any()):
                        return None
        vertices = np.asarray(mesh.vertices) @ rotation.T + offset
        lo, hi = vertices.min(0), vertices.max(0)
        if np.any(self.bounds[0] > hi+_EPS) or np.any(self.bounds[1] < lo-_EPS):
            return None
        hit = self._surface_hit(vertices, faces, lo, hi, tool)
        if hit is NotImplemented:
            return self.reference_contact(tool, transform)
        if hit is not None:
            return hit
        if cached:
            seeds = tool.seeds
            contains = tool._contains
        else:
            components = [mesh] if mesh.body_count == 1 else mesh.split(only_watertight=False, repair=False)
            seeds = np.array([s.vertices[0] for s in components]).reshape(-1, 3)
            solids = [s for s in components if s.is_watertight]

            def contains(points):
                return _inside(solids, points)

        point = self._contains(seeds @ rotation.T+offset)
        if point is None:
            inverse_point = contains((self.seeds-offset) @ rotation)
            if inverse_point is not None:
                point = inverse_point @ rotation.T+offset
        if point is not None:
            return Contact(tuple(point.tolist()), "contained")
        return None

    def reference_contact(self, tool, transform=None) -> Contact | None:
        """Original exhaustive R-tree batch path, retained as a differential oracle."""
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


def check_project(project, geometry, step_mm=10., *, only_enabled=True):
    # Hidden parts remain physical obstacles.
    scene = [(p.name, Obstacle(geometry[p.id].world_mesh(p))) for p in project.parts]
    # F7 is also a physical workcell check.  Fixture meshes are transformed
    # once into world coordinates and then queried by the same exact SAT path as
    # CAD parts, so a torch striking a table or pedestal is never hidden by the
    # robot-only workflow.
    from .scene import _fixture_mesh
    for fixture in project.fixtures:
        mesh = _fixture_mesh(fixture, project.assets)
        mesh.apply_transform(np.asarray(fixture.placement, dtype=float).reshape(4, 4))
        scene.append((fixture.name, Obstacle(mesh)))
    return {w.id: check_weld(w, project.cell, scene, step_mm, work_frame(project, w))
            for w in project.welds if w.enabled or not only_enabled}
