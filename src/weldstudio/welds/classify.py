"""World-space weld position and conservative planar stock measurements (mm)."""
from dataclasses import dataclass
from itertools import combinations
from math import acos, degrees, dist, hypot

import numpy as np


@dataclass(frozen=True)
class WeldClassification:
    position_code: str
    position_name: str
    travel_vertical: str | None
    end_wrap: bool
    parent_thicknesses_mm: tuple[float | None, float | None]

    @property
    def display_label(self):
        return f"{self.position_name} ({self.position_code})"

    @property
    def plate_thickness_mm(self) -> tuple[float, float] | None:
        return None if None in self.parent_thicknesses_mm else self.parent_thicknesses_mm


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def _directions(weld):
    xyz = np.array([p.xyz for p in weld.points], float)
    segments = np.diff(xyz, axis=0)
    lengths = np.linalg.norm(segments, axis=1)
    # Length-weighted second moment keeps loops and reversed runs meaningful.
    tangent = _unit(xyz[-1]-xyz[0])
    if len(segments) > 1:
        moment = segments.T @ (segments / np.maximum(lengths[:, None], 1e-12))
        values, vectors = np.linalg.eigh(moment)
        if values[-1]-values[-2] > 1e-9:
            axis = vectors[:, -1]
            tangent = axis if axis @ tangent >= 0 else -axis
    approach = np.asarray(weld.approach_dir, float)
    if any(p.approach_dir is not None for p in weld.points):
        a = np.asarray([p.approach_dir if p.approach_dir is not None else approach for p in weld.points])
        approach = lengths @ (a[:-1]+a[1:])
    return tangent, _unit(approach)


def _position(t, a):
    # Compare components directly to keep an exact 45° segment on the vertical side.
    if abs(t[2]) >= hypot(t[0], t[1]) and t[2] != 0:
        return "PF/3F", "立向上", "up" if t[2] > 0 else "down"
    if a[2] >= .35:
        return "PB/2F", "平角焊", None
    if a[2] <= -.35:
        return "PD/4F", "仰焊", None
    return "PC/2G", "横焊", None


def _ends(weld):
    for p, q in ((weld.points[0], weld.points[1]), (weld.points[-1], weld.points[-2])):
        yield p.xyz, _unit(np.asarray(q.xyz)-p.xyz)


def _connected(weld, others, limit):
    ends = tuple(_ends(weld))
    length = weld.length
    for other in others:
        if other.id == weld.id or other.length <= min(limit, 1.5*length):
            continue
        if weld.part_ids and other.part_ids and set(weld.part_ids).isdisjoint(other.part_ids):
            continue
        for q, v in _ends(other):
            if any(dist(p, q) <= 2. and abs(u @ v) <= .5+1e-10 for p, u in ends):
                return True
    return False


def _planes(geometry):
    """Index trimmed planar faces by owning solid, never across adjacent bodies."""
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer

    owners = {}
    for i, solid in enumerate(geometry.solids):
        it = TopExp_Explorer(solid, TopAbs_FACE)
        while it.More():
            shape = it.Current()
            owners.setdefault(hash(shape), []).append((shape, i))
            it.Next()
    groups = {}
    for f in geometry.faces.values():
        if f.normal is None or not len(f.triangles):
            continue
        if geometry.solids:
            ids = {i for shape, i in owners.get(hash(f.shape), ()) if shape.IsSame(f.shape)}
            if len(ids) != 1:
                continue
            owner = ids.pop()
        else:
            owner = None
        groups.setdefault(owner, []).append(f)
    return groups.values()


def _contains(face, point):
    # Signed half-plane tests on trimmed triangles also exclude interior holes.
    tri = face.triangles
    edges = np.roll(tri, -1, axis=1)-tri
    sides = np.cross(edges, point-tri) @ face.normal
    valid = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1) > 1e-12
    return np.any(valid & ((sides.min(axis=1) >= -1e-7) | (sides.max(axis=1) <= 1e-7)))


def _thickness(face, body, point):
    depths = []
    for back in body:
        if face.normal @ back.normal > -.995:
            continue
        # Intersection of the inward normal ray with the actual back plane.
        depth = ((point-back.triangles[0, 0]) @ back.normal) / (face.normal @ back.normal)
        if depth > 1e-7 and _contains(back, point-depth*face.normal):
            depths.append(float(depth))
    depths.sort()
    if not depths or not .5 <= depths[0] <= 200.:
        return None
    if len(depths) > 1 and depths[1]-depths[0] < 1e-6:
        return None
    return depths[0]


def _narrow_end(face, body, tangent, length):
    width = np.ptp(face.triangles @ tangent)
    if not .8*length <= width <= 1.25*length:
        return False
    edges = set(face.edge_ids)
    sides = [f.normal for f in body if abs(f.normal @ tangent) >= .995 and edges.intersection(f.edge_ids)]
    return any(n @ m <= -.995 for n, m in combinations(sides, 2))


@dataclass(frozen=True)
class _Flank:
    normal: np.ndarray
    face: object
    body: list
    point: np.ndarray
    tangent: np.ndarray
    rotation: np.ndarray
    part_id: str

    def extends_into(self, normal):
        along = self.rotation.T @ normal
        return np.max((self.face.triangles-self.point) @ along) > 1e-6

    def thickness(self):
        depth = _thickness(self.face, self.body, self.point)
        # At a rib end the reverse normal can run along the full rib length.
        # Do not report that length as stock thickness.
        if depth is not None and depth > np.ptp(self.face.triangles @ self.tangent)+1e-6:
            return None
        return depth


def _measure(weld, geometry, parts, t, a, short, cache):
    unknown = (None, None), False
    if geometry is None or parts is None or weld.needs_recompute:
        return unknown
    xyz = np.asarray([p.xyz for p in weld.points])
    if np.linalg.norm(xyz[-1]-xyz[0]) < weld.length-1e-5:
        return unknown
    middle = (xyz[0]+xyz[-1])*.5
    parents = parts.values() if hasattr(parts, "values") else parts
    candidates = []
    for part in parents:
        if weld.part_ids and part.id not in weld.part_ids:
            continue
        geo = geometry.get(part.id) if hasattr(geometry, "get") else geometry
        if geo is None or not geo.faces:
            continue
        if part.id not in cache:
            cache[part.id] = _planes(geo)
        pose = np.asarray(part.matrix).reshape(4, 4)
        rot = pose[:3, :3]
        local, tangent = rot.T @ (middle-pose[:3, 3]), rot.T @ t
        for body in cache[part.id]:
            for face in body:
                n = face.normal
                if abs(tangent @ n) > .005:
                    continue
                gap = (local-face.triangles[0, 0]) @ n
                if abs(gap) <= .5+1e-7 and _contains(face, local-gap*n):
                    candidates.append(_Flank(rot @ n, face, body, local-gap*n, tangent, rot, part.id))
    groove = weld.points[len(weld.points)//2].groove_angle_deg
    # A flush rib end may have no exposed second flank. Its two side
    # faces still establish the wrap, independently of a thickness pair.
    wrap = short and any(
        abs(degrees(acos(np.clip(side.normal @ a, -1., 1.)))-groove/2) <= 2.
        and _narrow_end(side.face, side.body, side.tangent, weld.length)
        for side in candidates)
    pairs = []
    for first, second in combinations(candidates, 2):
        if len(weld.part_ids) > 1 and first.part_id == second.part_id:
            continue
        n, m = first.normal, second.normal
        # At a flush end, the side of the base also meets the root, but
        # extends behind the top plane instead of into the open groove.
        if not first.extends_into(m) or not second.extends_into(n):
            continue
        if (abs(degrees(acos(np.clip(-n @ m, -1., 1.)))-groove) <= 2.
                and _unit(n+m) @ a >= .995):
            pairs.append((first, second))
    if len(pairs) != 1:
        return (None, None), wrap
    return tuple(side.thickness() for side in pairs[0]), wrap


def _classify(weld, geometry, parts, others, limit, cache):
    t, a = _directions(weld)
    short = 0 < weld.length <= limit
    values, wrap = _measure(weld, geometry, parts, t, a, short, cache)
    if short and not wrap and others is not None:
        wrap = _connected(weld, others, limit)
    return WeldClassification(*_position(t, a), wrap, values)


def classify_weld(weld, geometry=None, parts=None, *, all_welds=None, end_wrap_max_mm=60.) -> WeldClassification:
    return _classify(weld, geometry, parts, all_welds, end_wrap_max_mm, {})


def classify_project_welds(project, geometry=None) -> dict[str, WeldClassification]:
    cache = {}
    return {w.id: _classify(w, geometry, project.parts, project.welds, 60., cache) for w in project.welds}


def _groove_deg(weld):
    return float(weld.points[len(weld.points)//2].groove_angle_deg) if weld.points else 90.


def find_similar_welds(source, welds, classifications=None, *, mode="same_size_and_type",
                       length_tol_mm=2., length_tol_ratio=.05, angle_tol_deg=5.):
    """Match candidate seams of the same type/size for one-click filtering."""
    if not welds:
        return []
    info = classifications if classifications is not None else {
        w.id: classify_weld(w, all_welds=welds) for w in welds
    }
    src_info = info.get(source.id) or classify_weld(source, all_welds=welds)
    src_len = float(source.length)
    len_tol = max(float(length_tol_mm), abs(src_len)*float(length_tol_ratio))
    src_groove = _groove_deg(source)

    def same_len(w):
        return abs(float(w.length)-src_len) <= len_tol

    def same_groove(w):
        return abs(_groove_deg(w)-src_groove) <= float(angle_tol_deg)

    matched = []
    for w in welds:
        w_info = info.get(w.id) or classify_weld(w, all_welds=welds)
        if mode == "same_size_and_type":
            ok = same_len(w) and same_groove(w) and (w_info.end_wrap == src_info.end_wrap)
        elif mode == "same_length":
            ok = same_len(w)
        elif mode == "same_position_and_size":
            ok = (same_len(w) and same_groove(w)
                  and w_info.end_wrap == src_info.end_wrap
                  and w_info.position_code == src_info.position_code)
        elif mode == "same_position":
            ok = w_info.position_code == src_info.position_code
        elif mode == "end_wrap":
            ok = w_info.end_wrap
        else:
            raise ValueError(f"Unknown weld similarity mode: {mode}")
        if ok:
            matched.append(w)
    return matched
