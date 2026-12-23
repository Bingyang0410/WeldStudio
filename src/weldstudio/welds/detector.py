"""Finite planar fillets on solid STEP geometry. Tolerances are in millimetres."""
from itertools import permutations
from math import acos, degrees

import numpy as np
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.TopAbs import TopAbs_IN
from OCP.gp import gp_Pnt

from weldstudio.core.models import unit
from .creator import from_polyline, transform_weld


def _clip(start, tangent, length, face):
    """Intersect the root line with the triangulated trimmed face, keeping holes."""
    lateral = np.cross(face.normal, tangent)
    ranges = []
    for tri in face.triangles - start:
        x, y = tri @ tangent, tri @ lateral
        hits = [x[i] for i in range(3) if abs(y[i]) < 1e-7]
        for i in range(3):
            j = i-1
            if y[i]*y[j] < 0:
                hits.append(x[i] + (x[j]-x[i])*y[i]/(y[i]-y[j]))
        if hits:
            a, b = max(0., min(hits)), min(length, max(hits))
            if b-a > 1e-6:
                ranges.append((a, b))
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1]+1e-6:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return merged


def _concave(classifiers, center, n, m, gap):
    def inside(pt):
        p = gp_Pnt(*pt)
        for clf in classifiers:
            clf.Perform(p, 1e-7)
            if clf.State() == TopAbs_IN:
                return True
        return False

    # Dual vectors yield the four locations at signed distances ±d from both planes.
    cosine = n @ m
    d = gap + .02
    opening = d*(n+m)/(1+cosine)
    side = d*(n-m)/(1-cosine)
    return (not inside(center+opening) and inside(center-opening)
            and inside(center+side) and inside(center-side))


def detect_fillets(geometry, part=None, gap_tol_mm=.5, angle_range=(45., 135.), cell=None):
    if not 0 <= gap_tol_mm < float("inf") or not 0 < angle_range[0] <= angle_range[1] < 180:
        raise ValueError("角度或间隙范围无效")
    classifiers = [BRepClass3d_SolidClassifier(s) for s in geometry.solids]
    if not classifiers:
        return []
    faces = [f for f in geometry.faces.values() if f.normal is not None]
    seams = {}
    for a, b in permutations(faces, 2):
        n, m = a.normal, b.normal
        angle = degrees(acos(np.clip(-n @ m, -1., 1.)))
        if not angle_range[0]-1e-7 <= angle <= angle_range[1]+1e-7:
            continue
        for k in a.edge_ids:
            edge = geometry.edges[k]
            if not edge.straight:
                continue
            u, v = edge.points
            delta = (u - b.triangles[0, 0]) @ m
            if abs(delta) > gap_tol_mm+1e-7 or abs((v-u) @ m) > 1e-6:
                continue
            # Project within plane A to the intersection with plane B.
            start = u - delta*(m-(m @ n)*n)/(1-(m @ n)**2)
            tangent = np.array(unit(v-u))
            for lo, hi in _clip(start, tangent, np.linalg.norm(v-u), b):
                x, y = start+lo*tangent, start+hi*tangent
                if not _concave(classifiers, (x+y)/2, n, m, abs(delta)):
                    continue
                if tuple(x.round(7)) > tuple(y.round(7)):
                    x, y = y, x
                key = tuple(np.r_[x, y].round(5))
                if key not in seams:
                    weld = from_polyline(f"W{len(seams)+1:03}", [x, y], n+m, angle,
                                         part.id if part else None, cell)
                    if part:
                        transform_weld(weld, part.matrix)
                    seams[key] = weld
    return list(seams.values())


def detect_curved_seams(geometry, part=None, **options):
    from .curved_detector import detect_curved_seams as detect
    return detect(geometry, part, **options)


def detect_assembly_seams(parts, geometries, **options):
    from .curved_detector import detect_assembly_seams as detect
    return detect(parts, geometries, **options)
