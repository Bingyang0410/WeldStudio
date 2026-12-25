"""Finite planar fillets on solid STEP geometry. Tolerances are in millimetres."""
from itertools import permutations
from math import acos, degrees

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.TopAbs import TopAbs_IN
from OCP.gp import gp_Pnt

from .creator import from_polyline, transform_weld
from weldstudio.cad.validation import welding_gate
from .constants import DEFAULT_WELD_CONSTANTS, WeldDetectionConfig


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


def _classifier(solid):
    box = Bnd_Box()
    BRepBndLib.Add_s(solid, box, False)
    return box, BRepClass3d_SolidClassifier(solid)


def _concave(classifiers, center, n, m, gap):
    def inside(pt):
        p = gp_Pnt(*pt)
        for box, clf in classifiers:
            if box.IsOut(p):
                continue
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


def _candidates(geometry, gap_tol_mm, angle_range, config=DEFAULT_WELD_CONSTANTS):
    """Trimmed roots before solid classification, with midpoint and worst endpoint gaps."""
    faces = [f for f in geometry.faces.values()
             if f.normal is not None and all(
                 np.linalg.norm(t[1]-t[0]) * np.linalg.norm(t[2]-t[0]) > config.MinTriArea
                 for t in f.triangles)]
    segments = {}
    for k, edge in geometry.edges.items():
        if edge.straight:
            u, v = edge.points
            length = np.linalg.norm(v-u)
            if length > 1e-6:
                segments[k] = (u, v, (v-u)/length)
    for a, b in permutations(faces, 2):
        n, m = a.normal, b.normal
        angle = degrees(acos(np.clip(-n @ m, -1., 1.)))
        if not angle_range[0]-1e-7 <= angle <= angle_range[1]+1e-7:
            continue
        for k in a.edge_ids:
            if k not in segments:
                continue
            u, v, direction = segments[k]
            if abs(direction @ m) > 1e-4:
                continue
            ref = b.triangles[0, 0]
            du, dv = (u-ref) @ m, (v-ref) @ m
            maximum = max(abs(du), abs(dv))
            if maximum > gap_tol_mm+1e-7:
                continue
            # At an exposed inside corner both trimmed faces extend into the
            # positive half-space of the other. Reject wholly hidden flanks
            # before doing expensive solid classification on shared edges.
            if k in b.edge_ids and (np.max((a.triangles-u) @ m) <= 1e-7 or
                                    np.max((b.triangles-u) @ n) <= 1e-7):
                continue
            # Project both ends along A so the clipped line stays on B even for
            # metre-long edges with a small angular deviation.
            projection = (m-(m @ n)*n)/(1-(m @ n)**2)
            start, end = u-du*projection, v-dv*projection
            length = np.linalg.norm(end-start)
            if length <= 1e-6:
                continue
            tangent = (end-start)/length
            for lo, hi in _clip(start, tangent, length, b):
                x, y = start+lo*tangent, start+hi*tangent
                if tuple(x.round(7)) > tuple(y.round(7)):
                    x, y = y, x
                gap = abs(du+(dv-du)*((lo+hi)/(2*length)))
                yield a, b, x, y, angle, gap, maximum


def detect_fillets(geometry, part=None, gap_tol_mm=.5, angle_range=(45., 135.), cell=None,
                   config: WeldDetectionConfig = DEFAULT_WELD_CONSTANTS):
    if not 0 <= gap_tol_mm < float("inf") or not 0 < angle_range[0] <= angle_range[1] < 180:
        raise ValueError("角度或间隙范围无效")
    welding_gate(geometry)
    classifiers = [_classifier(s) for s in geometry.solids]
    if not classifiers:
        return []
    seams = {}
    for a, b, x, y, angle, gap, _ in _candidates(geometry, gap_tol_mm, angle_range, config):
        key = tuple(np.r_[x, y].round(5))
        if key in seams or not _concave(classifiers, (x+y)/2, a.normal, b.normal, gap):
            continue
        weld = from_polyline(f"W{len(seams)+1:03}", [x, y], a.normal+b.normal, angle,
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
