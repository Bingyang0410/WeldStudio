"""Trimmed OCCT face intersections in world millimetres. No mesh-derived normals."""
from dataclasses import replace
from itertools import combinations, product
from math import acos, ceil, degrees, dist, isfinite

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.Bnd import Bnd_Box
from OCP.GCPnts import GCPnts_AbscissaPoint, GCPnts_UniformAbscissa
from OCP.GeomAbs import GeomAbs_Cylinder
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.GeomLProp import GeomLProp_SLProps
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Dir, gp_Lin, gp_Pnt, gp_Trsf, gp_Vec

from weldstudio.cad.importer import _children
from weldstudio.core.models import WeldError, WeldPoint, WeldSeam, unit
from weldstudio.core.schema import check_matrix
from .detector import _classifier, _concave, detect_fillets
from weldstudio.cad.validation import welding_gate


class _Face:
    def __init__(self, face, plane_normal, edge_ids=()):
        self.face = face
        self.edge_ids = frozenset(edge_ids)
        self.plane_normal = plane_normal
        self.plane = plane_normal is not None
        if not self.plane:
            self.surface = BRep_Tool.Surface_s(face)
            self.adaptor = BRepAdaptor_Surface(face)
        self.bounds = Bnd_Box()
        BRepBndLib.Add_s(face, self.bounds, False)

    def normal(self, point):
        if self.plane:
            return self.plane_normal
        projection = GeomAPI_ProjectPointOnSurf(point, self.surface)
        if not projection.NbPoints():
            return None
        u, v = projection.LowerDistanceParameters()
        props = GeomLProp_SLProps(self.surface, u, v, 1, 1e-8)
        if not props.IsNormalDefined():
            return None
        normal = np.array(props.Normal().Coord())
        if self.face.Orientation() == TopAbs_REVERSED:
            normal *= -1
        if self.adaptor.GetType() == GeomAbs_Cylinder:
            # A tube bore can satisfy the local concavity test at its bottom.
            axis = self.adaptor.Cylinder().Axis()
            if normal @ np.subtract(point.Coord(), axis.Location().Coord()) < 0:
                return None
        return normal


class _Body:
    def __init__(self, geometry, part):
        loc = TopLoc_Location()
        rotation = np.eye(3)
        if part is not None:
            check_matrix(part.matrix)
            tr = gp_Trsf()
            tr.SetValues(*part.matrix[:12])
            loc = TopLoc_Location(tr)
            rotation = np.reshape(part.matrix, (4, 4))[:3, :3]
        self.location = loc
        self.edges = geometry.edges
        self.faces = [_Face(TopoDS.Face_s(f.shape.Moved(loc)),
                            None if f.normal is None else rotation @ f.normal, f.edge_ids)
                      for f in geometry.faces.values()]
        self.classifiers, self.rays = [], []
        for solid in geometry.solids:
            shape = solid.Moved(loc)
            self.classifiers.append(_classifier(shape))
            ray = IntCurvesFace_ShapeIntersector()
            ray.Load(shape, 1e-6)
            self.rays.append(ray)


def _section(a, b):
    section = BRepAlgoAPI_Section(a.face, b.face, False)
    section.Approximation(True)
    section.Build()
    if not section.IsDone():
        raise WeldError("ERR_CAD", "曲面求交失败")
    return [TopoDS.Edge_s(e) for e in _children(section.Shape(), TopAbs_EDGE)]


def _sections(a, b, gap):
    if a.bounds.Distance(b.bounds) > gap+1e-6:
        return [], 0.
    if a.plane and b.plane:
        if abs(a.plane_normal @ b.plane_normal) > 1.-1e-9:
            return [], 0.
    edges = _section(a, b)
    if edges or gap == 0 or not (a.plane or b.plane):
        return edges, 0.
    # Bridge only a measured constant gap to a plane, never inflate section
    # tolerances. Keep the supporting plane fixed and verify the original solids.
    plane, other = (a, b) if a.plane else (b, a)
    distance = BRepExtrema_DistShapeShape(other.face, plane.face)
    if not distance.IsDone() or not 1e-6 < distance.Value() <= gap+1e-7:
        return [], 0.
    shift = gp_Vec(distance.PointOnShape1(1), distance.PointOnShape2(1))
    if not shift.IsParallel(gp_Vec(*plane.plane_normal), 1e-6):
        return [], 0.
    tr = gp_Trsf()
    tr.SetTranslation(shift)
    shifted = _Face(TopoDS.Face_s(other.face.Moved(TopLoc_Location(tr))), other.plane_normal)
    return _section(plane, shifted), distance.Value()


def _visible(rays, xyz, approach):
    line = gp_Lin(gp_Pnt(*xyz), gp_Dir(*approach))
    for ray in rays:
        ray.PerformNearest(line, .001, 1e9)
        if not ray.IsDone() or ray.NbPnt():
            return False
    return True


def _points(edge, a, b, gap, classifiers, rays, angles, step):
    if BRep_Tool.Degenerated_s(edge):
        return []
    curve = BRepAdaptor_Curve(edge)
    length = GCPnts_AbscissaPoint.Length_s(curve)
    if length < 1e-6:
        return []
    count = 1+max(8 if curve.IsClosed() else 2, ceil(length/step))
    grid = GCPnts_UniformAbscissa(curve, count, 1e-7)
    if not grid.IsDone():
        raise WeldError("ERR_CAD", "交线弧长采样失败")
    points = []
    for i in range(1, grid.NbPoints()+1):
        p, derivative = gp_Pnt(), gp_Vec()
        curve.D1(grid.Parameter(i), p, derivative)
        n, m = a.normal(p), b.normal(p)
        if n is None or m is None:
            return []
        angle = degrees(acos(np.clip(-n @ m, -1., 1.)))
        if not angles[0]-1e-6 <= angle <= angles[1]+1e-6:
            return []
        xyz = p.Coord()
        approach = unit(n+m)
        # At a trimmed endpoint other faces meet the same vertex.
        if 1 < i < grid.NbPoints():
            if not _concave(classifiers, np.array(xyz), n, m, gap):
                return []
            if not (a.plane and b.plane) and not _visible(rays, xyz, approach):
                return []
        tangent = np.cross(n, m)
        if tangent @ derivative.Coord() < 0:
            tangent *= -1
        points.append(WeldPoint(xyz, unit(tangent), angle, approach))
    return points


def _reverse(points):
    return [replace(p, direction=tuple(-v for v in p.direction)) for p in reversed(points)]


def _joined(chains):
    """Stitch tangent-continuous fragments at periodic surface parameter seams."""
    while chains:
        chain = chains.pop(0)
        while dist(chain[0].xyz, chain[-1].xyz) > 1e-5:
            for i, other in enumerate(chains):
                for j, k in ((-1, 0), (-1, -1), (0, -1), (0, 0)):
                    if (dist(chain[j].xyz, other[k].xyz) < 1e-5
                            and np.dot(chain[j].approach_dir, other[k].approach_dir) > .999
                            and np.dot(chain[j].direction, other[k].direction)*(-1 if j == k else 1) > .999):
                        other = _reverse(other) if j == k else other
                        chain = chain+other[1:] if j == -1 else other[:-1]+chain
                        chains.pop(i)
                        break
                else:
                    continue
                break
            else:
                break
        if dist(chain[0].xyz, chain[-1].xyz) <= 1e-5:
            chain[-1] = replace(chain[0])
        yield chain


def _detect(items, gap, angles, minimum, step, cell):
    if (not 0 <= gap < float("inf") or not 0 < angles[0] <= angles[1] < 180
            or not isfinite(minimum) or minimum < 0 or not 0 < step < float("inf")):
        raise WeldError("ERR_CAD", "间隙、角度、长度或采样步长无效")
    for _, geometry in items:
        welding_gate(geometry)
    bodies = [(p, g, _Body(g, p)) for p, g in items if g.solids]
    results, seen = [], set()

    def add(weld):
        coords = np.array([p.xyz for p in weld.points])
        key = (tuple(coords.min(0).round(5)), tuple(coords.max(0).round(5)),
               tuple(coords.mean(0).round(5)), round(weld.length, 5))
        if key not in seen and weld.length >= minimum-1e-7:
            weld.name = f"W{len(results)+1:03}"
            results.append(weld)
            seen.add(key)

    for p, g, body in bodies:
        for weld in detect_fillets(g, p, gap, angles, cell):
            add(weld)
    pairs = [(body, body) for body in bodies] + list(combinations(bodies, 2))
    for (p, _, a), (q, _, b) in pairs:
        same = a is b
        refs = () if p is None else (p.id,) if same else (p.id, q.id)
        faces = combinations(a.faces, 2) if same else product(a.faces, b.faces)
        classifiers = a.classifiers if same else a.classifiers+b.classifiers
        rays = a.rays if same else a.rays+b.rays
        chains = []
        for left, right in faces:
            if same and left.plane and right.plane:
                continue
            # Adjacent trimmed faces already encode their common section.
            # Edge indices are local to one occurrence, never shared across parts.
            shared = left.edge_ids & right.edge_ids if same else ()
            if shared:
                edges = [TopoDS.Edge_s(a.edges[i].shape.Moved(a.location)) for i in sorted(shared)]
                distance = 0.
            else:
                edges, distance = _sections(left, right, gap)
            for edge in edges:
                points = _points(edge, left, right, distance, classifiers, rays, angles, step)
                if points:
                    chains.append(points)
        for points in _joined(chains):
            weld = WeldSeam("", points, points[0].approach_dir,
                            part_id=refs[0] if refs else None, part_ids=refs)
            if cell:
                weld.work_angle_deg, weld.travel_angle_deg = cell.work_angle_deg, cell.travel_angle_deg
            add(weld)
    return results


def detect_curved_seams(geometry, part=None, *, gap_tol_mm=.5, angle_range=(45., 135.),
                        min_length_mm=5., sample_step_mm=5., cell=None):
    """Advanced single-file detection, including existing planar fillets."""
    return _detect([(part, geometry)], gap_tol_mm, angle_range, min_length_mm, sample_step_mm, cell)


def detect_assembly_seams(parts, geometries, *, gap_tol_mm=.5, angle_range=(45., 135.),
                          min_length_mm=5., sample_step_mm=5., cell=None):
    """Detect intra- and inter-part seams. All returned points are in world coordinates."""
    items = []
    for part in parts:
        if part.id not in geometries:
            raise WeldError("ERR_MISSING_PART", part.id)
        items.append((part, geometries[part.id]))
    return _detect(items, gap_tol_mm, angle_range, min_length_mm, sample_step_mm, cell)
