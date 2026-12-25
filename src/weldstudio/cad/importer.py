"""OpenCASCADE shape, topology indices and matching render/collision geometry."""
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import GeomAbs_BSplineCurve, GeomAbs_Plane, GeomAbs_Line
from OCP.GeomLib import GeomLib_IsPlanarSurface
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.IGESControl import IGESControl_Reader
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import (TopAbs_FACE, TopAbs_EDGE, TopAbs_SOLID, TopAbs_REVERSED,
                        TopAbs_SHELL, TopAbs_SHAPE, TopAbs_VERTEX)
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound
from OCP.TopTools import TopTools_IndexedMapOfShape

from weldstudio.core.assets import MAX_COMPONENT_BYTES
from weldstudio.core.models import Workpiece, WeldError
from weldstudio.core.schema import check_matrix
from .hecz import HeczKinematics, read_component


@dataclass
class Edge:
    edge_id: int
    points: np.ndarray
    straight: bool
    shape: object = None


@dataclass
class Face:
    face_id: int
    kind: str
    normal: np.ndarray | None
    edge_ids: list[int]
    triangles: np.ndarray
    shape: object


@dataclass
class Geometry:
    mesh: trimesh.Trimesh
    face_ids: np.ndarray
    edges: dict[int, Edge] = field(default_factory=dict)
    faces: dict[int, Face] = field(default_factory=dict)
    solids: list = field(default_factory=list)
    shape: object = None
    skipped_faces: int = 0
    kinematics: HeczKinematics | None = None
    repaired_solids: int = 0
    inverted_solids: int = 0
    repair: object = None

    def world_mesh(self, part):
        check_matrix(part.matrix)
        return self.mesh.copy().apply_transform(np.asarray(part.matrix).reshape(4, 4))


def _children(shape, kind, avoid=TopAbs_SHAPE):
    cursor = TopExp_Explorer(shape, kind, avoid)
    while cursor.More():
        yield cursor.Current()
        cursor.Next()


def _volume(solid):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, props)
    return props.Mass()


def _sew(items, *, cut=True, gap_mm=.01):
    sewing = BRepBuilderAPI_Sewing(gap_mm, True, True, cut, False)
    for item in items:
        sewing.Add(item)
    sewing.Perform()
    shape = sewing.SewedShape()
    solids, remaining = [], []
    if not shape.IsNull():
        for shell in _children(shape, TopAbs_SHELL):
            if BRep_Tool.IsClosed_s(shell):
                maker = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(shell))
                # Coincident sheets can form a topologically closed, zero-volume shell.
                if maker.IsDone() and abs(_volume(maker.Solid())) > 1e-12:
                    solids.append(maker.Solid())
                    continue
            remaining.append(shell)
        remaining.extend(_children(shape, TopAbs_FACE, TopAbs_SHELL))
    remaining.extend(sewing.DeletedFace(i+1) for i in range(sewing.NbDeletedFaces()))
    return solids, remaining


def _normalize(shape):
    """Repair before deriving any mesh, classifier or face indices from the B-rep."""
    solids = list(_children(shape, TopAbs_SOLID))
    repaired = inverted = 0
    if not solids and next(_children(shape, TopAbs_FACE), None) is not None:
        # Preserve the source grouping first. Sewing touching plates together can
        # otherwise pair the coincident edges of two different closed volumes.
        loose = list(_children(shape, TopAbs_FACE, TopAbs_SHELL))
        for shell in _children(shape, TopAbs_SHELL):
            if shell.NbChildren() == 1:
                loose.append(shell)
                continue
            made, residual = _sew([shell])
            solids.extend(made)
            loose.extend(residual)
        # First pair full edges. Cutting the long edge of one plate to match
        # the short edge of a touching plate can sew two volumes inside out.
        for cut in (False, True):
            if loose:
                made, loose = _sew(loose, cut=cut)
                solids.extend(made)
        repaired = len(solids)
    else:
        loose = list(_children(shape, TopAbs_SHELL, TopAbs_SOLID))
        loose.extend(_children(shape, TopAbs_FACE, TopAbs_SHELL))
    for i, solid in enumerate(solids):
        if _volume(solid) < 0:
            solids[i] = solid.Reversed()
            if not _volume(solids[i]) > 0:
                raise WeldError("ERR_CAD", "实体朝向修正后仍无正体积")
            inverted += 1
    if not (repaired or inverted):
        return shape, 0, 0
    if shape.ShapeType() == TopAbs_SOLID:
        return solids[0], repaired, inverted
    builder, result = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(result)
    loose.extend(_children(shape, TopAbs_EDGE, TopAbs_FACE))
    loose.extend(_children(shape, TopAbs_VERTEX, TopAbs_EDGE))
    for item in solids+loose:
        builder.Add(result, item)
    return result, repaired, inverted


def _edge_points(curve, first, last, samples):
    linear = curve.GetType() == GeomAbs_Line
    if linear:
        return np.array([curve.Value(t).Coord() for t in (first, last)]), True
    params = np.linspace(first, last, max(33, samples))
    if curve.GetType() == GeomAbs_BSplineCurve:
        # Uniform sampling alone can step across an entire short knot span.
        knots = [t for t in curve.BSpline().Knots() if first < t < last]
        if knots:
            spans = np.array([first, *knots, last])
            params = np.unique(np.r_[params, knots, (spans[1:]+spans[:-1])*.5])
    points = np.array([curve.Value(t).Coord() for t in params])
    chord = points[-1]-points[0]
    length = np.linalg.norm(chord)
    if length > 1e-6:
        direction = chord/length
        offsets = points-points[0]
        distance = offsets @ direction
        if (np.all(np.diff(distance) >= 0) and
                np.max(np.linalg.norm(offsets-distance[:, None]*direction, axis=1)) < .01):
            return points[[0, -1]], True
    if len(params) != samples:
        points = np.array([curve.Value(t).Coord() for t in np.linspace(first, last, samples)])
    return points, False


def _plane_normal(face, surface, triangles):
    if surface.GetType() == GeomAbs_Plane:
        return np.array(surface.Plane().Axis().Direction().Coord())
    # The overload with an output location returns the *local* surface.
    loc = TopLoc_Location()
    check = GeomLib_IsPlanarSurface(BRep_Tool.Surface_s(face, loc), .01)
    if not check.IsPlanar():
        return None
    direction = check.Plan().Axis().Direction().Transformed(loc.Transformation())
    normal = np.array(direction.Coord())
    # The fitted plane can choose either sign. Match the surface's UV winding
    # before applying the topological reversal to both mesh and normal.
    a, b, c = triangles.transpose(1, 0, 2)
    if np.cross(b-a, c-a).sum(axis=0) @ normal < 0:
        normal *= -1
    return normal/np.linalg.norm(normal)


def _mesh_params(face_count, tolerance=None):
    if tolerance is not None:
        return tolerance, .25, 65
    if face_count > 8000:
        return 1.0, .5, 9
    if face_count > 2000:
        return .4, .4, 17
    return .15, .25, 65


def tessellate(shape, tolerance=None, *, angular=None, curve_samples=None, source_format="STEP",
               gap_mm=None, progress=None):
    result = None
    if gap_mm is None:
        shape, repaired, inverted = _normalize(shape)
    else:
        from .repair import repair_shape
        result = repair_shape(shape, gap_mm=gap_mm, progress=progress, tolerance=tolerance, angular=angular)
        shape, repaired, inverted = result.shape, result.restored, result.inverted
        if progress:
            progress("建立曲面、边与显示网格索引")
    face_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)
    tol, def_ang, def_samples = _mesh_params(face_map.Extent(), tolerance)
    ang = def_ang if angular is None else angular
    samples = def_samples if curve_samples is None else curve_samples
    if result is None and not BRepMesh_IncrementalMesh(shape, tol, False, ang, True).IsDone():
        raise WeldError("ERR_CAD", f"{source_format} 三角化失败")
    index = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, index)
    edges, faces = {}, {}
    for i in range(1, index.Extent()+1):
        if progress and i % 10000 == 0:
            progress(f"建立边索引 {i}/{index.Extent()}")
        edge = TopoDS.Edge_s(index.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        curve = BRepAdaptor_Curve(edge)
        first, last = curve.FirstParameter(), curve.LastParameter()
        if not (np.isfinite(first) and np.isfinite(last)):
            continue
        points, linear = _edge_points(curve, first, last, samples)
        edges[i] = Edge(i, points, linear, edge)
    ids, vert_blocks, cell_blocks = [], [], []
    vert_offset, skipped = 0, 0
    for i, item in enumerate(_children(shape, TopAbs_FACE), 1):
        if progress and i % 3000 == 0:
            progress(f"建立面索引 {i}/{face_map.Extent()}")
        face = TopoDS.Face_s(item)
        surface = BRepAdaptor_Surface(face)
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None or not tri.NbTriangles():
            skipped += 1
            continue
        tr = loc.Transformation()
        nodes = np.array([tri.Node(j+1).Transformed(tr).Coord() for j in range(tri.NbNodes())])
        cells = np.array([tri.Triangle(j+1).Get() for j in range(tri.NbTriangles())])-1
        normal = _plane_normal(face, surface, nodes[cells])
        if face.Orientation() == TopAbs_REVERSED:
            cells = cells[:, ::-1]
            if normal is not None:
                normal *= -1
        boundary = [index.FindIndex(e) for e in _children(face, TopAbs_EDGE)]
        tris = nodes[cells]
        faces[i] = Face(i, surface.GetType().name, normal,
                        [k for k in boundary if k in edges], tris, face)
        ids.extend([i]*len(tris))
        vert_blocks.append(nodes)
        cell_blocks.append(cells + vert_offset)
        vert_offset += len(nodes)
    if not ids:
        raise WeldError("ERR_CAD", f"{source_format} 无有效曲面")
    mesh = trimesh.Trimesh(np.vstack(vert_blocks), np.vstack(cell_blocks), process=False)
    if len(ids) <= 200_000:
        mesh.merge_vertices()
    solids = [TopoDS.Solid_s(s) for s in _children(shape, TopAbs_SOLID)]
    return Geometry(mesh, np.array(ids), edges, faces, solids, shape, skipped_faces=skipped,
                    repaired_solids=repaired, inverted_solids=inverted, repair=result)


def read_geometry(part, *, gap_mm=.01, progress=None):
    try:
        if part.format in ("hecz", "hemz"):
            mesh, info = read_component(part.data)
            # Match the viewport's edge budget without materializing a large edge table.
            edges = {}
            if len(mesh.faces) <= 16_666 and len(mesh.edges_unique) <= 25_000:
                edges = {i: Edge(i, mesh.vertices[e], True) for i, e in enumerate(mesh.edges_unique, 1)}
            return Geometry(mesh, np.arange(1, len(mesh.faces)+1), edges, kinematics=info)
        if part.format == "stl":
            mesh = trimesh.load_mesh(BytesIO(part.data), file_type="stl")
            if mesh.is_empty or not np.isfinite(mesh.vertices).all():
                raise ValueError("无有效 STL 三角形")
            edges = {i: Edge(i, mesh.vertices[e], True) for i, e in enumerate(mesh.edges_unique, 1)}
            return Geometry(mesh, np.arange(1, len(mesh.faces)+1), edges)
        if part.format in ("step", "stp"):
            reader, kind = STEPControl_Reader(), "STEP"
            if progress:
                progress(f"读取 {part.name} · {len(part.data)/1e6:.1f} MB")
            if reader.ReadStream("source.step", BytesIO(part.data)) != IFSelect_RetDone:
                raise ValueError("STEP 读取失败")
            if progress:
                progress("转换 STEP 根节点")
            if not reader.TransferRoots():
                raise ValueError("STEP 读取失败")
        elif part.format in ("igs", "iges"):
            reader, kind = IGESControl_Reader(), "IGES"
            with TemporaryDirectory() as folder:
                filename = Path(folder)/"source.iges"
                filename.write_bytes(part.data)
                if reader.ReadFile(str(filename)) != IFSelect_RetDone or not reader.TransferRoots():
                    raise ValueError("IGES 读取失败")
        else:
            raise ValueError("仅支持 STEP / STP / IGES / IGS / STL / HECZ / HEMZ")
        geometry = tessellate(reader.OneShape(), source_format=kind, gap_mm=gap_mm, progress=progress)
        if not np.isfinite(geometry.mesh.vertices).all():
            raise ValueError(f"{kind} 顶点含非有限数值")
        return geometry
    except WeldError:
        raise
    except Exception as exc:
        raise WeldError("ERR_CAD", f"{part.name} · {exc}") from exc


def import_part(filename, *, gap_mm=.01, progress=None):
    path = Path(filename)
    fmt = path.suffix.lower().lstrip(".")
    with path.open("rb") as source:
        data = source.read(MAX_COMPONENT_BYTES+1) if fmt in ("hecz", "hemz") else source.read()
    part = Workpiece(path.name, fmt, data)
    return part, read_geometry(part, gap_mm=gap_mm, progress=progress)


def import_assembly(filename):
    from .xcaf import import_assembly as load
    return load(filename)


def read_assembly(data, name):
    from .xcaf import read_assembly as load
    return load(data, name)
