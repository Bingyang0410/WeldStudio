"""OpenCASCADE shape, topology indices and matching render/collision geometry."""
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GeomAbs import GeomAbs_Plane, GeomAbs_Line
from OCP.IFSelect import IFSelect_RetDone
from OCP.IGESControl import IGESControl_Reader
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_SOLID, TopAbs_REVERSED
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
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

    def world_mesh(self, part):
        check_matrix(part.matrix)
        return self.mesh.copy().apply_transform(np.asarray(part.matrix).reshape(4, 4))


def _children(shape, kind):
    cursor = TopExp_Explorer(shape, kind)
    while cursor.More():
        yield cursor.Current()
        cursor.Next()


def _mesh_params(face_count, tolerance=None):
    if tolerance is not None:
        return tolerance, .25, 65
    if face_count > 8000:
        return 1.0, .5, 9
    if face_count > 2000:
        return .4, .4, 17
    return .15, .25, 65


def tessellate(shape, tolerance=None, *, angular=None, curve_samples=None, source_format="STEP"):
    face_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)
    tol, def_ang, def_samples = _mesh_params(face_map.Extent(), tolerance)
    ang = def_ang if angular is None else angular
    samples = def_samples if curve_samples is None else curve_samples
    mesher = BRepMesh_IncrementalMesh(shape, tol, False, ang, True)
    if not mesher.IsDone():
        raise WeldError("ERR_CAD", f"{source_format} 三角化失败")
    index = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, index)
    edges, faces = {}, {}
    for i in range(1, index.Extent()+1):
        edge = TopoDS.Edge_s(index.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        curve = BRepAdaptor_Curve(edge)
        first, last = curve.FirstParameter(), curve.LastParameter()
        if not (np.isfinite(first) and np.isfinite(last)):
            continue
        linear = curve.GetType() == GeomAbs_Line
        params = np.linspace(first, last, 2 if linear else samples)
        edges[i] = Edge(i, np.array([curve.Value(t).Coord() for t in params]), linear, edge)
    ids, vert_blocks, cell_blocks = [], [], []
    vert_offset, skipped = 0, 0
    for i, item in enumerate(_children(shape, TopAbs_FACE), 1):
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
        normal = None
        if surface.GetType() == GeomAbs_Plane:
            normal = np.array(surface.Plane().Axis().Direction().Coord())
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
    return Geometry(mesh, np.array(ids), edges, faces, solids, shape, skipped_faces=skipped)


def read_geometry(part):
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
        elif part.format in ("igs", "iges"):
            reader, kind = IGESControl_Reader(), "IGES"
        else:
            raise ValueError("仅支持 STEP / STP / IGES / IGS / STL / HECZ / HEMZ")
        with TemporaryDirectory() as folder:
            filename = Path(folder)/f"source.{kind.lower()}"
            filename.write_bytes(part.data)
            if reader.ReadFile(str(filename)) != IFSelect_RetDone or not reader.TransferRoots():
                raise ValueError(f"{kind} 读取失败")
        geometry = tessellate(reader.OneShape(), source_format=kind)
        if not np.isfinite(geometry.mesh.vertices).all():
            raise ValueError(f"{kind} 顶点含非有限数值")
        return geometry
    except WeldError:
        raise
    except Exception as exc:
        raise WeldError("ERR_CAD", f"{part.name} · {exc}") from exc


def import_part(filename):
    path = Path(filename)
    fmt = path.suffix.lower().lstrip(".")
    with path.open("rb") as source:
        data = source.read(MAX_COMPONENT_BYTES+1) if fmt in ("hecz", "hemz") else source.read()
    part = Workpiece(path.name, fmt, data)
    return part, read_geometry(part)


def import_assembly(filename):
    from .xcaf import import_assembly as load
    return load(filename)


def read_assembly(data, name):
    from .xcaf import read_assembly as load
    return load(data, name)
