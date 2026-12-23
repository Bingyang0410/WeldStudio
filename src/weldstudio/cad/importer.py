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
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE, TopAbs_SOLID, TopAbs_REVERSED
from OCP.TopExp import TopExp, TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_IndexedMapOfShape

from weldstudio.core.models import Workpiece, WeldError
from weldstudio.core.schema import check_matrix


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

    def world_mesh(self, part):
        check_matrix(part.matrix)
        return self.mesh.copy().apply_transform(np.asarray(part.matrix).reshape(4, 4))


def _children(shape, kind):
    cursor = TopExp_Explorer(shape, kind)
    while cursor.More():
        yield cursor.Current()
        cursor.Next()


def tessellate(shape, tolerance=.15):
    mesher = BRepMesh_IncrementalMesh(shape, tolerance, False, .25, False)
    if not mesher.IsDone():
        raise WeldError("ERR_CAD", "STEP 三角化失败")
    index = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_EDGE, index)
    edges, faces = {}, {}
    for i in range(1, index.Extent()+1):
        edge = TopoDS.Edge_s(index.FindKey(i))
        if BRep_Tool.Degenerated_s(edge):
            continue
        curve = BRepAdaptor_Curve(edge)
        linear = curve.GetType() == GeomAbs_Line
        params = np.linspace(curve.FirstParameter(), curve.LastParameter(), 2 if linear else 65)
        edges[i] = Edge(i, np.array([curve.Value(t).Coord() for t in params]), linear, edge)
    ids, triangles = [], []
    for i, item in enumerate(_children(shape, TopAbs_FACE), 1):
        face = TopoDS.Face_s(item)
        surface = BRepAdaptor_Surface(face)
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(face, loc)
        if tri is None or not tri.NbTriangles():
            raise WeldError("ERR_CAD", f"面 {i} 无三角化结果")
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
        triangles.append(tris)
    if not ids:
        raise WeldError("ERR_CAD", "STEP 无有效曲面")
    mesh = trimesh.Trimesh(np.vstack(triangles).reshape(-1, 3),
                           np.arange(len(ids)*3).reshape(-1, 3), process=False)
    mesh.merge_vertices()
    solids = [TopoDS.Solid_s(s) for s in _children(shape, TopAbs_SOLID)]
    return Geometry(mesh, np.array(ids), edges, faces, solids, shape)


def read_geometry(part):
    try:
        if part.format == "stl":
            mesh = trimesh.load_mesh(BytesIO(part.data), file_type="stl")
            if mesh.is_empty or not np.isfinite(mesh.vertices).all():
                raise ValueError("无有效 STL 三角形")
            edges = {i: Edge(i, mesh.vertices[e], True) for i, e in enumerate(mesh.edges_unique, 1)}
            return Geometry(mesh, np.arange(1, len(mesh.faces)+1), edges)
        if part.format not in ("step", "stp"):
            raise ValueError("仅支持 STEP / STP / STL")
        reader = STEPControl_Reader()
        with TemporaryDirectory() as folder:
            filename = Path(folder)/"source.step"
            filename.write_bytes(part.data)
            if reader.ReadFile(str(filename)) != IFSelect_RetDone or not reader.TransferRoots():
                raise ValueError("STEP 读取失败")
        return tessellate(reader.OneShape())
    except WeldError:
        raise
    except Exception as exc:
        raise WeldError("ERR_CAD", f"{part.name} · {exc}") from exc


def import_part(filename):
    path = Path(filename)
    part = Workpiece(path.name, path.suffix.lower().lstrip("."), path.read_bytes())
    return part, read_geometry(part)
