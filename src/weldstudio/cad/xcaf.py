"""XCAF occurrence tree with world placements and independent local STEP payloads."""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TCollection import TCollection_AsciiString, TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label, TDF_LabelSequence, TDF_Tool
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp
from OCP.TopLoc import TopLoc_Location
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.XCAFDoc import XCAFDoc_DocumentTool

from weldstudio.core.models import IDENTITY, WeldError, Workpiece
from weldstudio.core.schema import check_matrix
from .importer import Geometry, _mesh_params, read_geometry, tessellate


@dataclass(frozen=True)
class AssemblyNode:
    name: str
    path: tuple[str, ...]
    matrix: tuple[float, ...]
    children: tuple["AssemblyNode", ...] = ()
    part_id: str | None = None

    @property
    def is_leaf(self):
        return not self.children


def _matrix(loc):
    transform = loc.Transformation()
    matrix = tuple(transform.Value(i, j) for i in range(1, 4) for j in range(1, 5)) + IDENTITY[12:]
    check_matrix(matrix)
    return matrix


def _name(label):
    value = TDataStd_Name()
    if label.FindAttribute(TDataStd_Name.GetID_s(), value):
        return value.Get().ToExtString().strip()
    return ""


def _step(shape):
    writer = STEPControl_Writer()
    stream = BytesIO()
    if (writer.Transfer(shape, STEPControl_AsIs) != IFSelect_RetDone or
            writer.WriteStream(stream) != IFSelect_RetDone):
        raise WeldError("ERR_CAD", "无法生成独立 STEP 组件")
    return stream.getvalue()


def _entry(label):
    out = TCollection_AsciiString()
    TDF_Tool.Entry_s(label, out)
    return out.ToCString()


def _face_count(shape):
    face_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)
    return face_map.Extent()


def read_assembly(data: bytes, name: str) -> tuple[list[Workpiece], dict[str, Geometry], AssemblyNode]:
    """Return one part per occurrence. Paths are names from root to occurrence."""
    parts, geometries = [], {}
    doc = TDocStd_Document(TCollection_ExtendedString("BinXCAF"))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    def_cache: dict[str, tuple[bytes, Geometry] | None] = {}
    mesh_cfg: tuple[float | None, float | None, int | None] = (None, None, None)

    def children(labels, parent, path):
        nodes, names = [], set()
        for i in range(1, labels.Length()+1):
            instance = labels.Value(i)
            definition = TDF_Label()
            ref = tool.GetReferredShape_s(instance, definition)
            if not ref:
                definition = instance
            title = _name(instance)
            if not title or title.isdigit() or title.startswith("=>"):
                title = _name(definition) or title
            if not title or title.startswith("Open CASCADE STEP translator"):
                title = f"part_{i}" if path else Path(name).stem
            # Repeated component names are legitimate, even among siblings.
            key = title
            suffix = 1
            while key in names:
                suffix += 1
                key = f"{title}[{suffix}]"
            names.add(key)
            full = (*path, key)
            loc = parent.Multiplied(tool.GetLocation_s(instance))
            if ref:
                loc = loc.Multiplied(tool.GetLocation_s(definition))
            matrix = _matrix(loc)
            sub = TDF_LabelSequence()
            tool.GetComponents_s(definition, sub)
            if sub.Length():
                sub_nodes = children(sub, loc, full)
                if sub_nodes:
                    nodes.append(AssemblyNode(title, full, matrix, sub_nodes))
            else:
                def_key = _entry(definition)
                if def_key not in def_cache:
                    shape = tool.GetShape_s(definition).Located(TopLoc_Location())
                    if shape.IsNull() or _face_count(shape) == 0:
                        def_cache[def_key] = None
                    else:
                        try:
                            tol, ang, samples = mesh_cfg
                            geo = tessellate(shape, tolerance=tol, angular=ang, curve_samples=samples, gap_mm=.01)
                            def_cache[def_key] = (_step(shape), geo)
                        except WeldError as exc:
                            if exc.detail == "STEP 无有效曲面":
                                def_cache[def_key] = None
                            else:
                                raise
                cached = def_cache[def_key]
                if cached is None:
                    continue
                step_bytes, geo = cached
                part = Workpiece(title, "step", step_bytes, matrix)
                parts.append(part)
                geometries[part.id] = geo
                nodes.append(AssemblyNode(title, full, matrix, part_id=part.id))
        return tuple(nodes)

    try:
        reader = STEPCAFControl_Reader()
        reader.SetNameMode(True)
        roots = TDF_LabelSequence()
        if reader.ReadStream("assembly.step", BytesIO(data)) == IFSelect_RetDone and reader.Transfer(doc):
            tool.GetFreeShapes(roots)
        if not roots.Length():
            part = Workpiece(name, "step", data)
            root = AssemblyNode(name, (name,), IDENTITY, part_id=part.id)
            return [part], {part.id: read_geometry(part)}, root
        total_faces = sum(_face_count(tool.GetShape_s(roots.Value(i))) for i in range(1, roots.Length()+1))
        if total_faces > 2000:
            mesh_cfg = _mesh_params(total_faces, None)
        base = Path(name).stem
        nodes = children(roots, TopLoc_Location(), () if roots.Length() == 1 else (base,))
        if not parts:
            raise WeldError("ERR_CAD", "STEP 无有效曲面")
        root = nodes[0] if len(nodes) == 1 else AssemblyNode(base, (base,), IDENTITY, nodes)
        return parts, geometries, root
    except WeldError:
        raise
    except Exception as exc:
        raise WeldError("ERR_CAD", f"{name} · {exc}") from exc


def import_assembly(filename):
    path = Path(filename)
    return read_assembly(path.read_bytes(), path.name)
