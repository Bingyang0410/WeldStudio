"""Copy-on-repair for millimetre OCCT shapes. No file writes or model-specific rules."""
from dataclasses import dataclass
from math import isfinite
from time import perf_counter

from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakePolygon
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepTools import BRepTools_WireExplorer
from OCP.GeomAbs import GeomAbs_Line
from OCP.GProp import GProp_GProps
from OCP.ShapeBuild import ShapeBuild_ReShape
from OCP.ShapeFix import ShapeFix_Face
from OCP.TopAbs import (TopAbs_COMPOUND, TopAbs_FACE, TopAbs_FORWARD,
                        TopAbs_SHELL, TopAbs_SOLID, TopAbs_WIRE)
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Iterator

from weldstudio.core.models import WeldError
from .importer import _children, _mesh_params, _sew, _volume
from .validation import Issue, check_shape, shape_map


@dataclass(frozen=True)
class RepairResult:
    shape: object
    issues: tuple[Issue, ...]
    stages: tuple[dict, ...]
    gap_mm: float
    restored: int
    inverted: int

    @property
    def valid(self):
        return not self.issues


def _compound(items):
    if len(items) == 1:
        return items[0]
    result, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(result)
    for shape in items:
        builder.Add(result, shape)
    return result


def _rewrite(shape, visit):
    """Preserve occurrence boundaries. Never sew across separate assembly children."""
    if shape.ShapeType() != TopAbs_COMPOUND:
        return visit(shape)
    children = []
    cursor = TopoDS_Iterator(shape)
    while cursor.More():
        children.append(_rewrite(cursor.Value(), visit))
        cursor.Next()
    return visit(_compound(children))


def _sew_open(shape, gap):
    recovered = 0

    def visit(item):
        nonlocal recovered
        if item.ShapeType() == TopAbs_SHELL:
            if item.NbChildren() > 1 or BRep_Tool.IsClosed_s(item):
                made, rest = _sew([item], gap_mm=gap)
                recovered += len(made)
                return _compound(made+rest) if made or rest else item
        elif item.ShapeType() == TopAbs_COMPOUND:
            cursor = TopoDS_Iterator(item)
            free, keep = [], []
            while cursor.More():
                child = cursor.Value()
                if (child.ShapeType() == TopAbs_FACE or
                        (child.ShapeType() == TopAbs_SHELL and not BRep_Tool.IsClosed_s(child))):
                    free.append(child)
                else:
                    keep.append(child)
                cursor.Next()
            if len(free) > 1:
                made, rest = _sew(free, cut=False, gap_mm=gap)
                if len(rest) > 1:
                    extra, rest = _sew(rest, gap_mm=gap)
                    made.extend(extra)
                if made or rest:
                    recovered += len(made)
                    return _compound(keep+made+rest)
        return item

    result = _rewrite(shape, visit)
    if sum(1 for _ in _children(result, TopAbs_FACE)) < sum(1 for _ in _children(shape, TopAbs_FACE)):
        raise WeldError("ERR_CAD", "缝合会丢失原始面，已停止。请检查重合面或减小缝合间隙。")
    return result, recovered


def _wire_edges(wire, face=None):
    it = BRepTools_WireExplorer(wire, face) if face is not None else BRepTools_WireExplorer(wire)
    edges = []
    while it.More():
        edges.append(it.Current())
        it.Next()
    return edges if len(edges) == wire.NbChildren() else []


def _length(edge):
    props = GProp_GProps()
    BRepGProp.LinearProperties_s(edge, props)
    return props.Mass()


def _reseed(face, context):
    # On touching loops a microscopic first edge can give the UV classifier
    # an ambiguous inside sample. Cyclic permutation preserves every exact edge.
    face = TopoDS.Face_s(face.Oriented(TopAbs_FORWARD))
    builder = BRep_Builder()
    changes = []
    for w in _children(face, TopAbs_WIRE):
        wire = TopoDS.Wire_s(w)
        edges = _wire_edges(wire, face)
        if not edges or not BRep_Tool.IsClosed_s(wire):
            continue
        lengths = list(map(_length, edges))
        start = lengths.index(max(lengths))
        if not start:
            continue
        new = wire.EmptyCopied()
        for e in edges[start:]+edges[:start]:
            builder.Add(new, e)
        new.Closed(True)
        changes.append((wire, new))
    if changes:
        local = ShapeBuild_ReShape()
        for old, new in changes:
            local.Replace(old, new)
        if BRepCheck_Analyzer(local.Apply(face)).IsValid():
            for old, new in changes:
                context.Replace(old, new)
            return True
    return False


def _fix_faces(shape, gap, progress):
    context = ShapeBuild_ReShape()
    index = shape_map(shape, TopAbs_FACE)
    count = index.Extent()
    analyzer = BRepCheck_Analyzer(shape)
    fixed = reseeded = 0
    for i in range(1, count+1):
        if i == 1 or i % 1000 == 0 or i == count:
            progress(f"逐面检查 {i}/{count}")
        face = TopoDS.Face_s(index.FindKey(i))
        # Healing an already valid trim can open shared edges on its neighbour.
        if analyzer.IsValid(face):
            continue
        fixer = ShapeFix_Face(face)
        fixer.SetContext(context)
        fixer.SetPrecision(min(1e-6, gap))
        fixer.SetMaxTolerance(gap)
        if fixer.Perform():
            changed = fixer.Result()
            if not changed.IsNull() and not changed.IsSame(face):
                context.Replace(face, changed)
            fixed += 1
        elif face.NbChildren() > 1 and _reseed(face, context):
            reseeded += 1
    return context.Apply(shape), count, fixed, reseeded


def _orient(shape):
    changed = 0

    def visit(item):
        nonlocal changed
        if item.ShapeType() == TopAbs_SOLID and _volume(item) < 0:
            item = item.Reversed()
            if not _volume(item) > 0:
                raise WeldError("ERR_CAD", "负体积实体翻转失败，请检查壳体。")
            changed += 1
        return item

    return _rewrite(shape, visit), changed


def close_polygon(wire, gap_mm):
    """Only bridge a short closing gap on a free polygon. Never chord a curve."""
    if BRep_Tool.IsClosed_s(wire):
        return wire
    edges = _wire_edges(wire)
    if len(edges) < 2 or any(BRepAdaptor_Curve(e).GetType() != GeomAbs_Line for e in edges):
        return None
    vertices = [TopExp.FirstVertex_s(e, True) for e in edges]+[TopExp.LastVertex_s(edges[-1], True)]
    if BRep_Tool.Pnt_s(vertices[0]).Distance(BRep_Tool.Pnt_s(vertices[-1])) > gap_mm:
        return None
    poly = BRepBuilderAPI_MakePolygon()
    for vertex in vertices:
        poly.Add(vertex)
    poly.Close()
    if poly.IsDone() and BRep_Tool.IsClosed_s(poly.Wire()):
        return poly.Wire()
    return None


def _close_free_wires(shape, gap):
    context, failures = ShapeBuild_ReShape(), []
    index = shape_map(shape, TopAbs_WIRE)
    fixed = 0
    for item in _children(shape, TopAbs_WIRE, TopAbs_FACE):
        wire = TopoDS.Wire_s(item)
        if BRep_Tool.IsClosed_s(wire):
            continue
        new = close_polygon(wire, gap)
        if new is None:
            failures.append(Issue(f"WIRE#{index.FindIndex(wire)}", "CAD_OPEN_CONTOUR",
                                  advice="轮廓未闭合，请修正端点或曲线并复检。"))
        else:
            context.Replace(wire, new)
            fixed += 1
    return context.Apply(shape), fixed, failures


def repair_shape(shape, *, gap_mm=.01, progress=None, tolerance=None, angular=None):
    if not isfinite(gap_mm) or gap_mm < 1e-7:
        raise WeldError("ERR_CAD", "缝合间隙必须为有限毫米值且不小于 1e-7 mm")
    if shape is None or shape.IsNull():
        raise WeldError("ERR_CAD", "无法修复空形状")
    notify = progress if progress is not None else lambda message: None
    stages = []
    mark = perf_counter()

    def record(stage, message, **numbers):
        nonlocal mark
        now = perf_counter()
        stages.append(dict(stage=stage, message=message, seconds=now-mark, **numbers))
        mark = now
        notify(message)

    notify("建立独立的拓扑与几何副本")
    work = BRepBuilderAPI_Copy(shape, True, False).Shape()
    record("copy", f"副本已建立，开始缝合，间隙 {gap_mm:g} mm")
    work, restored = _sew_open(work, gap_mm)
    record("sew", f"缝合完成，恢复 {restored} 个实体，开始面检查", restored=restored)
    work, count, fixed, reordered = _fix_faces(work, gap_mm, notify)
    record("faces", f"检查 {count} 个面，面修复 {fixed}，线框起点调整 {reordered}",
           checked=count, fixed=fixed, reordered=reordered)
    work, inverted = _orient(work)
    record("normals", f"法向发现问题，翻转 {inverted} 个实体" if inverted else "法向无变化", inverted=inverted)
    work, closed, pending = _close_free_wires(work, gap_mm)
    record("contours", f"闭合 {closed} 个自由轮廓，剩余 {len(pending)} 个未闭合", closed=closed)
    tol, default_angle, _ = _mesh_params(count, tolerance)
    notify("重新生成三角网格")
    mesh = BRepMesh_IncrementalMesh(work, tol, False, angular or default_angle, True)
    if not mesh.IsDone():
        pending.append(Issue("ROOT", "CAD_MESH_FAILED"))
    record("mesh", "网格化完成，开始 BRepCheck 复检" if mesh.IsDone() else "网格化失败，继续诊断")
    issues = (*check_shape(work), *pending)
    record("recheck", f"复检剩余 {len(issues)} 项问题" if issues else "复检通过", remaining=len(issues))
    # One bounded retry on a clean copy. Do not loosen the source tolerances
    # or accept fewer diagnostics by deleting topology.
    if issues and not pending:
        mesh_only = all(i.reason == "BRepCheck_InvalidPolygonOnTriangulation" for i in issues)
        if not mesh_only:
            return RepairResult(work, issues, tuple(stages), gap_mm, restored, inverted)
        notify("细化网格并复检")
        trial = BRepBuilderAPI_Copy(work, True, False).Shape()
        retry = BRepMesh_IncrementalMesh(trial, tol/2 if mesh_only else tol, False,
                                         angular or default_angle, True)
        errors = check_shape(trial)
        improved = (retry.IsDone() and len(errors) < len(issues)
                    and shape_map(trial, TopAbs_FACE).Extent() == count
                    and shape_map(trial, TopAbs_SOLID).Extent() == shape_map(work, TopAbs_SOLID).Extent()
                    and {i.reason for i in errors} <= {i.reason for i in issues})
        if improved:
            work, issues = trial, errors
        record("retry", f"二次复检后保留 {len(issues)} 项问题" if issues else "二次复检通过",
               accepted=improved, remaining=len(issues), trial_remaining=len(errors))
    return RepairResult(work, issues, tuple(stages), gap_mm, restored, inverted)
