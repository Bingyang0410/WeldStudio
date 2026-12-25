"""OCCT topology verification with per-type stable, one-based subshape numbers."""
from dataclasses import dataclass

from OCP.BRepCheck import BRepCheck_Analyzer, BRepCheck_NoError
from OCP.TopAbs import (TopAbs_SOLID, TopAbs_SHELL, TopAbs_FACE, TopAbs_WIRE,
                        TopAbs_EDGE, TopAbs_VERTEX)
from OCP.TopExp import TopExp
from OCP.TopTools import TopTools_IndexedMapOfShape


_GUIDANCE = {
    "BRepCheck_InvalidPointOnCurve": "顶点偏离曲线，请核对端点位置与曲线参数",
    "BRepCheck_InvalidPolygonOnTriangulation": "网格边界与曲线不符，请核对顶点公差并重新网格化",
    "BRepCheck_NotClosed": "轮廓或壳体未闭合，请补齐缺边或修正间隙",
    "BRepCheck_UnorientableShape": "无法一致定向，请检查边界和曲面方向",
    "BRepCheck_SelfIntersectingWire": "线框自交，请拆分交叉边并重建轮廓",
    "BRepCheck_InvalidCurveOnSurface": "曲面参数线偏离边界，请重建参数线",
    "BRepCheck_InvalidSameParameterFlag": "边界参数不一致，请修复曲线参数化",
    "BRepCheck_InvalidImbricationOfWires": "内外环嵌套异常，请核对线框层次",
}


@dataclass(frozen=True)
class Issue:
    subshape: str
    reason: str
    context: str = ""
    advice: str = ""

    def __post_init__(self):
        if not self.advice:
            reason = _GUIDANCE.get(self.reason, "请修复该子形状")
            object.__setattr__(self, "advice", reason+"，复检通过后重新识缝与规划。")


def shape_map(shape, kind):
    items = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, kind, items)
    return items


def _errors(statuses):
    # The binding builds an iterator type on each traversal. Most lists have
    # one NoError entry, so use the constant-cost accessor in that case.
    if statuses.Size() == 1:
        code = statuses.First()
        return () if code == BRepCheck_NoError else (code,)
    return tuple(s for s in statuses if s != BRepCheck_NoError)


def check_shape(shape):
    """Include context-dependent failures such as a p-curve invalid on one face."""
    analyzer = BRepCheck_Analyzer(shape)
    if analyzer.IsValid():
        return ()
    maps = {kind: shape_map(shape, kind) for kind in
            (TopAbs_SOLID, TopAbs_SHELL, TopAbs_FACE, TopAbs_WIRE, TopAbs_EDGE, TopAbs_VERTEX)}

    def key(item):
        kind = item.ShapeType()
        index = maps[kind].FindIndex(item) if kind in maps else 0
        return f"{kind.name.removeprefix('TopAbs_')}#{index}"

    issues = set()
    for items in maps.values():
        for index in range(1, items.Extent()+1):
            item = items.FindKey(index)
            result = analyzer.Result(item)
            if result is None:
                continue
            for status in _errors(result.Status()):
                issues.add(Issue(key(item), status.name))
            result.InitContextIterator()
            while result.MoreShapeInContext():
                for status in _errors(result.StatusOnShape()):
                    issues.add(Issue(key(item), status.name, key(result.ContextualShape())))
                result.NextShapeInContext()
    if not issues:
        issues.add(Issue("ROOT", "BRepCheck_InvalidShape"))
    return tuple(sorted(issues, key=lambda i: (i.subshape, i.context, i.reason)))


def welding_gate(geometry):
    """Reject invalid B-reps before seam detection with actionable diagnostics.

    Mesh-only assets have no OCCT shape and retain their established behavior.
    """
    shape = getattr(geometry, "shape", None)
    if shape is None:
        return ()
    issues = check_shape(shape)
    if issues:
        from weldstudio.core.models import WeldError
        details = "; ".join(
            f"{i.subshape} {i.reason}。{i.advice}" +
            (f"（上下文 {i.context}）" if i.context else "")
            for i in issues
        )
        raise WeldError("ERR_CAD_VALIDATION",
                        f"识缝前 BRepCheck 校验未通过，共 {len(issues)} 项。{details}")
    return ()
