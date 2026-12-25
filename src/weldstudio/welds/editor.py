"""Arc-length edits on world-space weld polylines. Source seams are never mutated."""
from copy import deepcopy
from dataclasses import replace
from math import acos, degrees, dist, isfinite
from numbers import Real

from weldstudio.core.models import WeldError, WeldPoint, WeldSeam, uid, unit


def _require(valid, message):
    if not valid:
        raise WeldError("ERR_WELD_EDIT", message)


def _number(value):
    _require(isinstance(value, Real) and not isinstance(value, bool) and isfinite(value), "需要有限数值")
    return float(value)


def _name(value):
    _require(isinstance(value, str) and 0 < len(value.strip()) <= 256, "名称应为 1–256 个字符")
    return value.strip()


def _unit(vector):
    try:
        return unit(vector)
    except WeldError as exc:
        raise WeldError("ERR_WELD_EDIT", "方向退化或插值方向相反") from exc


def _lengths(weld):
    _require(isinstance(weld, WeldSeam) and len(weld.points) >= 2, "请选择有效焊缝")
    _require(not weld.needs_recompute, "关联部件已移动，请先重新识缝")
    positions = [0.]
    for a, b in zip(weld.points, weld.points[1:]):
        step = dist(a.xyz, b.xyz)
        _require(isfinite(step) and step >= 1e-8, "焊段过短或坐标无效")
        positions.append(positions[-1]+step)
    return positions


def _at(weld, positions, s):
    for i, end in enumerate(positions):
        if abs(s-end) < 1e-8:
            return deepcopy(weld.points[i])
        if s < end:
            a, b = weld.points[i-1:i+1]
            t = (s-positions[i-1])/(end-positions[i-1])

            def mix(x, y):
                return tuple(u+t*(v-u) for u, v in zip(x, y, strict=True))

            local = None
            if a.approach_dir is not None or b.approach_dir is not None:
                local = _unit(mix(a.approach_dir or weld.approach_dir, b.approach_dir or weld.approach_dir))
            return WeldPoint(mix(a.xyz, b.xyz), _unit(mix(a.direction, b.direction)),
                             (1-t)*a.groove_angle_deg + t*b.groove_angle_deg, local)
    raise WeldError("ERR_WELD_EDIT", "弧长超出范围")


def _section(weld, positions, start, end, name):
    points = [_at(weld, positions, start)]
    points.extend(deepcopy(p) for p, s in zip(weld.points, positions) if start+1e-8 <= s <= end-1e-8)
    points.append(_at(weld, positions, end))
    result = replace(weld, id=uid(), name=_name(name), points=points, settings=weld.settings.copy())
    _require(abs(_lengths(result)[-1]-(end-start)) <= 1e-6, "弧长精度不足")
    return result


def split_weld(weld, distance_mm=None, *, fraction=None, names=None) -> tuple[WeldSeam, WeldSeam]:
    positions = _lengths(weld)
    length = positions[-1]
    _require(distance_mm is None or fraction is None, "弧长与比例只能指定一个")
    if distance_mm is None:
        distance_mm = length*(.5 if fraction is None else _number(fraction))
    s = _number(distance_mm)
    _require(0 < s < length, "拆分点须在焊缝内部")
    if names is None:
        names = (weld.name[:254]+"-1", weld.name[:254]+"-2")
    _require(isinstance(names, (tuple, list)) and len(names) == 2 and _name(names[0]) != _name(names[1]),
             "须指定两个不同的名称")
    return (_section(weld, positions, 0., s, names[0]),
            _section(weld, positions, s, length, names[1]))


def trim_weld(weld, start_mm=0., end_mm=0.) -> WeldSeam:
    positions = _lengths(weld)
    start, end = _number(start_mm), _number(end_mm)
    _require(min(start, end) >= 0 and positions[-1]-start-end > 1e-3, "端剪量须非负，剩余长度须大于 0.001 mm")
    return _section(weld, positions, start, positions[-1]-end, weld.name)


def _tangent(a, b):
    return _unit(tuple(y-x for x, y in zip(a.xyz, b.xyz)))


def join_welds(first, second, *, max_gap_mm=5., max_angle_deg=35., name=None) -> WeldSeam:
    """Choose the closest admissible end pair and bridge any nonzero gap once."""
    _lengths(first)
    _lengths(second)
    _require(first.id != second.id, "不能与自身合并")
    _require(first.enabled == second.enabled, "请先统一两条焊缝的启用状态")
    gap, angle = _number(max_gap_mm), _number(max_angle_deg)
    _require(gap >= 0 and 0 <= angle <= 180, "间距须非负，夹角须在 0–180°")
    candidates = []
    for reverse_a in (False, True):
        a = first.points[:2][::-1] if reverse_a else first.points[-2:]
        for reverse_b in (False, True):
            b = second.points[-2:][::-1] if reverse_b else second.points[:2]
            distance = dist(a[-1].xyz, b[0].xyz)
            dot = sum(x*y for x, y in zip(_tangent(*a), _tangent(*b)))
            turn = degrees(acos(max(-1., min(1., dot))))
            if distance <= gap+1e-9 and turn <= angle+1e-9:
                candidates.append((distance, turn, reverse_a, reverse_b))
    _require(candidates, "端点距离或衔接夹角超出上限")
    distance, _, reverse_a, reverse_b = min(candidates)
    left, right = deepcopy(first), deepcopy(second)
    if reverse_a:
        left.flip()
    if reverse_b:
        right.flip()
    # Curved roots require a local approach at every point, including a joined straight section.
    if (left.approach_dir != right.approach_dir or
            any(p.approach_dir is not None for w in (left, right) for p in w.points)):
        for w in (left, right):
            for point in w.points:
                point.approach_dir = point.approach_dir or w.approach_dir
    refs = tuple(dict.fromkeys(ref for w in (left, right) for ref in (w.part_id, *w.part_ids) if ref))
    left.points.extend(right.points[1:] if distance < 1e-8 else right.points)
    return replace(left, id=uid(), name=_name(first.name if name is None else name),
                   robot_id=left.robot_id if left.robot_id == right.robot_id else None,
                   part_id=refs[0] if refs else None, part_ids=refs)
