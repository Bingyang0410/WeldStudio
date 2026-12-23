"""Closed JSON schemas plus rigid-body, identity and reference constraints."""
from math import dist, hypot, isfinite
from numbers import Real

from jsonschema import Draft202012Validator

from .models import KINDS, DEFAULT, WeldError


def obj(**fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def array(item, n=0, limit=1000000):
    return dict(type="array", items=item, minItems=n, maxItems=limit)


def num(lo=-1e9, hi=1e9):
    return dict(type="number", minimum=lo, maximum=hi)


text = dict(type="string", pattern=r"\S", maxLength=256)
key = dict(type="string", pattern="^[a-zA-Z0-9_-]{1,64}$")
boolean = dict(type="boolean")
vec = array(num(), 3, 3)
matrix = array(num(), 16, 16)
work, travel = num(0, 90), num(-85, 85)
part = obj(id=key, name=text, format=dict(enum=["step", "stp", "stl"]), matrix=matrix,
           visible=boolean, file=text, sha256=dict(type="string", pattern="^[a-f0-9]{64}$"))
point = obj(xyz=vec, direction=vec, groove_angle_deg=num(0, 180))
weld = obj(id=key, name=text, group=text, points=array(point, 2), approach_dir=vec,
           part_id={"anyOf": [key, dict(type="null")]}, settings=obj(**dict.fromkeys(KINDS, text)),
           work_angle_deg=work, travel_angle_deg=travel)
process = obj(name=text, kind=dict(enum=list(KINDS)), voltage_v=num(0), current_a=num(0),
              speed_mm_s=num(.001), arc_start_s=num(0), arc_end_s=num(0), weave=boolean)
SCHEMAS = {
    "project.json": obj(schema=dict(const="weldstudio/1"), name=text, units=dict(const="mm"),
                        angleUnits=dict(const="deg"), parts=array(part, limit=1000)),
    "welds.json": array(weld), "settings.json": array(process),
    "cell.json": obj(length_mm=num(40, 2000), nozzle_radius_mm=num(.1, 200),
                     body_radius_mm=num(.1, 300), stickout_clearance_mm=num(0, 300),
                     work_angle_deg=work, travel_angle_deg=travel, tcp_matrix=matrix)
}


def check_matrix(m):
    def dot(a, b):
        return sum(x*y for x, y in zip(a, b))

    if (not isinstance(m, (list, tuple)) or len(m) != 16
            or any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in m)
            or tuple(m[12:]) != (0, 0, 0, 1)):
        raise WeldError("ERR_INVALID_MATRIX", "需要行主序 4×4 齐次矩阵")
    a, b, c = m[:3], m[4:7], m[8:11]
    cross = [a[i-2]*b[i-1] - a[i-1]*b[i-2] for i in range(3)]
    if (abs(dot(a, b)) > 1e-6 or dist(cross, c) > 1e-6
            or any(abs(hypot(*v)-1) > 1e-6 for v in (a, b, c))):
        raise WeldError("ERR_INVALID_MATRIX", "旋转块必须为正交右手系")


def validate(docs):
    for file, schema in SCHEMAS.items():
        error = next(Draft202012Validator(schema).iter_errors(docs[file]), None)
        if error:
            code = "ERR_INVALID_MATRIX" if {"matrix", "tcp_matrix"} & set(error.path) else "ERR_SCHEMA"
            raise WeldError(code, f"{file} {error.json_path} {error.message[:150]}")
    check_matrix(docs["cell.json"]["tcp_matrix"])
    parts = set()
    for p in docs["project.json"]["parts"]:
        check_matrix(p["matrix"])
        if p["id"] in parts or p["file"] != f"parts/{p['id']}.{p['format']}":
            raise WeldError("ERR_SCHEMA", "部件路径或 ID 冲突")
        parts.add(p["id"])
    names = [(s["kind"], s["name"]) for s in docs["settings.json"]]
    if len(set(names)) != len(names) or any((k, DEFAULT) not in names for k in KINDS):
        raise WeldError("ERR_SETTING", "重复设置或缺少默认设置")
    ids = set()
    for w in docs["welds.json"]:
        if w["part_id"] is not None and w["part_id"] not in parts:
            raise WeldError("ERR_MISSING_PART", w["part_id"])
        if w["id"] in ids or not set(w["settings"].items()).issubset(names):
            raise WeldError("ERR_SCHEMA", "重复焊缝 ID 或无效工艺引用")
        ids.add(w["id"])
        pts = w["points"]
        if any(dist(a["xyz"], b["xyz"]) < 1e-8 for a, b in zip(pts, pts[1:])):
            raise WeldError("ERR_SCHEMA", "零长焊段")
        if any(abs(hypot(*v)-1) > 1e-6 for v in [w["approach_dir"], *(p["direction"] for p in pts)]):
            raise WeldError("ERR_DIRECTION", w["name"])
