"""Closed JSON schemas plus rigid-body, identity and reference constraints."""
from math import dist, hypot, isfinite
from numbers import Real
import re

from jsonschema import Draft202012Validator

from .assets import COMPONENT_FORMATS, asset_path, require_asset
from .models import ANGLE_UNIT, LENGTH_UNIT, KINDS, DEFAULT, PHASES, WeldError


def obj(*, optional=(), **fields):
    return dict(type="object", properties=fields, required=[k for k in fields if k not in optional],
                additionalProperties=False)


def array(item, n=0, limit=1000000):
    return dict(type="array", items=item, minItems=n, maxItems=limit)


def num(lo=-1e9, hi=1e9):
    return dict(type="number", minimum=lo, maximum=hi)


text = dict(type="string", pattern=r"\S", maxLength=256)
key = dict(type="string", pattern="^[a-zA-Z0-9_-]{1,64}$")
nullable_id = {"anyOf": [key, dict(type="null")]}
boolean = dict(type="boolean")
vec = array(num(), 3, 3)
matrix = array(num(), 16, 16)
work, travel = num(0, 90), num(-85, 85)
part = obj(id=key, name=text, format=dict(enum=["step", "stp", "stl", "igs", "iges", "hecz", "hemz"]), matrix=matrix,
           visible=boolean, file=text, sha256=dict(type="string", pattern="^[a-f0-9]{64}$"))
point = obj(xyz=vec, direction=vec, groove_angle_deg=num(0, 180), approach_dir=vec,
            optional=("approach_dir",))
sense_point = obj(xyz=vec, normal=vec)
sensing = obj(mode=dict(enum=["contact", "laser", "both"]), points=array(sense_point, 0, 64),
              backoff_mm=num(0), travel_mm=num(0.001), enabled=boolean,
              optional=("points", "backoff_mm", "travel_mm", "enabled"))
weld = obj(id=key, name=text, group=text, points=array(point, 2), approach_dir=vec,
           part_id={"anyOf": [key, dict(type="null")]}, settings=obj(**dict.fromkeys(KINDS, text)),
           work_angle_deg=work, travel_angle_deg=travel, part_ids=dict(array(key), uniqueItems=True),
           needs_recompute=boolean, enabled=boolean, robot_id=nullable_id,
           sensing=sensing, optional=("part_ids", "needs_recompute", "enabled", "robot_id", "sensing"))
pass_fields = dict(lateral_offset_mm=num(), height_offset_mm=num(),
                   work_angle_delta_deg=num(-90, 90), travel_angle_delta_deg=num(-170, 170),
                   speed_mm_s={"anyOf": [num(.001), dict(type="null")]},
                   voltage_v={"anyOf": [num(0), dict(type="null")]},
                   current_a={"anyOf": [num(0), dict(type="null")]},
                   weave={"anyOf": [boolean, dict(type="null")]}, weave_width_mm=num(0), weave_pattern=dict(enum=["zigzag", "sinusoid", "circular", "straight"]),
                    weave_frequency_hz=num(0.1, 10), weave_dwell_s=num(0, 2), weave_shape_mm=num(0, 20))
pass_spec = obj(name=text, optional=tuple(pass_fields), **pass_fields)
process = obj(name=text, kind=dict(enum=list(KINDS)), voltage_v=num(0), current_a=num(0),
              speed_mm_s=num(.001), arc_start_s=num(0), arc_end_s=num(0), weave=boolean,
              passes=array(pass_spec), optional=("passes",))
setup = obj(id=key, name=text, part_matrices=dict(type="object", propertyNames=key, additionalProperties=matrix),
            weld_ids=dict(array(key), uniqueItems=True), flip_note=dict(type="string", maxLength=2048),
            source=dict(enum=["auto", "manual"]))
SCHEMAS = {
    "project.json": obj(schema=dict(const="weldstudio/1"), name=text, units=dict(const=LENGTH_UNIT),
                        angleUnits=dict(const=ANGLE_UNIT), parts=array(part, limit=1000),
                        setups=array(setup, limit=1000), active_setup_id=nullable_id,
                        project_id=key, daq_runs=array(obj(
                            run_ref=dict(type="string", pattern="^RUN-[0-9]{8}-[0-9]{6}-[a-f0-9]{12}$", maxLength=32),
                            manifest_sha256=dict(type="string", pattern="^[a-f0-9]{64}$", maxLength=64))),
                        optional=("setups", "active_setup_id", "project_id", "daq_runs")),
    "welds.json": array(weld), "settings.json": array(process),
    "cell.json": obj(length_mm=num(40, 2000), nozzle_radius_mm=num(.1, 200),
                     body_radius_mm=num(.1, 300), stickout_clearance_mm=num(0, 300),
                     work_angle_deg=work, travel_angle_deg=travel, tcp_matrix=matrix)
}


# SCHEMAS intentionally contains only the four required MVP-1 documents.
ROBOT_VERSION = "weldstudio/robot/1"
PROGRAM_VERSION = "weldstudio/program/1"
positive = dict(type="number", exclusiveMinimum=0, maximum=1e9)
asset = obj(path=text, size=dict(type="integer", minimum=1),
            sha256=dict(type="string", pattern="^[a-f0-9]{64}$"))
robot = obj(id=key, name=text, urdf_file=text, base_matrix=matrix, joint_zeros=array(num()))
axis = obj(kind=dict(enum=["revolute", "prismatic"]), axis_matrix=matrix,
           limit=array(num(), 2, 2), home=num(), soft_limit=array(num(), 2, 2), optional=("soft_limit",))
positioner = obj(id=key, kind=dict(enum=["turntable", "positioner_2axis", "linear_track"]),
                 placement=matrix, parent=nullable_id, axes=array(axis, 1), name=text, carries_robot=nullable_id,
                 min_saddle_gap_mm=positive, optional=("parent", "name", "carries_robot", "min_saddle_gap_mm"))
envelope = {"oneOf": [
    obj(kind=dict(const="box"), size_mm=array(positive, 3, 3)),
    obj(kind=dict(const="cylinder"), radius_mm=positive, height_mm=positive),
    obj(kind=dict(const="mesh"), path=text),
]}
fixture = obj(id=key, name=text, holds=dict(array(key), uniqueItems=True),
              placement=matrix, envelope=envelope)
segment = obj(id=key, phase=dict(enum=list(PHASES)), weld_id=nullable_id,
              joint_mode=dict(enum=["ik", "explicit"]), joints=array(num()),
              approach_mm=num(0), speed_mm_s=positive, process={"anyOf": [text, dict(type="null")]},
              pass_index=dict(type="integer", minimum=0),
              positioner_targets=dict(type="object", propertyNames=key, minProperties=1, maxProperties=1,
                                      additionalProperties=array(num(), 1, 2)),
              positioner_motion=obj(axis_id=key, start_deg=num(), end_deg=num(),
                                    smooth=dict(enum=["linear", "scurve"])),
              optional=("weld_id", "process", "pass_index", "positioner_targets", "positioner_motion"))
program = obj(id=key, robot_id=key, home_joints=array(num()), segments=array(segment))

ROBOT_SCHEMA = obj(**{"robot-schema": dict(const=ROBOT_VERSION)}, robots=array(robot),
                   positioners=array(positioner), fixtures=array(fixture), assets=array(asset))
PROGRAM_SCHEMA = obj(**{"program-schema": dict(const=PROGRAM_VERSION)}, programs=array(program))
EXTENSIONS = {
    "robot.json": ("robot-schema", {ROBOT_VERSION: ROBOT_SCHEMA}),
    "program.json": ("program-schema", {PROGRAM_VERSION: PROGRAM_SCHEMA}),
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


def _check_document(file, data, schema):
    error = next(Draft202012Validator(schema).iter_errors(data), None)
    if error:
        matrices = {"matrix", "tcp_matrix", "base_matrix", "axis_matrix", "placement", "part_matrices"}
        code = "ERR_INVALID_MATRIX" if matrices.intersection(error.path) else "ERR_SCHEMA"
        raise WeldError(code, f"{file} {error.json_path} {error.message[:150]}")


def _extension(file, data):
    # Validate the source revision before migration. Both initial revisions are
    # native. Never treat a missing field or a future version as an empty v1.
    version_key, revisions = EXTENSIONS[file]
    if not isinstance(data, dict) or version_key not in data:
        raise WeldError("ERR_SCHEMA", f"{file} 缺少 {version_key}")
    version = data[version_key]
    if not isinstance(version, str) or version not in revisions:
        raise WeldError("ERR_SCHEMA_VERSION", f"{file} · {version!r}")
    _check_document(file, data, revisions[version])


def _unique_ids(items, label):
    seen = set()
    for item in items:
        if item["id"] in seen:
            raise WeldError("ERR_SCHEMA", f"{label} 重复 ID {item['id']}")
        seen.add(item["id"])


def _reference(value, targets, field):
    if value not in targets:
        raise WeldError("ERR_REFERENCE", f"{field} · {value}")


def _validate_station(station, part_ids):
    assets = set()
    for record in station["assets"]:
        path = asset_path(record["path"])
        if path in assets:
            raise WeldError("ERR_DUPLICATE_ASSET", path)
        assets.add(path)
    for label in ("robots", "positioners", "fixtures"):
        _unique_ids(station[label], label)
    robots = {}
    for r in station["robots"]:
        check_matrix(r["base_matrix"])
        require_asset(r["urdf_file"], assets)
        if not r["urdf_file"].lower().endswith((".urdf", *COMPONENT_FORMATS)):
            raise WeldError("ERR_ASSET_PATH", "机器人文件必须为 .urdf / .hecz / .hemz")
        robots[r["id"]] = len(r["joint_zeros"])
    carriers = {}
    for pos in station["positioners"]:
        check_matrix(pos["placement"])
        if pos.get("parent") is not None:
            _reference(pos["parent"], robots, "positioner.parent")
        robot = pos.get("carries_robot")
        if robot is not None:
            _reference(robot, robots, "positioner.carries_robot")
            if robot in carriers:
                raise WeldError("ERR_REFERENCE", "同一机器人不能由多个外轴承载")
            carriers[robot] = pos.get("parent")
            parent = robot
            while parent in carriers:
                parent = carriers[parent]
                if parent == robot:
                    raise WeldError("ERR_REFERENCE", "承载外轴与机器人存在循环引用")
        for ax in pos["axes"]:
            check_matrix(ax["axis_matrix"])
            lo, hi = ax["limit"]
            low, high = ax.get("soft_limit", (lo, hi))
            if not lo <= low <= ax["home"] <= high <= hi:
                raise WeldError("ERR_SCHEMA", "变位机零位或轴限位无效")
    for f in station["fixtures"]:
        check_matrix(f["placement"])
        for pid in f["holds"]:
            _reference(pid, part_ids, "fixture.holds")
        if f["envelope"]["kind"] == "mesh":
            require_asset(f["envelope"]["path"], assets)
    return robots


def validate_rotary_target(kind, carrier, axes, values):
    count = {"turntable": 1, "positioner_2axis": 2}.get(kind)
    if carrier is not None or len(axes) != count or len(values) != count:
        raise WeldError("ERR_PROGRAM", "分缝角度仅适用于匹配的工件旋转变位机")
    for axis, value in zip(axes, values):
        lo, hi = axis["limit"]
        low, high = axis.get("soft_limit") or (lo, hi)
        if (axis["kind"] != "revolute" or isinstance(value, bool) or not isinstance(value, Real)
                or not isfinite(value) or not max(lo, low) <= value <= min(hi, high)):
            raise WeldError("ERR_PROGRAM", "变位机角度无效或超出有效行程")


def _validate_programs(programs, robots, weld_ids, passes, station):
    _unique_ids(programs, "programs")
    for prog in programs:
        _reference(prog["robot_id"], robots, "program.robot_id")
        degrees = robots[prog["robot_id"]]
        if degrees and len(prog["home_joints"]) != degrees:
            raise WeldError("ERR_SCHEMA", "home_joints 与 joint_zeros 长度不符")
        _unique_ids(prog["segments"], "segments")
        defined = {}
        last_angle = {}
        motions = {}
        tables = {p["id"]: p for p in station.get("positioners", [])}
        for s in prog["segments"]:
            if s.get("weld_id") is not None:
                _reference(s["weld_id"], weld_ids, "segment.weld_id")
            if s["phase"] == "weld":
                targets = s.get("positioner_targets", {})
                if defined.setdefault(s.get("weld_id"), targets) != targets:
                    raise WeldError("ERR_PROGRAM", "同一焊缝的道次变位角不一致")
            if "positioner_targets" in s and "positioner_motion" in s:
                raise WeldError("ERR_PROGRAM", "positioner_targets 与 positioner_motion 互斥")
            if "positioner_motion" in s:
                motion = s["positioner_motion"]
                if s["phase"] != "weld" or not s.get("weld_id"):
                    raise WeldError("ERR_PROGRAM", "positioner_motion 必须绑定焊接段")
                _reference(motion["axis_id"], tables, "segment.positioner_motion.axis_id")
                table = tables[motion["axis_id"]]
                if table["kind"] != "turntable" or len(table["axes"]) != 1 or table["axes"][0]["kind"] != "revolute":
                    raise WeldError("ERR_PROGRAM", "焊中协调仅支持单轴旋转变位机")
                axis = motion["axis_id"]
                if len(robots) != 1 or motions.setdefault(s["weld_id"], axis) != axis:
                    raise WeldError("ERR_PROGRAM", "连续协调须使用同一单臂和变位轴")
                if motion["start_deg"] != last_angle.get(axis, table["axes"][0]["home"]):
                    raise WeldError("ERR_PROGRAM", "联动起始角与前段或 Home 不连续")
                for key in ("start_deg", "end_deg"):
                    validate_rotary_target(table["kind"], None, table["axes"], [motion[key]])
                last_angle[axis] = motion["end_deg"]
            if "positioner_targets" in s:
                if s["phase"] != "weld" or not s.get("weld_id"):
                    raise WeldError("ERR_PROGRAM", "分缝目标角必须绑定焊接段")
                for key, q in s["positioner_targets"].items():
                    _reference(key, tables, "segment.positioner_targets")
                    table = tables[key]
                    validate_rotary_target(table["kind"], table.get("carries_robot"), table["axes"], q)
                    last_angle[key] = q[0]
            if "pass_index" in s:
                index = s["pass_index"]
                if (type(index) is not int or s["phase"] in ("home", "park")
                        or index >= len(passes.get(s.get("weld_id"), ()))):
                    raise WeldError("ERR_REFERENCE", "段道次超出绑定工艺范围")
            if s["joint_mode"] == "explicit":
                if not s["joints"] or len(s["joints"]) != len(prog["home_joints"]):
                    raise WeldError("ERR_SCHEMA", "显式关节向量与 home_joints 长度不符")
            elif s["joints"]:
                raise WeldError("ERR_SCHEMA", "ik 段不能指定显式关节向量")


def validate_pass(spec, work_angle, travel_angle):
    """Apply wire constraints to unsaved passes too, before generating motion."""
    _check_document("settings.json", spec, pass_spec)
    pattern = spec.get("weave_pattern", "zigzag")
    freq = spec.get("weave_frequency_hz", 1.5)
    dwell = spec.get("weave_dwell_s", 0.2)
    shape = spec.get("weave_shape_mm", 0.)
    if pattern not in ("zigzag", "sinusoid", "circular", "straight"):
        raise WeldError("ERR_SCHEMA", "weave_pattern 无效")
    if any(isinstance(v, Real) and not isfinite(v) for v in spec.values()) or not (0.1 <= freq <= 10 and 0 <= dwell <= 2 and 0 <= shape <= 20):
        raise WeldError("ERR_SCHEMA", "摆焊参数必须是有限值并在允许范围内")
    if spec.get("weave") is False and (shape or dwell not in (0., .2) or freq != 1.5 or pattern != "zigzag"):
        raise WeldError("ERR_SCHEMA", "关闭摆焊时新增参数必须归零或采用默认值")
    if spec.get("weave_width_mm", 0) > 20 or 0 < spec.get("weave_width_mm", 0) < .1:
        raise WeldError("ERR_SCHEMA", "非零摆幅须在 0.1–20 mm 内")
    if (not 0 <= work_angle + spec.get("work_angle_delta_deg", 0) <= 90
            or not -85 <= travel_angle + spec.get("travel_angle_delta_deg", 0) <= 85):
        raise WeldError("ERR_SCHEMA", "道次参数或枪姿超出范围")


def validate_setups(records, active, parts, weld_ids):
    # Windows filenames are case-insensitive. Two IDs must never share an export suffix.
    seen, owners = set(), {}
    for record in records:
        key = record["id"]
        if key.casefold() in seen or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", key):
            raise WeldError("ERR_SCHEMA", f"工步 ID 无效或重复 {key}")
        seen.add(key.casefold())
        matrices = record["part_matrices"]
        if set(matrices) != parts:
            raise WeldError("ERR_REFERENCE", f"{key} 工步快照与工程部件不一致")
        for matrix in matrices.values():
            check_matrix(matrix)
        for wid in record["weld_ids"]:
            _reference(wid, weld_ids, "setup.weld_ids")
            if wid in owners:
                raise WeldError("ERR_SCHEMA", f"重复工步归属 {wid}")
            owners[wid] = key
    if records and owners.keys() != weld_ids:
        raise WeldError("ERR_REFERENCE", "工步分区缺少焊缝")
    if active is not None:
        _reference(active, {r["id"] for r in records}, "active_setup_id")
    return owners


def validate(docs):
    for file, schema in SCHEMAS.items():
        if file not in docs:
            raise WeldError("ERR_CORRUPT_JSON", file)
        _check_document(file, docs[file], schema)
    for file in EXTENSIONS:
        if file in docs:
            _extension(file, docs[file])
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
    library, passes = {}, {}
    for setting in docs["settings.json"]:
        specs = setting.get("passes", [])
        if specs and setting["kind"] != "weld_process":
            raise WeldError("ERR_SCHEMA", "只有焊接工艺可以定义道次")
        if setting["kind"] == "weld_process":
            library[setting["name"]] = specs
    robots = _validate_station(docs["robot.json"], parts) if "robot.json" in docs else {}
    ids = set()
    for w in docs["welds.json"]:
        if w.get("robot_id") is not None:
            _reference(w["robot_id"], robots, "weld.robot_id")
        if w["part_id"] is not None and w["part_id"] not in parts:
            raise WeldError("ERR_MISSING_PART", w["part_id"])
        if w["id"] in ids or not set(w["settings"].items()).issubset(names):
            raise WeldError("ERR_SCHEMA", "重复焊缝 ID 或无效工艺引用")
        refs = w.get("part_ids", [])
        if refs and refs[0] != w["part_id"]:
            raise WeldError("ERR_REFERENCE", "part_ids 首项与主部件不一致")
        for ref in refs:
            _reference(ref, parts, "weld.part_ids")
        if "sensing" in w and w["sensing"].get("enabled", True):
            block = w["sensing"]
            if not 0 < block.get("backoff_mm", 15.) < block.get("travel_mm", 40.):
                raise WeldError("ERR_SENSE", "寻位退距必须为正且小于行程")
            if "points" in block and (len(block["points"]) < 3 or any(
                    sum(x*x for x in p["normal"]) < 1e-12 for p in block["points"])):
                raise WeldError("ERR_SENSE", "寻位需要至少三个法向有效的点")
        passes[w["id"]] = library[w["settings"]["weld_process"]]
        for spec in passes[w["id"]]:
            validate_pass(spec, w["work_angle_deg"], w["travel_angle_deg"])
        ids.add(w["id"])
        pts = w["points"]
        if any(dist(a["xyz"], b["xyz"]) < 1e-8 for a, b in zip(pts, pts[1:])):
            raise WeldError("ERR_SCHEMA", "零长焊段")
        local = [p["approach_dir"] for p in pts if "approach_dir" in p]
        if local and len(local) != len(pts):
            raise WeldError("ERR_DIRECTION", "曲线接近向不完整")
        if any(abs(hypot(*v)-1) > 1e-6 for v in [w["approach_dir"], *local, *(p["direction"] for p in pts)]):
            raise WeldError("ERR_DIRECTION", w["name"])
    info = docs["project.json"]
    active = info.get("active_setup_id")
    owners = validate_setups(info.get("setups", []), active, parts, ids)
    if active and any(w.get("enabled", True) and owners[w["id"]] != active for w in docs["welds.json"]):
        raise WeldError("ERR_REFERENCE", "非当前工步的焊缝不能启用")
    if "program.json" in docs:
        _validate_programs(docs["program.json"]["programs"], robots, ids, passes, docs.get("robot.json", {}))
