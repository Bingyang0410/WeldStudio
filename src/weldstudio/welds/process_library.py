"""Shipbuilding process references. All units are mm, s, A, V, Hz and degrees.

Only an unambiguous pair of closed-stock measurements qualifies. Use the
thinner parent, then the half-open band [low, high), including the very last
upper endpoint per position. No extrapolation beyond the supplied library.
"""
from dataclasses import asdict, dataclass, fields, replace
from importlib.resources import files
import json
from math import isfinite
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile

from weldstudio.core.models import PassSpec, WeldError, WeldProcess, uid
from weldstudio.core.schema import validate_pass
from .classify import _classify, classify_project_welds

SCHEMA = "weldstudio/process-library/1"
NOTICE = "离线仿真参考区间，现场须经 WPS 工艺评定复核"
POSITIONS = ("PB/2F", "PF/3F", "PC/2G", "PD/4F")
MAX_BYTES = 2 * 1024 * 1024
ESTIMATED, DEFAULTED = "估算板厚", "默认回退"


@dataclass(frozen=True)
class WpsEntry:
    id: str
    name: str
    process_type: str
    material: str
    thickness_min_mm: float
    thickness_max_mm: float
    position: str
    leg_size_mm: float
    wire_diameter_mm: float
    current_a: float
    voltage_v: float
    travel_speed_mm_s: float
    arc_start_s: float
    arc_end_s: float
    weave_enabled: bool
    weave_width_mm: float
    weave_frequency_hz: float
    passes: tuple[PassSpec, ...]
    note: str

    def process(self):
        return WeldProcess(self.name, voltage_v=self.voltage_v, current_a=self.current_a,
                           speed_mm_s=self.travel_speed_mm_s, arc_start_s=self.arc_start_s,
                           arc_end_s=self.arc_end_s, weave=self.weave_enabled, passes=self.passes)


@dataclass(frozen=True)
class ProcessLibrary:
    schema: str
    entries: tuple[WpsEntry, ...]

    def match(self, position, thickness_mm):
        choices = [e for e in self.entries if e.position == position]
        upper = max((e.thickness_max_mm for e in choices), default=None)
        return next((e for e in choices if e.thickness_min_mm <= thickness_mm and
                     (thickness_mm < e.thickness_max_mm or thickness_mm == e.thickness_max_mm == upper)), None)


@dataclass(frozen=True)
class ThicknessEstimate:
    thickness_mm: float
    source: str
    reason: str
    parent_thicknesses_mm: tuple[float | None, float | None]


@dataclass(frozen=True)
class WeldMatchPreview:
    weld_id: str
    weld_name: str
    position: str
    estimate: ThicknessEstimate
    entry: WpsEntry | None
    estimated_time_s: float | None
    reason: str
    snapshot: tuple

    @property
    def thickness_mm(self):
        return self.estimate.thickness_mm

    @property
    def thickness_source(self):
        return self.estimate.source

    @property
    def pass_count(self):
        return len(self.entry.passes) if self.entry else 0


@dataclass(frozen=True)
class ApplyMatchResult:
    applied_weld_ids: tuple[str, ...]
    created_processes: tuple[str, ...]
    bindings: dict[str, str]
    total_passes: int
    estimated_time_s: float


def _error(msg):
    raise WeldError("ERR_PROCESS_LIBRARY", msg)


def _number(name, value, low, high):
    if (type(value) not in (float, int) or not low <= value <= high or not isfinite(value)):
        _error(f"{name} 须为 {low} 至 {high} 范围内的有限数")
    return value


def _text(name, value):
    if (not isinstance(value, str) or not value.strip() or len(value) > 128
            or not value.isprintable() or value != value.strip()):
        _error(f"{name} 须为 1 至 128 字符的可打印文本")


_LIMITS = dict(current_a=(20, 600), voltage_v=(10, 60), travel_speed_mm_s=(.1, 50),
               leg_size_mm=(.5, 50), wire_diameter_mm=(.5, 4), arc_start_s=(.01, 10), arc_end_s=(.01, 10))


def _entry(raw):
    if not isinstance(raw, dict) or set(raw) != {f.name for f in fields(WpsEntry)}:
        _error("工艺条目缺少必填字段或含未知字段")
    for key in ("id", "name", "material", "note"):
        _text(key, raw[key])
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", raw["id"]):
        _error("工艺编号格式无效")
    if raw["position"] not in POSITIONS or raw["process_type"] not in ("GMAW", "FCAW"):
        _error("焊位或焊接工艺类型无效")
    lo, hi = (_number("板厚", raw["thickness_"+k+"_mm"], 0, 200) for k in ("min", "max"))
    if not 0 < lo < hi:
        _error("板厚须满足 0 < 下限 < 上限 ≤ 200 mm")
    for key, limits in _LIMITS.items():
        _number(key, raw[key], *limits)
    enabled = raw["weave_enabled"]
    if type(enabled) is not bool:
        _error("摆动开关须为布尔值")
    _number("摆幅", raw["weave_width_mm"], *((.1, 20) if enabled else (0, 0)))
    _number("频率", raw["weave_frequency_hz"], *((.1, 10) if enabled else (0, 0)))
    if not isinstance(raw["passes"], list) or not 1 <= len(raw["passes"]) <= 32:
        _error("须提供 1 至 32 道焊接模板")
    specs = []
    for row in raw["passes"]:
        if not isinstance(row, dict):
            _error("道次须为对象")
        _text("道次名称", row.get("name"))
        try:
            validate_pass(row, 45., 0.)
        except (WeldError, OverflowError) as exc:
            _error(f"道次 {row['name']} 参数或枪姿无效，{exc}")
        spec = PassSpec(**row)
        for key in ("speed_mm_s", "voltage_v", "current_a"):
            if row.get(key) is not None:
                _number(key, row[key], *_LIMITS["travel_speed_mm_s" if key == "speed_mm_s" else key])
        _number("道次横移", spec.lateral_offset_mm, -30, 30)
        _number("道次高度", spec.height_offset_mm, -30, 50)
        weave = enabled if spec.weave is None else spec.weave
        _number("道次摆幅", spec.weave_width_mm, *((.1, 20) if weave else (0, 0)))
        if spec.weave_pattern not in ("zigzag", "sinusoid", "circular", "straight"):
            _error("道次摆动形状无效")
        _number("道次摆动频率", spec.weave_frequency_hz, *((.1, 10) if weave else (0, 10)))
        _number("道次停留", spec.weave_dwell_s, *((0, 2) if weave else (0, 2)))
        _number("道次圆摆半径", spec.weave_shape_mm, 0, 20)
        if not weave and (spec.weave_dwell_s not in (0., .2) or spec.weave_frequency_hz != 1.5
                          or spec.weave_pattern != "zigzag" or spec.weave_shape_mm):
            _error("关闭摆动时保留默认道次参数或归零")
        if weave and not enabled:
            _error("道次摆动需要启用工艺摆动并注明频率")
        if weave and "weave_frequency_hz" not in row:
            spec = replace(spec, weave_frequency_hz=raw["weave_frequency_hz"])
        specs.append(spec)
    return WpsEntry(**{**raw, "passes": tuple(specs)})


def validate_process_library_dict(raw) -> ProcessLibrary:
    if not isinstance(raw, dict) or set(raw) != {"schema", "entries"} or raw["schema"] != SCHEMA:
        _error(f"工艺库结构或版本错误，应为 {SCHEMA}")
    if not isinstance(raw["entries"], list) or not 1 <= len(raw["entries"]) <= 512:
        _error("工艺库须含 1 至 512 个条目")
    entries = tuple(_entry(item) for item in raw["entries"])
    if len({e.id.casefold() for e in entries}) != len(entries):
        _error("工艺编号重复")
    for pos in POSITIONS:
        group = sorted((e for e in entries if e.position == pos), key=lambda e: e.thickness_min_mm)
        for left, right in zip(group, group[1:]):
            if right.thickness_min_mm < left.thickness_max_mm:
                _error(f"{pos} 工艺板厚区间重叠，无法唯一匹配")
    return ProcessLibrary(SCHEMA, entries)


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        _error("JSON 字段重复")
    return obj


def _decode(data):
    if len(data) > MAX_BYTES:
        _error("工艺库文件超过 2 MiB")
    try:
        raw = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_unique,
                         parse_constant=lambda _: _error("不允许非有限数值"))
    except WeldError:
        raise
    except (ValueError, RecursionError) as exc:
        _error(f"工艺库不是有效的 UTF-8 JSON，{exc}")
    return validate_process_library_dict(raw)


def load_builtin_process_library() -> ProcessLibrary:
    return _decode(files("weldstudio.welds").joinpath("data", "shipbuilding_wps.json").read_bytes())


def _safe_path(path):
    try:
        p = Path(path)
        if (p.suffix.lower() != ".json" or ".." in p.parts or p.is_reserved()
                or str(path).replace("\\", "/").startswith("//") or (p.drive and not p.root)
                or any(":" in s or s.endswith((" ", ".")) or not s.isprintable()
                       for s in p.parts if s != p.anchor)):
            _error("工艺库路径无效，请指定本地 .json 文件")
        for item in (p, *p.parents):
            if item.is_symlink() or (item.exists() and getattr(item.lstat(), "st_file_attributes", 0)
                                     & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                _error("工艺库路径不能经过链接或重解析点")
        if not p.parent.is_dir() or (p.exists() and not p.is_file()):
            _error("工艺库目录不存在或目标不是普通文件")
        return p
    except (TypeError, OSError) as exc:
        _error(f"无法访问工艺库路径，{exc}")


def load_process_library(path) -> ProcessLibrary:
    p = _safe_path(path)
    try:
        with p.open("rb") as f:
            return _decode(f.read(MAX_BYTES+1))
    except OSError as exc:
        _error(f"读取工艺库失败，{exc}")


def export_process_library(library, path):
    p = _safe_path(path)
    try:
        data = (json.dumps(asdict(library), ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode("utf8")
    except (TypeError, ValueError) as exc:
        _error(f"工艺库无法序列化，{exc}")
    _decode(data)
    tmp = None
    try:
        with NamedTemporaryFile(dir=p.parent, delete=False) as f:
            tmp = Path(f.name)
            f.write(data)
        tmp.replace(p)
    except OSError as exc:
        _error(f"写入工艺库失败，{exc}")
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)
    return p

def _closed_stock(geo):
    # Test the CAD shells, not the merged display mesh: touching solids may
    # share triangles/edges in the latter and still be separate closed plates.
    if not getattr(geo, "solids", None) or not geo.faces or geo.mesh is None or geo.mesh.is_empty:
        return False
    from OCP.BRep import BRep_Tool
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopExp import TopExp_Explorer
    for solid in geo.solids:
        it = TopExp_Explorer(solid, TopAbs_SHELL)
        if not it.More():
            return False
        while it.More():
            if not BRep_Tool.IsClosed_s(it.Current()):
                return False
            it.Next()
    return True


def _targets(project):
    return {s.weld_id: s.positioner_targets for p in project.programs for s in p.segments
            if s.phase == "weld" and s.positioner_targets}


def _snapshot(project, weld, targets):
    return (project.active_setup_id, weld.enabled, weld.needs_recompute, weld.part_ids,
            tuple((p.id, p.matrix) for p in project.parts if not weld.part_ids or p.id in weld.part_ids),
            weld.work_angle_deg, weld.travel_angle_deg, weld.approach_dir,
            tuple((pt.xyz, pt.direction, pt.approach_dir, pt.groove_angle_deg) for pt in weld.points),
            tuple(sorted(targets.items())))


def _closed_mesh_planes(geo):
    """For STL plates use only complete, consistently wound planar solids.

    Do not let a merged face list pair the front of one plate with the back
    of another. Do not fill holes to make open stock appear measurable.
    """
    from weldstudio.cad.importer import Face
    import numpy as np

    if geo.mesh is None or not geo.mesh.is_volume:
        return None
    groups = []
    for body in geo.mesh.split(only_watertight=False, repair=False):
        if not body.is_volume:
            return None
        faces = []
        for indices in body.facets:
            normal = body.face_normals[indices[0]]
            triangles = body.triangles[indices]
            if np.ptp(triangles @ normal) > 1e-6:
                continue
            faces.append(Face(len(faces), "plane", normal, [], triangles, None))
        if not faces:
            return None
        groups.append(faces)
    return groups


def measure_project_stock(project, geometry):
    """One CAD probe per dialog; changing the fallback never fabricates a measurement."""
    closed = {p.id: geometry[p.id] for p in project.parts
              if geometry and _closed_stock(geometry.get(p.id))}
    cache = {}
    for p in project.parts:
        if p.format != "stl" or not geometry or geometry.get(p.id) is None:
            continue
        groups = _closed_mesh_planes(geometry[p.id])
        if groups:
            cache[p.id] = groups
            closed[p.id] = replace(geometry[p.id], faces={i: f for i, f in enumerate(
                face for group in groups for face in group)})
    labels = ({w.id: _classify(w, closed, project.parts, None, 0., cache) for w in project.welds}
              if cache else classify_project_welds(project, closed))
    result = {}
    for w in project.welds:
        ids = w.part_ids or [p.id for p in project.parts]
        valid = ids and all(key in closed for key in ids)
        label = labels[w.id]
        pair = label.parent_thicknesses_mm if valid else (None, None)
        reason = ("两侧母板沿面法向探测，取较薄值" if None not in pair else
                  "未唯一检出两侧母板的对侧平行面" if valid else "缺少闭合实体、支撑面或网格")
        result[w.id] = (label.position_code, pair, reason)
    return result


def preview_process_matches(project, geometry, library, *, default_thickness_mm=10., only_enabled=True,
                            measurements=None) -> list[WeldMatchPreview]:
    default = _number("默认回退板厚", default_thickness_mm, .01, 200.)
    stock = measurements if measurements is not None else measure_project_stock(project, geometry)
    targets = _targets(project)
    rows = []
    for weld in project.welds:
        if only_enabled and not weld.enabled:
            continue
        pos, pair, why = stock[weld.id]
        axes = targets.get(weld.id, {})
        for key, q in axes.items():
            from weldstudio.trajectory.positioner_opt import positioner_metrics
            pos = positioner_metrics(project, weld, key, q)["after_position"]
        if None in pair:
            estimate = ThicknessEstimate(default, DEFAULTED, why, pair)
        else:
            estimate = ThicknessEstimate(round(min(pair), 8), ESTIMATED, why, pair)
        entry = library.match(pos, estimate.thickness_mm)
        reason = ""
        if weld.needs_recompute:
            entry, reason = None, "焊缝已失效，请先重新识缝"
        elif entry is None:
            reason = "该焊位与板厚无对应工艺"
        else:
            try:
                for spec in entry.passes:
                    validate_pass(asdict(spec), weld.work_angle_deg, weld.travel_angle_deg)
            except WeldError:
                entry, reason = None, "道次枪姿超限，请复核焊缝与工艺"
        duration = None if entry is None else sum(
            weld.length/(s.speed_mm_s or entry.travel_speed_mm_s)+entry.arc_start_s+entry.arc_end_s
            for s in entry.passes)
        rows.append(WeldMatchPreview(weld.id, weld.name, pos, estimate, entry, duration, reason,
                                     _snapshot(project, weld, axes)))
    return rows


def _rebind_program(program, bindings):
    """Expand affected standard groups only. Preserve Home, park and per-weld rotary targets."""
    old = program.segments
    if not any(seg.weld_id in bindings for seg in old):
        return program
    runs = [seg for seg in old if seg.phase == "weld"]
    park = old[-1].phase == "park"
    expected = ["home"]+["transition", "approach", "weld", "retract"]*len(runs)
    if [s.phase for s in old] != expected+(["park"] if park else []):
        _error("当前程序包含自定义段，无法安全展开道次，请先重新生成标准程序")
    steps = [old[0]]
    for i, seg in enumerate(runs):
        group = old[1+4*i:5+4*i]
        if seg.weld_id not in bindings:
            steps.extend(group)
            continue
        if seg.pass_index not in (None, 0):
            continue
        process = bindings[seg.weld_id]
        for index, spec in enumerate(process.passes):
            for source in group:
                step = replace(source, pass_index=index, id=uid() if index else source.id,
                               positioner_targets=source.positioner_targets.copy())
                if step.phase == "weld":
                    step.process = process.name
                    step.speed_mm_s = spec.speed_mm_s or process.speed_mm_s
                steps.append(step)
    if park:
        steps.append(old[-1])
    return replace(program, segments=steps)


def apply_process_matches(project, matches, *, selected_weld_ids=None) -> ApplyMatchResult:
    """Stage all edits before publishing them. Never rewrite an existing named process."""
    rows = list(matches)
    selected = ({r.weld_id for r in rows if r.entry} if selected_weld_ids is None else set(selected_weld_ids))
    welds = {w.id: w for w in project.welds}
    pool = {s.name: s for s in project.settings if s.kind == "weld_process"}
    created, bindings = [], {}
    targets = _targets(project)
    total = 0.
    for row in rows:
        key = row.weld_id
        if key not in selected:
            continue
        w = welds.get(key)
        if (not w or w.needs_recompute or key in bindings or not row.entry
                or row.snapshot != _snapshot(project, w, targets.get(key, {}))):
            _error("匹配预览失效、重复或无适用工艺，请重新预览")
        data = asdict(row.entry)
        data["passes"] = list(data["passes"])
        entry = _entry(data)
        for spec in entry.passes:
            validate_pass(asdict(spec), w.work_angle_deg, w.travel_angle_deg)
        process = entry.process()
        number = 1
        while process.name in pool and pool[process.name] != process:
            number += 1
            process.name = f"{entry.name} ({number})"
        if process.name not in pool:
            pool[process.name] = process
            created.append(process)
        bindings[key] = pool[process.name]
        total += row.estimated_time_s
    if selected != bindings.keys():
        _error("勾选焊缝不在本次预览中")
    programs = [_rebind_program(p, bindings) for p in project.programs]
    project.settings.extend(created)
    for key, setting in bindings.items():
        welds[key].settings["weld_process"] = setting.name
    project.programs[:] = programs
    return ApplyMatchResult(tuple(bindings), tuple(s.name for s in created),
                            {k: s.name for k, s in bindings.items()},
                            sum(len(s.passes) for s in bindings.values()), total)
