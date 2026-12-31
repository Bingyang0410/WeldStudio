"""Atomic ZIP package I/O. Only named, verified entries are read, never extracted."""
import json
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED
from zlib import error as ZlibError

from .assets import COMPONENT_FORMATS, MAX_COMPONENT_BYTES, validate_urdf
from .models import (
    ANGLE_UNIT, LENGTH_UNIT, Fixture, PassSpec, Positioner, PositionerAxis, Program, ProgramSegment,
    Project, RobotCell, RobotModel, WeldError, WeldPoint, WeldProcess, WeldSeam, WeldSetup, Workpiece,
)
from .schema import EXTENSIONS, PROGRAM_VERSION, ROBOT_VERSION, SCHEMAS, validate

MAX_PACKAGE_BYTES = 1024**3
MAX_JSON_BYTES = 32*1024**2


def _unique(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        raise ValueError("重复 JSON 键")
    return d


def _finite(value):
    raise ValueError(f"非法数值 {value}")


def _decode(raw):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_finite)
    except (ValueError, RecursionError) as exc:
        raise WeldError("ERR_CORRUPT_JSON", str(exc)) from exc


def _check_sizes(sizes):
    if sum(sizes.values()) > MAX_PACKAGE_BYTES:
        raise WeldError("ERR_PACKAGE_SIZE", "解包数据超过 1 GiB")
    for name, size in sizes.items():
        if name.lower().endswith(COMPONENT_FORMATS) and size > MAX_COMPONENT_BYTES:
            raise WeldError("ERR_PACKAGE", f"组件压缩包过大 · {name}")
    for name in (*SCHEMAS, *EXTENSIONS):
        if sizes.get(name, 0) > MAX_JSON_BYTES:
            raise WeldError("ERR_DOCUMENT_SIZE", name)


def _documents(project):
    parts = []
    for p in project.parts:
        if not p.data:
            raise WeldError("ERR_MISSING_PART", p.name)
        parts.append(dict(id=p.id, name=p.name, format=p.format, visible=p.visible, matrix=p.matrix,
                          file=f"parts/{p.id}.{p.format}", sha256=sha256(p.data).hexdigest()))
    weld_records = list(map(asdict, project.welds))
    for record in weld_records:
        if record.get("sensing") is None:
            record.pop("sensing", None)
    docs = {"project.json": dict(schema="weldstudio/1", name=project.name, parts=parts,
                                 units=LENGTH_UNIT, angleUnits=ANGLE_UNIT),
            "welds.json": weld_records,
            "settings.json": list(map(asdict, project.settings)), "cell.json": asdict(project.cell)}
    for record in docs["settings.json"]:
        for spec in record.get("passes", ()):
            for key, default in (("weave_pattern", "zigzag"), ("weave_frequency_hz", 1.5),
                                 ("weave_dwell_s", .2), ("weave_shape_mm", 0.)):
                if spec[key] == default:
                    del spec[key]
    if project.project_id is not None:
        docs["project.json"]["project_id"] = project.project_id
    if project.daq_runs:
        docs["project.json"]["daq_runs"] = _daq_links(project.daq_runs)
    if project.setups:
        docs["project.json"]["setups"] = list(map(asdict, project.setups))
    if project.active_setup_id is not None:
        docs["project.json"]["active_setup_id"] = project.active_setup_id
    # Omit redundant defaults so old closed-schema readers accept single-pass projects.
    for weld in docs["welds.json"]:
        if weld["part_ids"] == () or (weld["part_id"] is not None and weld["part_ids"] == (weld["part_id"],)):
            del weld["part_ids"]
        if weld["needs_recompute"] is False:
            del weld["needs_recompute"]
        if weld["robot_id"] is None:
            del weld["robot_id"]
        if weld["enabled"] is True:
            del weld["enabled"]
        for point in weld["points"]:
            if point["approach_dir"] is None:
                del point["approach_dir"]
    for setting in docs["settings.json"]:
        if setting["passes"] == ():
            del setting["passes"]
    if project.robots or project.positioners or project.fixtures or project.assets:
        docs["robot.json"] = {
            "robot-schema": ROBOT_VERSION,
            "robots": list(map(asdict, project.robots)),
            "positioners": list(map(asdict, project.positioners)),
            "fixtures": list(map(asdict, project.fixtures)),
            "assets": list(map(asdict, project.asset_records)),
        }
        for pos in docs["robot.json"]["positioners"]:
            if pos["carries_robot"] is None:
                del pos["carries_robot"]
            if pos["min_saddle_gap_mm"] is None:
                del pos["min_saddle_gap_mm"]
            if pos["name"] is None:
                del pos["name"]
            for axis in pos["axes"]:
                if axis["soft_limit"] is None:
                    del axis["soft_limit"]
    if project.programs:
        docs["program.json"] = {"program-schema": PROGRAM_VERSION,
                                "programs": list(map(asdict, project.programs))}
        for program in docs["program.json"]["programs"]:
            for segment in program["segments"]:
                if not segment["positioner_targets"]:
                    del segment["positioner_targets"]
                if segment.get("positioner_motion") is None:
                    segment.pop("positioner_motion", None)
                if segment["pass_index"] is None:
                    del segment["pass_index"]
    return docs


def _check_robots(project):
    from weldstudio.robot import load_robot
    for name, data in project.assets.items():
        if name.lower().endswith(".urdf"):
            validate_urdf(name, data, project.assets)
    for model in project.robots:
        if model.urdf_file.lower().endswith(COMPONENT_FORMATS):
            kin = load_robot(model, project.assets)
            for program in project.programs:
                if program.robot_id == model.id and len(program.home_joints) != kin.dof:
                    raise WeldError("ERR_SCHEMA", "程序关节数与机器人自由度不符")


def _validated_documents(project):
    docs = _documents(project)
    try:
        files = {k: json.dumps(v, ensure_ascii=False, indent=2, allow_nan=False).encode()
                 for k, v in docs.items()}
    except (ValueError, TypeError, RecursionError) as exc:
        raise WeldError("ERR_CORRUPT_JSON", str(exc)) from exc
    # Validate the on-wire representation, including JSON arrays for tuples.
    validate({k: _decode(v) for k, v in files.items()})
    return docs, files


def validate_project(project):
    """Check unsaved edits against the same JSON and reference constraints as save."""
    _validated_documents(project)


def save_project(project, path):
    docs, files = _validated_documents(project)
    for info, p in zip(docs["project.json"]["parts"], project.parts):
        files[info["file"]] = p.data
    files.update(project.assets)
    _check_sizes({name: len(raw) for name, raw in files.items()})
    _check_robots(project)

    def write_archive(target):
        with ZipFile(target, "w", ZIP_DEFLATED) as z:
            for k, data in files.items():
                z.writestr(k, data)

    if isinstance(path, BytesIO):
        path.seek(0)
        path.truncate()
        write_archive(path)
        path.seek(0)
        return
    with NamedTemporaryFile(dir=Path(path).parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        write_archive(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _read_package(z):
    sizes = {}
    for entry in z.infolist():
        name = entry.filename
        if name in sizes or name != entry.orig_filename:
            raise WeldError("ERR_PACKAGE", f"重复或被截断的 ZIP 路径 {name}")
        sizes[name] = entry.file_size
    _check_sizes(sizes)
    docs = {k: _decode(z.read(k)) for k in (*SCHEMAS, *EXTENSIONS) if k in sizes}
    validate(docs)
    expected = set(docs)
    for p in docs["project.json"]["parts"]:
        name = p["file"]
        if name not in sizes:
            raise WeldError("ERR_MISSING_PART", name)
        expected.add(name)
    records = docs.get("robot.json", {}).get("assets", [])
    for record in records:
        name = record["path"]
        if name not in sizes:
            raise WeldError("ERR_MISSING_ASSET", name)
        if sizes[name] != record["size"]:
            raise WeldError("ERR_ASSET_SIZE", name)
        expected.add(name)
    if sizes.keys() != expected:
        raise WeldError("ERR_PACKAGE", "工程含未声明条目")

    assets = {}
    for record in records:
        name = record["path"]
        data = z.read(name)
        if len(data) != record["size"]:
            raise WeldError("ERR_ASSET_SIZE", name)
        if sha256(data).hexdigest() != record["sha256"]:
            raise WeldError("ERR_ASSET_HASH", name)
        assets[name] = data

    parts = []
    for p in docs["project.json"]["parts"]:
        name = p.pop("file")
        data = z.read(name)
        if not data or sha256(data).hexdigest() != p.pop("sha256"):
            raise WeldError("ERR_CORRUPT_PART", name)
        p["matrix"] = tuple(p["matrix"])
        parts.append(Workpiece(data=data, **p))
    project = _restore(docs, parts, assets)
    _check_robots(project)
    return project


def _tuples(values, *fields):
    return {**values, **{key: tuple(values[key]) for key in fields}}


def _restore(docs, parts, assets):
    """Restore only validated revision-1 records. Missing extension = legacy defaults."""
    project = Project(docs["project.json"]["name"], parts=parts, assets=assets,
                      cell=RobotCell(**_tuples(docs["cell.json"], "tcp_matrix")),
                      settings=[WeldProcess(**{**s, "passes": tuple(PassSpec(**p) for p in s.get("passes", []))})
                                for s in docs["settings.json"]])
    project.setups = [WeldSetup(**s) for s in docs["project.json"].get("setups", [])]
    project.active_setup_id = docs["project.json"].get("active_setup_id")
    project.project_id = docs["project.json"].get("project_id")
    project.daq_runs = _daq_links(docs["project.json"].get("daq_runs", []))
    for w in docs["welds.json"]:
        w["part_ids"] = tuple(w.get("part_ids", ()))
        for p in w["points"]:
            if "approach_dir" in p:
                p["approach_dir"] = tuple(p["approach_dir"])
        w["points"] = [WeldPoint(**_tuples(p, "xyz", "direction")) for p in w["points"]]
        project.welds.append(WeldSeam(**_tuples(w, "approach_dir")))
    if "robot.json" in docs:
        station = docs["robot.json"]
        project.robots = [RobotModel(**_tuples(r, "base_matrix", "joint_zeros"))
                          for r in station["robots"]]
        for pos in station["positioners"]:
            axes = []
            for ax in pos["axes"]:
                fields = ("axis_matrix", "limit", "soft_limit") if "soft_limit" in ax else ("axis_matrix", "limit")
                axes.append(PositionerAxis(**_tuples(ax, *fields)))
            pos["axes"] = axes
            project.positioners.append(Positioner(**_tuples(pos, "placement")))
        project.fixtures = [Fixture(**_tuples(f, "holds", "placement")) for f in station["fixtures"]]
    if "program.json" in docs:
        for prog in docs["program.json"]["programs"]:
            for s in prog["segments"]:
                if "positioner_targets" in s:
                    s["positioner_targets"] = {key: tuple(q) for key, q in s["positioner_targets"].items()}
            prog["segments"] = [ProgramSegment(**_tuples(s, "joints")) for s in prog["segments"]]
            project.programs.append(Program(**_tuples(prog, "home_joints")))
    return project


def _daq_links(rows):
    links = {}
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"run_ref", "manifest_sha256"}
                or not isinstance(row["run_ref"], str)):
            raise WeldError("ERR_SCHEMA", "无效的 DAQ 引用")
        if links.setdefault(row["run_ref"], row) != row:
            raise WeldError("ERR_SCHEMA", "同一 Run 存在冲突的清单摘要")
    return list(links.values())


def verify_project_daq_links(project, base_dir=None):
    """Return {run_id: warning} without reading blocks or modifying either store."""
    from weldstudio.daq.paths import checked, run_path
    issues = {}
    for ref in project.daq_runs:
        rid = ref["run_ref"]
        try:
            path = checked(run_path(base_dir, rid)/"manifest.json")
            with path.open("rb") as stream:
                digest = sha256()
                for data in iter(lambda: stream.read(65536), b""):
                    digest.update(data)
            if digest.hexdigest() != ref["manifest_sha256"]:
                issues[rid] = "RUN_DIRTY"
        except (OSError, ValueError):
            issues[rid] = "UNLINKED"
    return issues


def load_project(path, *, daq_base_dir=None):
    try:
        with ZipFile(path) as z:
            project = _read_package(z)
        if project.daq_runs:
            import logging
            for rid, issue in verify_project_daq_links(project, daq_base_dir).items():
                logging.getLogger(__name__).warning("DAQ %s %s", rid, issue)
        return project
    except (BadZipFile, RuntimeError, ZlibError, EOFError, UnicodeError) as exc:
        raise WeldError("ERR_PACKAGE", str(exc)) from exc
