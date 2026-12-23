"""Atomic ZIP package I/O. Only named, verified entries are read, never extracted."""
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED
from zlib import error as ZlibError

from .models import Project, Workpiece, WeldPoint, WeldSeam, WeldProcess, RobotCell, WeldError
from .schema import validate, SCHEMAS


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


def save_project(project, path):
    parts = []
    for p in project.parts:
        if not p.data:
            raise WeldError("ERR_MISSING_PART", p.name)
        parts.append(dict(id=p.id, name=p.name, format=p.format, visible=p.visible, matrix=p.matrix,
                          file=f"parts/{p.id}.{p.format}", sha256=sha256(p.data).hexdigest()))
    docs = {"project.json": dict(schema="weldstudio/1", name=project.name, parts=parts,
                                 units="mm", angleUnits="deg"),
            "welds.json": list(map(asdict, project.welds)),
            "settings.json": list(map(asdict, project.settings)), "cell.json": asdict(project.cell)}
    raw = {k: json.dumps(v, ensure_ascii=False, indent=2).encode() for k, v in docs.items()}
    validate({k: _decode(v) for k, v in raw.items()})
    with NamedTemporaryFile(dir=Path(path).parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with ZipFile(temp, "w", ZIP_DEFLATED) as z:
            for k, data in raw.items():
                z.writestr(k, data)
            for info, p in zip(parts, project.parts):
                z.writestr(info["file"], p.data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load_project(path):
    try:
        with ZipFile(path) as z:
            entries = z.infolist()
            names = set(z.namelist())
            if len(names) != len(entries) or sum(i.file_size for i in entries) > 1024**3:
                raise WeldError("ERR_PACKAGE", "重复文件或工程超过 1 GiB")
            docs = {}
            for k in SCHEMAS:
                if k not in names or z.getinfo(k).file_size > 32*1024**2:
                    raise WeldError("ERR_CORRUPT_JSON", k)
                docs[k] = _decode(z.read(k))
            validate(docs)
            manifest = docs["project.json"]
            project = Project(manifest["name"], cell=RobotCell(**docs["cell.json"]),
                              settings=[WeldProcess(**s) for s in docs["settings.json"]])
            project.cell.tcp_matrix = tuple(project.cell.tcp_matrix)
            expected = set(SCHEMAS)
            for p in manifest["parts"]:
                filename = p.pop("file")
                expected.add(filename)
                if filename not in names:
                    raise WeldError("ERR_MISSING_PART", filename)
                data = z.read(filename)
                if not data or sha256(data).hexdigest() != p.pop("sha256"):
                    raise WeldError("ERR_CORRUPT_PART", filename)
                p["matrix"] = tuple(p["matrix"])
                project.parts.append(Workpiece(data=data, **p))
            if names != expected:
                raise WeldError("ERR_PACKAGE", "工程含未声明条目")
            for w in docs["welds.json"]:
                w["points"] = [WeldPoint(tuple(p["xyz"]), tuple(p["direction"]), p["groove_angle_deg"])
                               for p in w["points"]]
                w["approach_dir"] = tuple(w["approach_dir"])
                project.welds.append(WeldSeam(**w))
            return project
    except (BadZipFile, RuntimeError, ZlibError, EOFError) as exc:
        raise WeldError("ERR_PACKAGE", str(exc)) from exc
