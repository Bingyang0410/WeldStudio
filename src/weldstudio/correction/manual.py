"""Extrinsic XYZ (Rz Ry Rx) world offsets and strict UTF-8 offset tables."""
import csv
from io import StringIO
from pathlib import Path

from scipy.spatial.transform import Rotation

from weldstudio.core.models import CorrectionResult, WeldError
from .common import number, parameters, result, rigid

FIELDS = ("target", "dx_mm", "dy_mm", "dz_mm", "rx_deg", "ry_deg", "rz_deg")


def manual_correction(dx_mm=0., dy_mm=0., dz_mm=0., rx_deg=0., ry_deg=0., rz_deg=0., *,
                      confidence=1.) -> CorrectionResult:
    values = [number(v, k) for v, k in zip((dx_mm, dy_mm, dz_mm, rx_deg, ry_deg, rz_deg), FIELDS[1:])]
    rotation = Rotation.from_euler("xyz", values[3:], degrees=True).as_matrix()
    return result(rigid(rotation, values[:3]), "manual", confidence)


def _target(value):
    if (not isinstance(value, str) or not value.strip() or len(value) > 256
            or value.lstrip("\ufeff \t\r\n\v\f").startswith(("=", "+", "-", "@"))
            or any(ord(c) < 32 for c in value)):
        raise WeldError("ERR_INVALID_CSV", "偏置目标为空或包含不安全字符")
    return value


def load_offsets_csv(source):
    """Return an ordered mapping from unique seam names or '*' to manual corrections."""
    try:
        if isinstance(source, bytes) or (isinstance(source, str) and "\n" in source):
            data = source
        else:
            data = source.read() if hasattr(source, "read") else Path(source).read_bytes()
        if isinstance(data, bytes):
            data = data.decode("utf-8-sig")
        rows = csv.reader(StringIO(data.removeprefix("\ufeff"), newline=""), strict=True)
        header = tuple(next(rows, ()))
        if header not in (FIELDS, (*FIELDS, "confidence")):
            raise ValueError("偏置表头错误")
        offsets = {}
        for line, row in enumerate(rows, 2):
            if len(row) != len(header) or _target(row[0]) in offsets:
                raise ValueError(f"第 {line} 行列数不符或目标重复")
            offsets[row[0]] = manual_correction(**dict(zip(header[1:], map(float, row[1:]))))
        if not offsets:
            raise ValueError("偏置表无数据")
        return offsets
    except (csv.Error, ValueError, TypeError, OverflowError) as exc:
        raise WeldError("ERR_INVALID_CSV", str(exc)) from exc


def save_offsets_csv(offsets, path):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    rows = []
    for name, item in offsets.items():
        if not isinstance(item, CorrectionResult) or item.method != "manual":
            raise WeldError("ERR_INVALID_CSV", "偏置表仅支持手动纠偏")
        confidence = number(item.confidence, "置信度", 0, 1)
        rows.append((_target(name), *parameters(item), confidence))
    if not rows:
        raise WeldError("ERR_INVALID_CSV", "偏置表无数据")
    extended = any(row[-1] != 1. for row in rows)
    writer.writerow((*FIELDS, "confidence") if extended else FIELDS)
    writer.writerows(rows if extended else (row[:-1] for row in rows))
    if hasattr(path, "write"):
        path.write(buffer.getvalue())
    else:
        Path(path).write_bytes(buffer.getvalue().encode("utf8"))
