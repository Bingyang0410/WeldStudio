"""Read coordinates only. No PLY face, texture, external reference or object loading."""
import re
from pathlib import Path

import numpy as np

from weldstudio.core.models import WeldError

_PLY_TYPES = dict(char="i1", uchar="u1", short="i2", ushort="u2", int="i4", uint="u4",
                  float="f4", double="f8", int8="i1", uint8="u1", int16="i2", uint16="u2",
                  int32="i4", uint32="u4", float32="f4", float64="f8")


def _check(ok, message):
    if not ok:
        raise WeldError("ERR_ICP", message)


def _header(stream, ending):
    while stream.tell() < 65536:
        raw = stream.readline(65537)
        _check(raw and stream.tell() <= 65536, "点云文件头缺失、过长或截断")
        words = raw.split(b"#", 1)[0].decode("ascii").lower().split()
        if words:
            yield words[0], words[1:]
            if words[0] == ending:
                return
    raise WeldError("ERR_ICP", "点云文件头过长")


def _ply(stream):
    _check(stream.readline(32).strip() == b"ply", "缺少 PLY 文件头")
    formats = {"ascii": "", "binary_little_endian": "<", "binary_big_endian": ">"}
    mode, count, element, fields = None, None, None, []
    for key, args in _header(stream, "end_header"):
        if key == "format":
            _check(len(args) == 2 and args[1] == "1.0" and args[0] in formats, "不支持的 PLY 格式")
            mode = formats[args[0]]
        elif key == "element":
            element, size = args
            if element == "vertex":
                _check(count is None, "重复 PLY 顶点块")
                count = int(size)
            else:
                _check(count is not None or int(size) == 0, "PLY 需要顶点块在前")
        elif key == "property" and element == "vertex":
            _check(len(args) == 2 and args[0] in _PLY_TYPES, "不支持的 PLY 顶点属性")
            fields.append((args[1], _PLY_TYPES[args[0]], 1))
    _check(mode is not None and count is not None, "PLY 缺少格式或顶点数")
    return count, mode, fields


def _pcd(stream):
    header = {}
    for name, args in _header(stream, "data"):
        _check(name not in header, "重复 PCD 字段")
        header[name] = args
    mode, = header["data"]
    _check(mode in ("ascii", "binary"), "PCD 仅支持 DATA ascii / binary")
    size = int(header.get("width", ["0"])[0])*int(header.get("height", ["1"])[0])
    n = int(header.get("points", [size])[0])
    _check("width" not in header or n == size, "PCD 尺寸与 POINTS 不一致")
    names = header["fields"]
    fields = []
    for name, kind, width, count in zip(names, header["type"], header["size"],
                                        header.get("count", ["1"]*len(names)), strict=True):
        _check(kind in ("f", "i", "u") and width in ("1", "2", "4", "8")
               and (kind != "f" or width in ("4", "8")), "不支持的 PCD 字段类型")
        if name in ("x", "y", "z"):
            _check(kind == "f" and int(count) == 1, "PCD 坐标须为单个 float32 或 float64")
        fields.append((name, kind+width, int(count)))
    return n, "<" if mode == "binary" else "", fields


def _coordinates(stream, n, endian, fields):
    _check(12 <= n <= 10_000_000, "点数须为 12 至 1000 万")
    columns, width, layout = {}, 0, []
    for i, (key, dtype, count) in enumerate(fields):
        _check(1 <= count <= 65536, "无效点云字段宽度")
        if key in ("x", "y", "z"):
            _check(key not in columns, "坐标字段重复")
            columns[key] = (width, str(i))
        width += count
        layout.append((str(i), endian+dtype, (count,)))
    _check(len(columns) == 3, "点云必须包含 x、y、z 三个坐标字段")
    xyz = [columns[k] for k in "xyz"]
    remaining = Path(stream.name).stat().st_size-stream.tell()
    if endian:
        dtype = np.dtype(layout)
        _check(n*dtype.itemsize <= remaining, "二进制点云数据截断")
        data = np.fromfile(stream, dtype=dtype, count=n)
        _check(len(data) == n, "二进制点云不完整")
        return np.column_stack([data[name][:, 0] for _, name in xyz]).astype(float)
    _check(n*5 <= remaining, "文本点云数据截断")
    cloud = np.empty((n, 3))
    for i in range(n):
        row = stream.readline(1 << 20).split()
        _check(len(row) == width, f"点云第 {i+1} 个点字段数不匹配")
        cloud[i] = [float(row[index]) for index, _ in xyz]
    return cloud


def _xyz(stream):
    for i, line in enumerate(stream, 1):
        raw = line.split(b"#", 1)[0].strip()
        if raw:
            fields = re.split(rb"[\s,;]+", raw, maxsplit=3)
            _check(len(fields) >= 3, f"XYZ 第 {i} 行不足三列")
            yield tuple(map(float, fields[:3]))


def load_point_cloud(path, *, unit="mm") -> np.ndarray:
    """Read world-space coordinates in millimetres, dropping invalid PCD returns."""
    try:
        source = Path(path)
        fmt = source.suffix.lower()
        _check(unit in ("mm", "m"), "单位须为 mm 或 m")
        _check(fmt in (".xyz", ".pcd", ".ply"), "请选择 .ply、.pcd 或 .xyz 点云文件")
        _check(source.is_file() and source.stat().st_size <= 256*1024**2, "文件不存在或超过 256 MiB")
        with source.open("rb") as stream:
            if fmt == ".xyz":
                cloud = np.fromiter(_xyz(stream), dtype=(np.float64, 3))
            else:
                header = _pcd(stream) if fmt == ".pcd" else _ply(stream)
                cloud = _coordinates(stream, *header)
                if fmt == ".pcd":
                    cloud = cloud[np.isfinite(cloud).all(axis=1)]
        if unit == "m":
            with np.errstate(over="ignore"):
                cloud *= 1000.
        _check(cloud.ndim == 2 and cloud.shape[1] == 3 and len(cloud) >= 12, "至少需要 12 个有效三维点")
        _check(np.isfinite(cloud).all(), "点云存在非有限坐标")
        return cloud
    except WeldError:
        raise
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        raise WeldError("ERR_ICP", f"点云读取失败 · {exc}") from exc
