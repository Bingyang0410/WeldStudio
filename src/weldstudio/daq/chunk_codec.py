"""WSDAQCK1. Offsets point to the record length, byte_len includes that length.

All multi-byte fields are little-endian. A telemetry record may contain a
contiguous batch starting at its timestamp. The header records its rate.
"""
from hashlib import sha256
import json
from math import isfinite, isnan, prod
import os
from pathlib import Path
from struct import Struct
from typing import NamedTuple
import zlib

import numpy as np

from .contracts import CLOCKS, SOURCE_TYPES, ChunkMeta, FrameRecord, SourceConfig


MAGIC = b"WSDAQCK1"
MAX_CHUNK_BYTES = 16_000_000
HEADER = Struct("<8scHI")
RECORD = Struct("<IQfB")
COUNT = Struct("<I")
INDEX = Struct("<QfQI")
FOOTER = Struct("<Q32s8s")
MAX_ARRAY_BYTES = 64_000_000


def _inflate(data, shape, dtype):
    if not shape or any(type(i) is not int or i < 1 for i in shape):
        raise ValueError("无效的图像尺寸")
    size = prod(shape)*np.dtype(dtype).itemsize
    if size > MAX_ARRAY_BYTES:
        raise ValueError("帧尺寸过大")
    obj = zlib.decompressobj()
    raw = obj.decompress(data, size+1)
    if len(raw) != size or not obj.eof or obj.unused_data:
        raise ValueError("帧长度或压缩流不匹配")
    return np.frombuffer(raw, dtype=dtype).reshape(shape)


def encode_rgb8_zlib(arr):
    arr = np.asarray(arr)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 3 or not arr.size:
        raise ValueError("熔池帧应为 H×W×3 RGB8")
    return zlib.compress(np.ascontiguousarray(arr), level=6)


def decode_rgb8_zlib(data, shape):
    if len(shape) != 3 or shape[-1] != 3:
        raise ValueError("RGB8 帧须有三个通道")
    return _inflate(data, shape, "u1")


def _calibration(scale, offset):
    if not isfinite(scale) or not isfinite(offset) or scale <= 0:
        raise ValueError("温度标定无效")


def encode_thermal_u16_zlib(temp_c, scale, offset):
    _calibration(scale, offset)
    raw = np.rint((np.asarray(temp_c, dtype=float)-offset)/scale)
    if raw.ndim != 2 or not raw.size or not np.all((raw >= 0) & (raw <= 65535)):
        raise ValueError("温度超出 uint16 标定范围")
    return zlib.compress(np.ascontiguousarray(raw, dtype="<u2"), level=6)


def decode_thermal_u16_zlib(data, shape, scale, offset):
    _calibration(scale, offset)
    if len(shape) != 2:
        raise ValueError("温度场必须为二维")
    return _inflate(data, shape, "<u2").astype(float)*scale+offset


def encode_telemetry_block(samples_2d):
    samples = np.asarray(samples_2d, dtype="<f8")
    if samples.ndim != 2 or samples.shape[1] != 10 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError("传感器块应为有限的 N×10 数组")
    return samples.tobytes()


def decode_telemetry_block(data, n_channels=10):
    if n_channels != 10 or not data or len(data) % 80:
        raise ValueError("传感器块长度或通道数不符")
    samples = np.frombuffer(data, dtype="<f8").reshape(-1, n_channels)
    if not np.isfinite(samples).all():
        raise ValueError("传感器值必须为有限数")
    return samples


class IndexEntry(NamedTuple):
    t_mono_ns: int
    s_arc_mm: float | None
    offset: int
    byte_len: int

    @property
    def offset_range(self):
        return self.offset, self.offset+self.byte_len

    @property
    def payload_range(self):
        return self.offset+RECORD.size, self.offset+self.byte_len


def record_bytes(frame):
    # Includes per-record index and an upper bound on optional wall-clock JSON.
    return RECORD.size+INDEX.size+len(frame.payload)+21


def chunk_name(seq):
    if type(seq) is not int or not 0 <= seq <= 999999:
        raise ValueError("无效的块序号")
    return f"chunk-{seq:06d}.bin"


def relative_path(source_id, seq):
    if source_id not in SOURCE_TYPES:
        raise ValueError("未知数据源")
    return f"blocks/{source_id}/{chunk_name(seq)}"


def _end_time(cfg, frame):
    if cfg.source_id != "sensors":
        return frame.t_mono_ns
    return frame.t_mono_ns+round((len(frame.payload)//80-1)*1e9/cfg.rate_hz)


def write_chunk(path, cfg: SourceConfig, chunk_seq: int, records, *, shape=None, anchor=None):
    """Publish once; leave failed .part files for explicit recovery."""
    path = Path(path)
    relative = relative_path(cfg.source_id, chunk_seq)
    if path.name != chunk_name(chunk_seq) or path.exists() or path.is_symlink():
        raise ValueError("块路径不符或已存在")
    records = tuple(records)
    if not records or any((f.source_id, f.encoding) != (cfg.source_id, cfg.encoding) for f in records):
        raise ValueError("块为空或存在混合数据源")
    start = records[0].t_mono_ns
    end = _end_time(cfg, records[-1])
    info = dict(source_id=cfg.source_id, chunk_seq=chunk_seq, t_start_ns=start,
                encoding=cfg.encoding, scale_offset=cfg.scale_offset, rate_hz=cfg.rate_hz,
                n_channels={"video": 3, "thermal_field": 1, "telemetry": 10}[cfg.kind],
                simulated=True)
    if anchor is not None:
        info["nominal_motion"] = anchor.motion
    if shape is not None:
        info["shape"] = tuple(shape)
    if any(f.t_wall_ns is not None for f in records):
        info["wall_ns"] = [f.t_wall_ns for f in records]
    header = json.dumps(info, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    size = HEADER.size+len(header)+COUNT.size+FOOTER.size
    size += sum(RECORD.size+len(f.payload)+INDEX.size for f in records)
    if size > MAX_CHUNK_BYTES:
        raise ValueError("块超出 16 MB，须分块")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    digest = sha256()
    with part.open("xb") as stream:
        def emit(data):
            digest.update(data)
            stream.write(data)
        emit(HEADER.pack(MAGIC, b"<", 1, len(header)))
        emit(header)
        offset = stream.tell()
        for f in records:
            if cfg.source_id == "sensors":
                decode_telemetry_block(f.payload)
            arc = float("nan") if f.s_arc_mm is None else f.s_arc_mm
            emit(RECORD.pack(len(f.payload)+RECORD.size-4, f.t_mono_ns, arc, CLOCKS.index(f.clock_source)))
            emit(f.payload)
        table = stream.tell()
        emit(COUNT.pack(len(records)))
        for f in records:
            length = RECORD.size+len(f.payload)
            arc = float("nan") if f.s_arc_mm is None else f.s_arc_mm
            emit(INDEX.pack(f.t_mono_ns, arc, offset, length))
            offset += length
        stream.write(FOOTER.pack(table, digest.digest(), MAGIC))
        stream.flush()
        os.fsync(stream.fileno())
    if path.exists():
        raise FileExistsError(path)
    os.replace(part, path)
    return ChunkMeta(cfg.source_id, chunk_seq, start, end, size, digest.hexdigest(),
                     None if cfg.source_id == "sensors" else len(records), relative)


def _exact(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise ValueError("帧包截断")
    return data


def _layout(stream):
    size = stream.seek(0, os.SEEK_END)
    if not HEADER.size+FOOTER.size+COUNT.size < size <= MAX_CHUNK_BYTES:
        raise ValueError("无效的帧包长度")
    stream.seek(-FOOTER.size, os.SEEK_END)
    table, digest, tail = FOOTER.unpack(_exact(stream, FOOTER.size))
    stream.seek(0)
    magic, endian, version, length = HEADER.unpack(_exact(stream, HEADER.size))
    if ((magic, endian, version, tail) != (MAGIC, b"<", 1, MAGIC)
            or not HEADER.size+length < table < size-FOOTER.size-COUNT.size):
        raise ValueError("帧包标记、版本或偏移无效")
    stream.seek(table)
    count, = COUNT.unpack(_exact(stream, COUNT.size))
    if table+COUNT.size+count*INDEX.size+FOOTER.size != size or not count:
        raise ValueError("帧包尾索引长度无效")
    return size, table, digest, length, count


def _verify(stream, size, digest):
    stream.seek(0)
    remaining = size-FOOTER.size
    actual = sha256()
    while remaining:
        data = _exact(stream, min(262144, remaining))
        actual.update(data)
        remaining -= len(data)
    if actual.digest() != digest:
        raise ValueError("帧包摘要不一致")


def verify_chunk_footer(path):
    try:
        with Path(path).open("rb") as stream:
            size, _, digest, _, _ = _layout(stream)
            _verify(stream, size, digest)
        return True
    except (OSError, ValueError):
        return False


def _entries(stream, table, length, count):
    stream.seek(table+COUNT.size)
    offset = HEADER.size+length
    for _ in range(count):
        t, arc, pos, n = INDEX.unpack(_exact(stream, INDEX.size))
        if pos != offset or n <= RECORD.size or pos+n > table:
            raise ValueError("帧索引越界")
        yield IndexEntry(t, None if isnan(arc) else arc, pos, n)
        offset += n
    if offset != table:
        raise ValueError("帧包记录不完整")


def read_chunk_index(path):
    """Seek directly to the footer, without reading or inflating any payload."""
    with Path(path).open("rb") as stream:
        _, table, _, length, count = _layout(stream)
        return tuple(_entries(stream, table, length, count))


def read_chunk_header(path):
    with Path(path).open("rb") as stream:
        _, _, _, length, _ = _layout(stream)
        stream.seek(HEADER.size)
        return json.loads(_exact(stream, length))


def read_chunk_slice(path, offset_range=None, *, expected_sha256=None):
    with Path(path).open("rb") as stream:
        size, _, digest, _, _ = _layout(stream)
        _verify(stream, size, digest)
        if expected_sha256 is not None and digest.hex() != expected_sha256:
            raise ValueError("证据与封存摘要不符")
        a, b = (0, size) if offset_range is None else offset_range
        if type(a) is not int or type(b) is not int or not 0 <= a < b <= size:
            raise ValueError("证据区间越界")
        stream.seek(a)
        return _exact(stream, b-a)


def _record(stream, entry, info, wall):
    length, t, arc, clock = RECORD.unpack(_exact(stream, RECORD.size))
    s = None if isnan(arc) else arc
    if (t, s, length+4) != (entry.t_mono_ns, entry.s_arc_mm, entry.byte_len) or clock >= len(CLOCKS):
        raise ValueError("索引与原始记录不符")
    return FrameRecord(info["source_id"], t, wall, s, CLOCKS[clock], info["encoding"],
                       _exact(stream, entry.byte_len-RECORD.size))


def iter_chunk_records(path):
    info = read_chunk_header(path)
    with Path(path).open("rb") as stream:
        size, table, digest, length, count = _layout(stream)
        _verify(stream, size, digest)
        walls = info.get("wall_ns")
        if walls is not None and len(walls) != count:
            raise ValueError("墙钟辅助字段长度不符")
        entries = tuple(_entries(stream, table, length, count))
        stream.seek(HEADER.size+length)
        for i, entry in enumerate(entries):
            yield _record(stream, entry, info, walls[i] if walls else None)


def inspect_chunk(path):
    """Recover metadata from the published file, independent of SQLite/journal."""
    info = read_chunk_header(path)
    sid, seq = info["source_id"], info["chunk_seq"]
    relative = relative_path(sid, seq)
    if Path(path).name != chunk_name(seq):
        raise ValueError("块编号与文件名不符")
    kind, _ = SOURCE_TYPES[sid]
    cfg = SourceConfig(sid, kind, info["rate_hz"], MAX_CHUNK_BYTES, 1, MAX_CHUNK_BYTES,
                       info["encoding"], tuple(info["scale_offset"]), info["simulated"])
    with Path(path).open("rb") as stream:
        size, table, digest, length, count = _layout(stream)
        _verify(stream, size, digest)
        last = None
        for i, entry in enumerate(_entries(stream, table, length, count)):
            if not i and info["t_start_ns"] != entry.t_mono_ns:
                raise ValueError("起始时间不符")
            last = entry
        end = last.t_mono_ns
        if sid == "sensors":
            n, extra = divmod(last.byte_len-RECORD.size, 80)
            if extra or not n:
                raise ValueError("传感器记录损坏")
            end += round((n-1)*1e9/cfg.rate_hz)
        return ChunkMeta(sid, seq, info["t_start_ns"], end, size, digest.hex(),
                         None if sid == "sensors" else count, relative)
