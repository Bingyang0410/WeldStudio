"""L4 offline views. Display colours never enter the evidence stream."""
from dataclasses import replace
from functools import lru_cache
from time import monotonic_ns

import numpy as np

from .chunk_codec import (decode_rgb8_zlib, decode_thermal_u16_zlib, read_chunk_header,
                          read_chunk_index, read_chunk_slice, RECORD)
from .contracts import (CLOCKS, DAQ_SIMULATION_DISCLAIMER, DashboardFrame, HealthSnapshot,
                        SOURCE_TYPES, SPLIT_DROP_RATE_THRESHOLD, SPLIT_MIN_UI_FPS)
from .paths import checked
from .store import _db


def render_thermal_pseudocolor_rgb8(temp_c, *, vmin=None, vmax=None):
    """Iron palette for display only. Statistics always refer to the entire physical field."""
    values = np.asarray(temp_c, dtype=float)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("温度场应为有限的二维物理温度")
    stats = float(values.min()), float(values.max()), float(values.mean())
    lo = stats[0] if vmin is None else float(vmin)
    hi = stats[1] if vmax is None else float(vmax)
    if not np.isfinite([lo, hi]).all() or hi < lo:
        raise ValueError("伪彩范围无效")
    palette = np.array([[11, 14, 38], [59, 24, 99], [140, 35, 95], [213, 55, 48],
                        [249, 125, 28], [255, 203, 66], [255, 255, 237]])
    x = np.linspace(0, 1, len(palette))
    lut = np.column_stack([np.interp(np.linspace(0, 1, 256), x, c) for c in palette.T]).astype("u1")
    level = np.clip((values-lo)/(hi-lo if hi > lo else 1), 0, 1)
    return lut[np.rint(255*level).astype("u1")], stats


def _small(rgb):
    step = max(1, (max(rgb.shape[:2])+319)//320)
    image = rgb[::step, ::step]
    return dict(shape=image.shape, rgb8_hex=image.tobytes().hex())


def thermal_preview(temp):
    rgb, (low, high, mean) = render_thermal_pseudocolor_rgb8(temp)
    return dict(_small(rgb), min_c=low, max_c=high, mean_c=mean)


def health_color(state):
    return {"running": "green", "idle": "green", "degraded": "yellow",
            "error": "red", "stopped": "gray"}[state]


def disk_state(status):
    return "停写" if status.stopped else "告警" if status.warning else "正常"


def split_hint(drop_rate, ui_fps=None):
    reasons = []
    if drop_rate > SPLIT_DROP_RATE_THRESHOLD:
        reasons.append(f"丢帧率 {drop_rate:.1%} > 1%")
    if ui_fps is not None and ui_fps < SPLIT_MIN_UI_FPS:
        reasons.append(f"界面 {ui_fps:.1f} fps < 20")
    return "、".join(reasons)+"，建议拆分采集服务" if reasons else ""


@lru_cache(maxsize=1)
def _thermal_thumbnail(frame, shape, calibration):
    # Only the last compressed frame and its reduced colour image are retained.
    # The three temperature readings are computed on the full-resolution array.
    temp = decode_thermal_u16_zlib(frame.payload, shape, *calibration)
    step = max(1, (max(shape)+319)//320)
    low, high = float(temp.min()), float(temp.max())
    rgb, _ = render_thermal_pseudocolor_rgb8(temp[::step, ::step], vmin=low, vmax=high)
    return dict(_small(rgb), min_c=low, max_c=high, mean_c=float(temp.mean()))


def pull_live(pipeline, feed_id, max_hz=30):
    """Pull at most one memory snapshot. No files, callbacks or producer-side Qt dependencies."""
    frame = pipeline.feed.pull(feed_id, max_hz=max_hz)
    if frame is None:
        return None
    sources = {}
    for sid, data in frame.sources.items():
        lane = pipeline.channels[sid]
        with lane.condition:
            rate = lane.dropped/max(1, lane.count)
            last = lane.latest
            if sid == "sensors" and lane.pending:
                last = lane.pending[-1]
        data = dict(data, drop_rate=rate)
        if last and sid != "molten_pool":
            data.update(t_mono_ns=last.t_mono_ns, clock_source=last.clock_source, s_arc_mm=last.s_arc_mm)
            if sid == "thermal" and lane.shape:
                data.update(_thermal_thumbnail(last, tuple(lane.shape), lane.cfg.scale_offset))
        sources[sid] = data
    return replace(frame, sources=sources)


def _window(root, rid, t):
    with _db(root, readonly=True) as db:
        rows = db.execute("SELECT t_mono_ns,s_arc_mm,arc_flag,ch_no,v_min,v_max,v_mean FROM samples_index "
                          "WHERE run_id=? AND t_mono_ns BETWEEN ? AND ? ORDER BY t_mono_ns,ch_no",
                          (rid, max(0, t-59_999_999_999), t))
        grouped = {}
        for stamp, s, arc, ch, low, high, mean in rows:
            values = grouped.setdefault(stamp, (stamp, s, arc, []))[3]
            if ch != len(values):
                raise ValueError("包络索引不完整，请恢复索引")
            values.append((low, high, mean))
    return tuple(row for row in grouped.values() if len(row[3]) == 10)


def replay_frame(store, run_id, t_mono_ns=None):
    """Latest available indexed sample at or before the cursor, plus the last minute of envelopes."""
    manifest = store.load_manifest(run_id)
    root = store.run_dir(run_id)
    cursor = max((m.t_end_ns for m in manifest.chunks), default=0) if t_mono_ns is None else t_mono_ns
    sources, health = {}, []
    for sid in SOURCE_TYPES:
        meta = next((m for m in reversed(manifest.chunks) if m.source_id == sid and m.t_start_ns <= cursor), None)
        state = "degraded" if "PARTIAL" in manifest.flags else "idle"
        data, error = {}, None
        if meta:
            try:
                path = checked(root/meta.path)
                entry = next(e for e in reversed(read_chunk_index(path)) if e.t_mono_ns <= cursor)
                raw = read_chunk_slice(path, entry.offset_range, expected_sha256=meta.sha256)
                code = RECORD.unpack_from(raw)[3]
                data.update(t_mono_ns=entry.t_mono_ns, clock_source=CLOCKS[code], s_arc_mm=entry.s_arc_mm)
                header = read_chunk_header(path)
                if sid == "sensors":
                    data["envelope"] = _window(root, run_id, cursor)
                elif sid == "molten_pool":
                    data.update(_small(decode_rgb8_zlib(raw[RECORD.size:], header["shape"])))
                else:
                    data.update(thermal_preview(decode_thermal_u16_zlib(
                        raw[RECORD.size:], header["shape"], *header["scale_offset"])))
            except (OSError, ValueError, IndexError, KeyError, StopIteration) as exc:
                state, error = "error", str(exc) or "记录不可用"
        else:
            state, error = "stopped", "无对应帧"
        sources[sid] = data
        health.append(HealthSnapshot(sid, state, 0, 0, 0, 0., error, monotonic_ns()))
    return DashboardFrame("history", run_id, cursor, manifest.simulated, DAQ_SIMULATION_DISCLAIMER,
                          sources, tuple(health))
