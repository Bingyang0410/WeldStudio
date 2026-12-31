"""Monotonic time is authoritative. No restoration decisions use wall time."""
from bisect import bisect_left
from dataclasses import asdict, dataclass, is_dataclass, replace
from hashlib import sha256
import json

from .contracts import SegmentAnchor


NS = 1_000_000_000


def compute_wps_snapshot_sha256(process):
    obj = asdict(process) if is_dataclass(process) else process
    if not isinstance(obj, dict):
        raise ValueError("请提供绑定的完整工艺快照")
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode("utf-8")).hexdigest()


def arc_length_mm(anchor: SegmentAnchor, t_mono_ns, *, start_ns=None):
    """Nominal constant-speed approximation, excluding acceleration, weave and coordinated motion."""
    origin = anchor.arc_on_mono_ns if anchor.arc_on_mono_ns is not None else start_ns
    if origin is None:
        return None
    return min(anchor.seam_length_mm, max(0., anchor.nominal_speed_mm_s*(t_mono_ns-origin)/NS))


@dataclass(frozen=True)
class AlignedPoint:
    t_mono_ns: int
    pass_index: int
    s_arc_mm: float | None
    clock_source: str

    @property
    def can_restore(self):
        return self.clock_source in ("arc_anchor", "mono_rel", "pose_anchor")


class ClockAligner:
    """One state per source; keep suspect samples in arrival order without inventing coordinates."""

    def __init__(self, anchor, *, segment_start_ns=None, max_jump_ns=5*NS):
        self.anchor = anchor
        self.start = segment_start_ns
        self.last = None
        self.max_jump_ns = max_jump_ns
        self.fault = False

    def align(self, t_mono_ns, t_wall_ns=None, *, arrival_ns=None, source="arc_anchor"):
        index = self.anchor.pass_index
        if t_mono_ns is None or source == "wall":
            if arrival_ns is None:
                raise ValueError("缺少到达时刻")
            return AlignedPoint(arrival_ns, index, None, "wall" if t_wall_ns is not None else "degraded")
        if self.last is not None and not 0 <= t_mono_ns-self.last <= self.max_jump_ns:
            self.fault = True
        self.last = t_mono_ns
        if self.fault or source == "degraded":
            return AlignedPoint(t_mono_ns, index, None, "degraded")
        if self.start is None:
            self.start = t_mono_ns
        if self.anchor.arc_on_mono_ns is not None and source != "mono_rel":
            return AlignedPoint(t_mono_ns, index, arc_length_mm(self.anchor, t_mono_ns), "arc_anchor")
        relative = replace(self.anchor, arc_on_mono_ns=None)
        return AlignedPoint(t_mono_ns, index, arc_length_mm(relative, t_mono_ns, start_ns=self.start), "mono_rel")

    def attach(self, frame, grid=None):
        point = self.align(frame.t_mono_ns, frame.t_wall_ns, arrival_ns=frame.t_mono_ns, source=frame.clock_source)
        if point.can_restore:
            if frame.clock_source == "pose_anchor" and frame.s_arc_mm is not None:
                return frame
            if grid:
                point = nearest_anchor(grid, frame.t_mono_ns)
        return replace(frame, s_arc_mm=point.s_arc_mm, clock_source=point.clock_source)


def nearest_anchor(grid, t_mono_ns):
    """Nearest point in a monotonic sensor grid. Ties select the earlier sample."""
    if not grid:
        raise ValueError("缺少传感器时间网格")
    i = bisect_left(grid, t_mono_ns, key=lambda p: p.t_mono_ns)
    return min(grid[max(0, i-1):i+1], key=lambda p: abs(p.t_mono_ns-t_mono_ns))


@dataclass(frozen=True)
class ArcInterval:
    pass_index: int
    on_ns: int
    off_ns: int


class ArcScanner:
    """Append-only sequence of (mono_ns, current_a) or (mono_ns, current_a, explicit_arc)."""

    def __init__(self, threshold_a=10., *, pass_index=0, bookmark=0):
        self.threshold_a = threshold_a
        self.pass_index = pass_index
        self.cursor = self.bookmark = bookmark
        self.on_ns = None

    def scan(self, samples):
        if len(samples) < self.cursor:
            raise ValueError("采样历史已缩短，不能沿用书签")
        pairs = []
        while self.cursor < len(samples):
            t, amps, *explicit = samples[self.cursor]
            self.cursor += 1
            active = bool(explicit[0]) if explicit else amps >= self.threshold_a
            if active and self.on_ns is None:
                self.on_ns = t
            elif not active and self.on_ns is not None:
                if t < self.on_ns:
                    raise ValueError("时钟异常，不能配对起收弧")
                pairs.append(ArcInterval(self.pass_index, self.on_ns, t))
                self.pass_index += 1
                self.on_ns = None
                self.bookmark = self.cursor
        return tuple(pairs)
