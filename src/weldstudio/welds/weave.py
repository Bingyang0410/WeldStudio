"""Pure weaving geometry. No Qt, VTK or controller dependencies."""
from dataclasses import dataclass, replace
from math import cos, pi, sin
from typing import Sequence

from weldstudio.core.models import WeldError
import numpy as np

SHAPES = ("zigzag", "sinusoid", "circular", "straight")

@dataclass(frozen=True)
class WeavePattern:
    shape: str = "zigzag"
    width_mm: float = 0.0
    frequency_hz: float = 1.5
    dwell_s: float = 0.2
    shape_mm: float = 0.0
    speed_mm_s: float = 1.0

    def __post_init__(self):
        if self.shape not in SHAPES:
            raise ValueError("weave shape must be zigzag, sinusoid, circular or straight")
        vals = (self.width_mm, self.frequency_hz, self.dwell_s, self.shape_mm, self.speed_mm_s)
        if not all(np.isfinite(v) for v in vals) or self.width_mm < 0 or self.width_mm > 20:
            raise ValueError("invalid weave dimensions")
        if self.frequency_hz < .1 or self.frequency_hz > 10 or self.dwell_s < 0 or self.dwell_s > 2:
            raise ValueError("invalid weave frequency or dwell")
        if self.speed_mm_s <= 0 or not 0 <= self.shape_mm <= 20:
            raise ValueError("weave speed must be positive")

@dataclass(frozen=True)
class WeaveSample:
    xyz: tuple[float, float, float]
    t_s: float
    offset_mm: float = 0.0
    source_index: int = 0
    normal: tuple[float, float, float] = (0., 0., 1.)
    dwell: bool = False
    distance_mm: float = 0.
    center: tuple = ()
    width_mm: float = 0.

    @property
    def point(self):
        return self.xyz

def _xyz(point):
    return np.asarray(getattr(point, "xyz", point), dtype=float)


def _unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-10:
        raise ValueError("摆动局部坐标系退化")
    return vector / length


def lateral_frames(weld):
    return [_unit(np.cross(p.direction, p.approach_dir or weld.approach_dir)) for p in weld.points]


def pattern_for(process, spec, speed=None):
    if spec is None or not (process.weave if spec.weave is None else spec.weave):
        return None
    if spec.weave_pattern == "straight":
        return None
    if not .1 <= spec.weave_width_mm <= 20:
        raise WeldError("ERR_WEAVE", "摆动单侧幅值须在 0.1–20 mm 内")
    return WeavePattern(spec.weave_pattern, spec.weave_width_mm, spec.weave_frequency_hz,
                        spec.weave_dwell_s, spec.weave_shape_mm, speed or spec.speed_mm_s or process.speed_mm_s)


def sample_weave(path_points: Sequence, pattern: WeavePattern, local_frames=None, *, step_mm=.5):
    """Arc-length wave phase excludes dwell time. Keep vertices and side extrema."""
    pts = np.asarray([_xyz(p) for p in path_points])
    if not len(pts):
        return ()
    distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    speed = pattern.speed_mm_s
    if pattern.shape == "straight" or not pattern.width_mm or len(pts) < 2:
        return tuple(WeaveSample(tuple(p), d/speed, source_index=i, distance_mm=d)
                     for i, (p, d) in enumerate(zip(pts, distances)))
    if np.any(np.diff(distances) <= 0):
        raise ValueError("摆焊路径存在零长段")
    if local_frames is None:
        normals = [_unit(np.cross(getattr(p, "direction", pts[min(i+1,len(pts)-1)]-pts[max(i-1,0)]),
                                  getattr(p, "approach_dir", None) or (0., 0., 1.)))
                   for i, p in enumerate(path_points)]
    else:
        normals = [_unit(np.asarray(n[1] if np.ndim(n) == 2 else n, float)) for n in local_frames]
    total = distances[-1]
    pitch = speed / pattern.frequency_hz
    step = max(.5, float(step_mm))
    if total/min(step, pitch/4) > 500000:
        raise ValueError("摆焊采样量过大，请分段规划")
    # Space optional stations between mandatory vertices and phase extrema.
    # A single global grid plus extra peaks creates spurious sub-step slivers.
    anchors = np.unique(np.r_[distances, np.arange(0., total, pitch/4)])
    def stations():
        yield 0.
        for a, b in zip(anchors, anchors[1:]):
            n = max(1, int((b-a)/step))
            for k in range(1, n):
                yield a+(b-a)*k/n
            yield b
    result = []
    hold = 0.
    for d in stations():
        if result and d-result[-1].distance_mm < 1e-9:
            continue
        j = min(np.searchsorted(distances, d, side="right")-1, len(pts)-2)
        u = (d-distances[j])/(distances[j+1]-distances[j])
        base = pts[j]*(1-u)+pts[j+1]*u
        normal = _unit(normals[j]*(1-u)+normals[j+1]*u)
        phase = d/pitch
        wave = sin(2*pi*phase)
        if pattern.shape == "zigzag":
            wave = 1-4*abs((phase+.25)%1-.5)
        if pattern.shape == "circular":
            base = base + _unit(pts[j+1]-pts[j])*(pattern.shape_mm or pattern.width_mm)*(1-cos(2*pi*phase))
        off = pattern.width_mm*wave
        sample = WeaveSample(tuple(base+normal*off), d/speed+hold, off, int(j+(u >= .5)),
                             tuple(normal), False, d, tuple(base), pattern.width_mm)
        result.append(sample)
        if pattern.dwell_s and pattern.shape in ("zigzag", "circular") and abs(abs(wave)-1) < 1e-10:
            hold += pattern.dwell_s
            result.append(replace(sample, t_s=sample.t_s+pattern.dwell_s, dwell=True))
    return tuple(result)


def envelope_polygon(samples):
    moving = [s for s in samples if not s.dwell and s.center]
    def edge(s, sign):
        return tuple(np.asarray(s.center)+sign*s.width_mm*np.asarray(s.normal))
    return tuple(edge(s, 1) for s in moving)+tuple(edge(s, -1) for s in reversed(moving))
