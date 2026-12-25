"""Configurable seam-detection constants and diagnostic predicates."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class WeldDetectionConfig:
    AngleDiffLimit: float = 5.0
    OverlapRatioDiffLimit: float = .1
    EdgeDistDiffLimit: float = .05
    MinTriArea: float = .001
    TriEobCrossDistLimit: float = .01
    DistLimit: float = 1.0
    AngleLimit: float = 10.0
    FaceAngleArray: tuple[float, float] = (10.0, 170.0)
    gap_limit_mm: float = 1.5
    size_diff_mm: float = 2.0
    area_ratio: float = .8


DEFAULT_WELD_CONSTANTS = WeldDetectionConfig()


def _reject(reason, measured, threshold, *, label=None):
    name = label or reason
    return f"Weld InValid {name}, 实测 {measured:g}, 阈值 {threshold:g}"


def reject_distance(value, limit=DEFAULT_WELD_CONSTANTS.DistLimit):
    if not isfinite(value) or value > limit:
        return _reject("Dist", value, limit)
    return None


def reject_angle(value, limit=DEFAULT_WELD_CONSTANTS.AngleLimit):
    if not isfinite(value) or value > limit:
        return _reject("Angle", value, limit)
    return None


def reject_angle_diff(value, limit=DEFAULT_WELD_CONSTANTS.AngleDiffLimit):
    if not isfinite(value) or value > limit:
        return _reject("AngleDiff", value, limit)
    return None


def reject_overlap_ratio(value, limit=DEFAULT_WELD_CONSTANTS.OverlapRatioDiffLimit):
    if not isfinite(value) or value < limit:
        return _reject("OverlapRatioDiff", value, limit)
    return None


def reject_edge_distance(value, limit=DEFAULT_WELD_CONSTANTS.EdgeDistDiffLimit):
    if not isfinite(value) or value > limit:
        return _reject("EdgeDistDiff", value, limit)
    return None


def reject_triangle_area(value, limit=DEFAULT_WELD_CONSTANTS.MinTriArea):
    if not isfinite(value) or value < limit:
        return _reject("MinTriArea", value, limit)
    return None


def reject_cross_distance(value, limit=DEFAULT_WELD_CONSTANTS.TriEobCrossDistLimit):
    if not isfinite(value) or value > limit:
        return _reject("TriEobCrossDist", value, limit)
    return None


def reject_face_angle(value, limits=DEFAULT_WELD_CONSTANTS.FaceAngleArray):
    low, high = limits
    if not isfinite(value) or not low <= value <= high:
        bound = low if value < low else high
        return _reject("FaceAngle", value, bound)
    return None


def reject_plate_pair(gap, size_diff, small_area, large_area, config=DEFAULT_WELD_CONSTANTS):
    if abs(gap) >= config.gap_limit_mm or gap == 0:
        return _reject("Gap", abs(gap), config.gap_limit_mm, label="PlateGap")
    if size_diff > config.size_diff_mm:
        return _reject("SizeDiff", size_diff, config.size_diff_mm)
    ratio = small_area / large_area if large_area > 0 else float("inf")
    if ratio > config.area_ratio:
        return _reject("AreaRatio", ratio, config.area_ratio)
    return None
