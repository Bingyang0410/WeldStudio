"""Shared rigid-transform conventions. Offsets map nominal world to measured world."""
from math import isfinite
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation

from weldstudio.core.models import CorrectionResult, WeldError
from weldstudio.core.schema import check_matrix


def number(value, label, low=-np.inf, high=np.inf):
    if (isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
            or not low <= value <= high):
        raise WeldError("ERR_CORRECTION", f"{label} 数值无效")
    return float(value)


def matrix(value):
    try:
        a = np.asarray(value, dtype=object)
        if a.shape not in ((4, 4), (16,)):
            raise ValueError
        check_matrix(tuple(a.flat))
        return a.astype(float).reshape(4, 4)
    except (TypeError, ValueError, OverflowError) as exc:
        raise WeldError("ERR_INVALID_MATRIX", "纠偏需要右手刚体矩阵") from exc


def rigid(rotation, translation):
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = translation
    return m


def transform(points, m):
    return np.asarray(points) @ m[:3, :3].T + m[:3, 3]


def result(m, method, confidence):
    if method not in ("manual", "touch", "icp"):
        raise WeldError("ERR_CORRECTION", "未知纠偏方式")
    return CorrectionResult(tuple(matrix(m).ravel().tolist()), method, number(confidence, "置信度", 0, 1))


def parameters(correction):
    """Extrinsic XYZ angles. At a pole fix the last rotation at zero."""
    m = matrix(correction.offset_matrix)
    if np.hypot(m[0, 0], m[1, 0]) < 1e-10:
        angles = [np.degrees(np.arctan2(-m[1, 2], m[1, 1])), -90*np.sign(m[2, 0]), 0.]
    else:
        angles = Rotation.from_matrix(m[:3, :3]).as_euler("xyz", degrees=True)
    return tuple(map(float, [*m[:3, 3], *angles]))


def observability(points, normals):
    centered = points-points.mean(axis=0)
    scale = max(1e-9, np.linalg.norm(centered, axis=1).max())
    system = np.column_stack([normals, np.cross(centered, normals)/scale])
    values = np.linalg.svd(system, compute_uv=False)
    return int(sum(values > values[0]*1e-4)), float(values[-1]/values[0]) if len(values) == 6 else 0.
