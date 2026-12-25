"""Lossless 12-double trajectory pose contract.

The wire order is xyz millimetres followed by a row-major 3x3 rotation.
"""
from pathlib import Path
import struct
import numpy as np
from weldstudio.core.models import WeldError
from weldstudio.core.schema import check_matrix


def pose_to_12(matrix):
    a = np.asarray(matrix, dtype=float)
    if a.shape == (16,):
        a = a.reshape(4, 4)
    if a.shape != (4, 4) or not np.isfinite(a).all():
        raise WeldError("ERR_INVALID_MATRIX", "位姿必须是有限 4×4 矩阵")
    check_matrix(tuple(float(x) for x in a.flat))
    return tuple(float(x) for x in np.r_[a[:3, 3], a[:3, :3].reshape(-1)])


def pose_from_12(values):
    if len(values) != 12 or not np.isfinite(np.asarray(values, dtype=float)).all():
        raise WeldError("ERR_INVALID_MATRIX", "位姿记录必须包含 12 个有限 double")
    v = np.asarray(values, dtype=float)
    a = np.eye(4)
    a[:3, 3] = v[:3]
    a[:3, :3] = v[3:].reshape(3, 3)
    check_matrix(tuple(float(x) for x in a.flat))
    return a


def write_poses(path, matrices):
    data = b"".join(struct.pack("<12d", *pose_to_12(m)) for m in matrices)
    Path(path).write_bytes(data)
    return len(data) // 96


def read_poses(path):
    data = Path(path).read_bytes()
    if len(data) % 96:
        raise WeldError("ERR_INVALID_MATRIX", "位姿二进制长度不是 12-double 的整数倍")
    return [pose_from_12(struct.unpack("<12d", data[i:i+96]))
            for i in range(0, len(data), 96)]
