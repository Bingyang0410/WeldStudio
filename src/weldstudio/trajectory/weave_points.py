"""Generate Cartesian stations, never reuse the centreline joint solution."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from weldstudio.welds.weave import sample_weave, lateral_frames


def weave_points(weld, pattern, poses):
    samples = sample_weave(weld.points, pattern, lateral_frames(weld))
    distances = np.asarray([d for d, _ in poses])
    # The station generator deliberately emits both one-sided orientations
    # at sharp polyline corners. Slerp needs strictly increasing abscissae.
    result, holds = [], {}
    for sample in samples:
        d = sample.distance_mm
        i = min(len(poses)-1, int(np.searchsorted(distances, d-1e-9)))
        if abs(distances[i]-d) <= 1e-8:
            j = int(np.searchsorted(distances, d+1e-8, side="right"))
            rotations = [pose[:3, :3] for _, pose in poses[i:j]]
        else:
            a, b = poses[i-1], poses[i]
            pair = Rotation.from_matrix(np.stack([a[1][:3, :3], b[1][:3, :3]]))
            rotations = [Slerp([a[0], b[0]], pair)(d).as_matrix()]
        if sample.dwell:
            holds[len(result)] = pattern.dwell_s
            rotations = rotations[-1:]
        for orientation in rotations:
            pose = np.eye(4)
            pose[:3, :3] = orientation
            pose[:3, 3] = sample.xyz
            result.append((d, pose))
    return result, holds
