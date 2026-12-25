import numpy as np
import pytest
from weldstudio.welds.pose_io import pose_to_12, pose_from_12, write_poses, read_poses
from weldstudio.welds.constants import (
    DEFAULT_WELD_CONSTANTS, reject_distance, reject_angle, reject_plate_pair,
    reject_angle_diff, reject_overlap_ratio, reject_edge_distance,
    reject_triangle_area, reject_cross_distance, reject_face_angle,
)


def matrices():
    rng = np.random.default_rng(20261224)
    for _ in range(1000):
        a = np.eye(4)
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        w,x,y,z=q
        a[:3,:3] = [[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                    [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                    [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]
        a[:3,3] = rng.uniform(-1000,1000,3)
        yield a


def test_pose_roundtrip_1000():
    for m in matrices():
        np.testing.assert_allclose(pose_from_12(pose_to_12(m)), m, atol=1e-12, rtol=0)


def test_pose_binary_roundtrip(tmp_path):
    ms=list(matrices())[:8]
    path=tmp_path/"poses.bin"
    assert write_poses(path,ms)==8
    for got,want in zip(read_poses(path),ms):
        np.testing.assert_allclose(got,want,atol=1e-12,rtol=0)


@pytest.mark.parametrize("value,limit,fn", [(1.,1.,reject_distance), (1.,1.,reject_angle)])
def test_threshold_boundary(value,limit,fn):
    assert fn(value) is None
    assert fn(value+1e-9,limit) is not None


def test_plate_thresholds():
    c=DEFAULT_WELD_CONSTANTS
    assert reject_plate_pair(1.4,2.,.8,1.,c) is None
    assert reject_plate_pair(1.5,2.,.8,1.,c)
    assert reject_plate_pair(1.4,2.001,.8,1.,c)
    assert reject_plate_pair(1.4,2.,.81,1.,c)


@pytest.mark.parametrize("fn,threshold,inside,outside", [
    (reject_angle_diff, DEFAULT_WELD_CONSTANTS.AngleDiffLimit, 0., 1e-9),
    (reject_overlap_ratio, DEFAULT_WELD_CONSTANTS.OverlapRatioDiffLimit, 0., -1e-9),
    (reject_edge_distance, DEFAULT_WELD_CONSTANTS.EdgeDistDiffLimit, 0., 1e-9),
    (reject_triangle_area, DEFAULT_WELD_CONSTANTS.MinTriArea, 0., -1e-9),
    (reject_cross_distance, DEFAULT_WELD_CONSTANTS.TriEobCrossDistLimit, 0., 1e-9),
])
def test_six_scalar_constant_boundaries(fn, threshold, inside, outside):
    assert fn(threshold + inside) is None
    assert fn(threshold + outside) is not None


def test_face_angle_array_boundaries():
    low, high = DEFAULT_WELD_CONSTANTS.FaceAngleArray
    assert reject_face_angle(low) is None
    assert reject_face_angle(low - 1e-9) is not None
    assert reject_face_angle(high) is None
    assert reject_face_angle(high + 1e-9) is not None
