import numpy as np
import pytest
import trimesh

from weldstudio.collision.checker import Obstacle, triangle_hits, check_project
from weldstudio.collision.torch import envelopes, pose, stations
from weldstudio.core.schema import check_matrix
from weldstudio.welds.creator import from_polyline


def test_clear_collision_and_adjust(demo, scene):
    near, far = demo.welds
    demo.parts[0].visible = False
    checked = check_project(demo, scene)
    assert checked[far.id].status == "CLEAR"
    report = checked[near.id]
    assert report.status == "COLLISION"
    assert len(report.samples) == 31
    assert [s.index for s in report.conflicts] == list(range(7, 18))
    assert report.conflicts[0].xyz == (-80., -5., 0.)
    assert "鹅颈" in str(report.conflicts[1].hits) and "枪体" in str(report.conflicts[1].hits)
    for s in report.samples:
        check_matrix(s.matrix)
    near.work_angle_deg = 68.
    assert all(r.status == "CLEAR" for r in check_project(demo, scene).values())


def test_nozzle_clearance(demo, scene):
    far = demo.welds[1]
    demo.cell.stickout_clearance_mm = 0.
    assert "喷嘴" in str(check_project(demo, scene)[far.id].conflicts[0].hits)


def test_overlapping_boxes_but_separate():
    a = trimesh.creation.icosphere(subdivisions=2)
    b = a.copy().apply_translation([1.6, 1.6, 0])
    assert (a.bounds[1] >= b.bounds[0]).all()
    assert not Obstacle(a).intersects(b)
    assert Obstacle(a).intersects(b.apply_translation([-.5, -.5, 0]))


def test_fully_enclosed():
    a = trimesh.creation.box([4, 4, 4])
    b = trimesh.creation.box([1, 1, 1])
    assert Obstacle(a).intersects(b)
    assert Obstacle(b).intersects(a)


@pytest.mark.parametrize("translation,hit", [((.6, .6, 0), False), ((.3, .3, 0), True),
                                             ((1, 0, 0), True), ((0, 0, .1), False)])
def test_coplanar(translation, hit):
    a = np.array([[[0., 0., 0.], [1, 0, 0], [0, 1, 0]]])
    assert triangle_hits(a, a+translation)[0] == hit


def test_pose_and_step(demo):
    w = from_polyline("short", [[1, 2, 3], [2, 2, 3]])
    assert len(list(stations(w, 10.))) == 5
    with pytest.raises(ValueError):
        list(stations(w, 0))
    w.travel_angle_deg = 20
    tcp = np.eye(4)
    tcp[:3, 3] = [1, 2, 4]
    demo.cell.tcp_matrix = tuple(tcp.flat)
    mat = pose(demo.cell, w, (1, 2, 3), (1, 0, 0))
    assert np.allclose(mat[:3, 3], [1, 2, 3]+mat[:3, :3] @ [1, 2, 4])
    assert mat[0, 2] == pytest.approx(-np.sin(np.deg2rad(20)))
    assert all(tool.is_volume for tool in envelopes(demo.cell).values())


def test_move_whole_assembly_preserves_avoidance(demo, scene):
    from weldstudio.welds.creator import move_part

    demo.welds[0].work_angle_deg = 68.
    initial = check_project(demo, scene)
    transform = np.array([[1., 0, 0, 10], [0, -1, 0, -20], [0, 0, -1, 5], [0, 0, 0, 1]])
    move_part(demo, demo.parts[0], tuple(transform.flat))
    moved = check_project(demo, scene)
    for key, r in moved.items():
        assert r.status == "CLEAR"
        assert np.allclose(np.reshape(r.samples[15].matrix, (4, 4)),
                           transform @ np.reshape(initial[key].samples[15].matrix, (4, 4)))
