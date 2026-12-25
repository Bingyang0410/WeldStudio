"""In-memory OCCT fixtures only. Production STEP files never enter the tests."""
import pytest
from OCP.BRep import BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakePolygon
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.TopAbs import TopAbs_FACE
from OCP.gp import gp_Pnt

from scripts.verify_real_models import measure
from weldstudio.cad.importer import _children, _volume
from weldstudio.cad.repair import repair_shape, _compound
from weldstudio.cad.validation import check_shape
from weldstudio.core.models import WeldError


def test_measure_uses_litres_and_occurrences():
    shape = BRepPrimAPI_MakeBox(100, 100, 100).Shape()
    row = measure(shape, check_shape(shape))
    assert row["counts"] == dict(SOLID=1, SHELL=1, FACE=6, EDGE=24, VERTEX=48)
    assert row["volume_l"] == pytest.approx(1.)
    assert row["valid"] and not row["issues"]
    assert row["dimensions_mm"] == pytest.approx([100.]*3, abs=1e-6)


def test_copy_progress_orientation_and_sewing():
    box = BRepPrimAPI_MakeBox(10, 20, 30).Shape()
    source = box.Reversed()
    messages = []
    result = repair_shape(source, progress=messages.append)
    assert result.valid and result.inverted == 1 and not source.IsSame(result.shape)
    assert _volume(source) < 0 < _volume(result.shape)
    assert [s["stage"] for s in result.stages] == [
        "copy", "sew", "faces", "normals", "contours", "mesh", "recheck"]
    assert any("法向发现问题" in m for m in messages)
    assert any("6/6" in m for m in messages)
    sheets = _compound([BRepBuilderAPI_Copy(f).Shape() for f in _children(box, TopAbs_FACE)])
    sewn = repair_shape(sheets, gap_mm=.005)
    assert sewn.valid and sewn.restored == 1 and sewn.gap_mm == .005
    assert sewn.stages[3]["message"] == "法向无变化"
    assert measure(sheets, ())["counts"]["SOLID"] == 0
    assert _volume(sewn.shape) == pytest.approx(6000.)


def open_polygon():
    poly = BRepBuilderAPI_MakePolygon()
    for x, y in [(0., 0.), (10., 0.), (10., 10.), (0., 10.), (0., .005)]:
        poly.Add(gp_Pnt(x, y, 0.))
    return poly.Wire()


def test_close_only_within_stitch_gap():
    wire = open_polygon()
    closed = repair_shape(wire, gap_mm=.01)
    assert closed.valid and BRep_Tool.IsClosed_s(closed.shape)
    assert not BRep_Tool.IsClosed_s(wire)
    rejected = repair_shape(wire, gap_mm=.001)
    assert not rejected.valid and rejected.issues[0].reason == "CAD_OPEN_CONTOUR"
    assert rejected.issues[0].subshape == "WIRE#1"


@pytest.mark.parametrize("gap", [0., -1., float("nan"), float("inf")])
def test_invalid_gap(gap):
    with pytest.raises(WeldError, match="缝合间隙"):
        repair_shape(open_polygon(), gap_mm=gap)
