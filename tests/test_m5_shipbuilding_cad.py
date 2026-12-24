"""Shipbuilding topology regressions, using only synthetic Open CASCADE shapes."""
from io import BytesIO

import numpy as np
import pytest
from OCP.BRep import BRep_Builder
from OCP.BRepAdaptor import BRepAdaptor_Curve
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeEdge, BRepBuilderAPI_NurbsConvert
from OCP.BRepClass3d import BRepClass3d_SolidClassifier
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.Geom import Geom_BSplineCurve
from OCP.GeomAbs import GeomAbs_BSplineCurve
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TColgp import TColgp_Array1OfPnt
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_OUT, TopAbs_REVERSED
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS_Compound
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec

from weldstudio.cad.importer import _children, import_part, read_assembly, tessellate
from weldstudio.core.models import Workpiece
from weldstudio.welds import curved_detector
from weldstudio.welds.detector import detect_assembly_seams, detect_curved_seams, detect_fillets


def compound(*shapes):
    builder, shape = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(shape)
    for item in shapes:
        builder.Add(shape, item)
    return shape


def box(origin, size):
    return BRepPrimAPI_MakeBox(gp_Pnt(*origin), *size).Shape()


def joint(gap=0., length=120.):
    return (box((-length/2, -22., -8.), (length, 44., 8.)),
            box((-length/2, -3., gap), (length, 6., 25.)))


def nurbs(shape):
    return BRepBuilderAPI_NurbsConvert(shape, True).Shape()


def step(shape):
    stream = BytesIO()
    writer = STEPControl_Writer()
    assert writer.Transfer(shape, STEPControl_AsIs) == IFSelect_RetDone
    assert writer.WriteStream(stream) == IFSelect_RetDone
    return stream.getvalue()


def check_solids(geo):
    assert len(geo.solids) == 2 and geo.skipped_faces == 0
    for solid in geo.solids:
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(solid, props)
        assert props.Mass() > 0
        classifier = BRepClass3d_SolidClassifier(solid)
        classifier.Perform(gp_Pnt(2000., 2000., 2000.), 1e-7)
        assert classifier.State() == TopAbs_OUT
        classifier.Perform(props.CentreOfMass(), 1e-7)
        assert classifier.State() == TopAbs_IN
    for i, face in geo.faces.items():
        assert np.linalg.norm(face.normal) == pytest.approx(1.)
        np.testing.assert_allclose(geo.mesh.triangles[geo.face_ids == i], face.triangles, atol=1e-6)
        assert np.all(geo.mesh.face_normals[geo.face_ids == i] @ face.normal > 1-1e-6)
    assert sorted(w.length for w in detect_fillets(geo)) == pytest.approx([120., 120.])


def test_bspline_step_straight_roots_and_xcaf(tmp_path):
    path = tmp_path/"plates.step"
    path.write_bytes(step(compound(*map(nurbs, joint()))))
    _, geo = import_part(path)
    assert len(geo.edges) == 24
    for edge in geo.edges.values():
        assert BRepAdaptor_Curve(edge.shape).GetType() == GeomAbs_BSplineCurve
        assert edge.straight is True and edge.points.shape == (2, 3)
    check_solids(geo)
    for weld in detect_fillets(geo):
        assert abs(weld.points[0].xyz[1]) == pytest.approx(3.)
        assert weld.points[0].xyz[2] == pytest.approx(0.)
    parts, geometries, _ = read_assembly(path.read_bytes(), path.name)
    assert len(parts) == 2
    assert [w.length for w in detect_assembly_seams(parts, geometries)] == pytest.approx([120., 120.])


def spline(points):
    poles = TColgp_Array1OfPnt(1, len(points))
    for i, point in enumerate(points, 1):
        poles.SetValue(i, gp_Pnt(*point))
    knots, mult = TColStd_Array1OfReal(1, 2), TColStd_Array1OfInteger(1, 2)
    for i in (1, 2):
        knots.SetValue(i, float(i-1))
        mult.SetValue(i, len(points))
    curve = Geom_BSplineCurve(poles, knots, mult, len(points)-1)
    return BRepBuilderAPI_MakeEdge(curve).Edge()


@pytest.mark.parametrize("middle,end", [((10, 5, 0), (20, 0, 0)), ((100, 0, 0), (20, 0, 0)),
                                         ((10, 8, 0), (0, 0, 0))])
def test_bowed_backtracking_and_closed_splines(middle, end):
    shape = spline([(0, 0, 0), middle, end])
    geo = tessellate(compound(joint()[0], shape), curve_samples=9)
    edge, = [e for e in geo.edges.values() if e.shape.IsSame(shape)]
    assert edge.straight is False and len(edge.points) == 9


def test_placed_bspline_planes_and_fast_path(monkeypatch):
    a, b = joint()
    transform = gp_Trsf()
    transform.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(1., 2., 3.)), .91)
    transform.SetTranslationPart(gp_Vec(205000., -9892., 15000.))
    geo = tessellate(nurbs(compound(a, b)).Moved(TopLoc_Location(transform)))
    assert all(f.kind == "GeomAbs_BSplineSurface" for f in geo.faces.values())
    assert any(f.shape.Orientation() == TopAbs_REVERSED for f in geo.faces.values())
    check_solids(geo)
    expected = [np.array(gp_Vec(0., y, 1.).Transformed(transform).Coord())/np.sqrt(2) for y in (-1, 1)]
    for w in detect_fillets(geo):
        assert min(np.linalg.norm(n-w.approach_dir) for n in expected) <= 1e-6
    monkeypatch.setattr(curved_detector, "BRepAlgoAPI_Section", lambda *a: pytest.fail("planar section"))
    assert len(detect_curved_seams(geo)) == 2


def test_cross_part_rotation_gap_and_spline_plane():
    a, b = joint(.2)
    pose = (0., -1., 0., 5., 1., 0., 0., -20., 0., 0., 1., 7., 0., 0., 0., 1.)
    parts = [Workpiece(name, "step", b"", pose) for name in ("base", "web")]
    geo = {p.id: tessellate(nurbs(s)) for p, s in zip(parts, (a, b))}
    assert not detect_assembly_seams(parts, geo, gap_tol_mm=.1)
    seams = detect_assembly_seams(parts, geo, gap_tol_mm=.3)
    assert sorted(s.length for s in seams) == pytest.approx([120., 120.])
    for seam in seams:
        assert abs(seam.approach_dir[0]) == pytest.approx(1/np.sqrt(2))
        assert seam.approach_dir[2] == pytest.approx(1/np.sqrt(2))
        assert all(pt.xyz[2] == pytest.approx(7.) for pt in seam.points)


def test_spline_plane_against_cylinder():
    parts = [Workpiece(name, "step", b"") for name in ("base", "pipe")]
    geo = {parts[0].id: tessellate(nurbs(joint()[0])),
           parts[1].id: tessellate(BRepPrimAPI_MakeCylinder(12., 30.).Shape())}
    seam, = detect_assembly_seams(parts, geo)
    assert seam.length == pytest.approx(24*np.pi, rel=.01)
    assert all(p.xyz[2] == pytest.approx(0.) for p in seam.points)


def test_sew_inverted_disjoint_faces_step(tmp_path):
    # Independent copies share no edge identities. The rib and plate touch along
    # only a fraction of their end edges and must remain separate volumes.
    detached = [BRepBuilderAPI_Copy(f).Shape().Reversed() for s in joint() for f in _children(s, TopAbs_FACE)]
    path = tmp_path/"shells.stp"
    path.write_bytes(step(compound(*detached)))
    _, geo = import_part(path)
    assert geo.repaired_solids == geo.inverted_solids == 2
    assert len(geo.faces) == 12 and geo.mesh.volume == pytest.approx(120*(44*8+6*25))
    check_solids(geo)


def test_preserve_free_faces_and_fix_existing_negative_volume():
    a, b = joint()
    free = next(_children(box((500., 2., 3.), (6., 2., 2.)), TopAbs_FACE))
    g = tessellate(compound(a.Reversed(), b, free))
    assert g.inverted_solids == 1 and g.repaired_solids == 0 and len(g.faces) == 13
    check_solids(g)
    assert tessellate(a).shape.IsSame(a)
    single = tessellate(a.Reversed())
    assert single.inverted_solids == 1 and single.mesh.volume > 0
    g = tessellate(compound(*_children(a, TopAbs_FACE), free))
    assert len(g.solids) == g.repaired_solids == 1 and len(g.faces) == 7
    assert not detect_fillets(g)


@pytest.mark.parametrize("tilt,expected", [(5e-5, 2), (5e-3, 0)])
def test_long_edge_direction_and_both_end_projections(tilt, expected):
    a, b = joint(length=1200.)
    tr = gp_Trsf()
    tr.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(0., 1., 0.)), tilt)
    geo = tessellate(compound(a, b.Moved(TopLoc_Location(tr))))
    found = detect_fillets(geo)
    assert len(found) == expected
    for weld in found:
        assert weld.length == pytest.approx(1200.*np.cos(tilt), abs=1e-6)
        assert np.max(np.abs([p.xyz[2] for p in weld.points])) < 1e-8
    assert not detect_fillets(geo, gap_tol_mm=.02)


def test_no_convex_or_unsupported_outside_corner():
    a = box((0., 0., 0.), (90., 30., 8.))
    # The second plate meets the first at the outside edge only.
    outside = box((0., 30., 8.), (90., 8., 70.))
    for shape in (a, compound(a, outside), compound(*joint(.768)), compound(*joint(1.893))):
        geo = tessellate(nurbs(shape))
        assert not detect_fillets(geo)
        assert not detect_curved_seams(geo)
