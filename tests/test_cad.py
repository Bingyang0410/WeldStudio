from math import dist

import numpy as np
import pytest
import trimesh
from OCP.BRep import BRep_Builder
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Pnt
from OCP.TopoDS import TopoDS_Compound

from weldstudio import EXAMPLES
from weldstudio.cad.importer import import_part, tessellate
from weldstudio.core.models import WeldError
from weldstudio.welds.creator import from_edge, move_part
from weldstudio.welds.detector import detect_fillets


@pytest.mark.parametrize("file,ys,half,solids", [
    ("t_joint_assembly.step", [-5, 5], 150, 3), ("l_bracket.step", [8], 100, 2)])
def test_step_roots(file, ys, half, solids):
    part, geo = import_part(EXAMPLES/file)
    assert len(geo.faces) == 6*solids and len(geo.edges) == 12*solids
    assert len(geo.solids) == solids and geo.shape is not None
    assert set(geo.face_ids) == set(geo.faces)
    assert len(geo.face_ids) == len(geo.mesh.faces)
    assert all(len(f.edge_ids) == 4 and np.isclose(np.linalg.norm(f.normal), 1) for f in geo.faces.values())
    seams = sorted(detect_fillets(geo, part), key=lambda w: w.points[0].xyz[1])
    assert len(seams) == len(ys)
    for w, y in zip(seams, ys):
        assert abs(w.length - 2*half) < .1
        assert dist(w.points[0].xyz, (-half, y, 0)) < .1
        assert dist(w.points[1].xyz, (half, y, 0)) < .1
        assert abs(w.points[0].groove_angle_deg - 90) < .5
        assert np.allclose(w.points[0].direction, [1, 0, 0])
        assert np.allclose(w.approach_dir, np.array([0, np.sign(y), 1])/np.sqrt(2))
    assert detect_fillets(geo, angle_range=(95, 110)) == []


def joint(gap, fused=False):
    a = BRepPrimAPI_MakeBox(gp_Pnt(-30, -12, -3), 60, 24, 3).Shape()
    b = BRepPrimAPI_MakeBox(gp_Pnt(-30, -2, gap), 60, 4, 8).Shape()
    if fused:
        return tessellate(BRepAlgoAPI_Fuse(a, b).Shape())
    builder, compound = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(compound)
    builder.Add(compound, a)
    builder.Add(compound, b)
    return tessellate(compound)


@pytest.mark.parametrize("gap,tol,n", [(0, 0, 2), (.5, .5, 2), (.51, .5, 0), (.2, .1, 0)])
def test_gap(gap, tol, n):
    assert len(detect_fillets(joint(gap), gap_tol_mm=tol)) == n


def test_single_solid_shared_edges():
    geo = joint(0, True)
    assert len(geo.solids) == 1
    assert len(detect_fillets(geo)) == 2


def test_convex_and_cylinder():
    assert detect_fillets(tessellate(BRepPrimAPI_MakeBox(5, 6, 7).Shape())) == []
    geo = tessellate(BRepPrimAPI_MakeCylinder(5, 10).Shape())
    assert any("Cylinder" in f.kind and f.normal is None for f in geo.faces.values())
    assert not detect_fillets(geo)


def test_manual_and_placement(demo, scene):
    part = demo.parts[0]
    geo = scene[part.id]
    weld = from_edge(part, geo, 1, "manual")
    demo.welds.append(weld)
    xyz = weld.points[0].xyz
    before = weld.points[0].direction
    m = np.eye(4)
    m[:2, :2] = [[0, -1], [1, 0]]
    m[:3, 3] = [5, -7, 13]
    move_part(demo, part, tuple(m.flat))
    assert np.allclose(weld.points[0].xyz, (m @ [*xyz, 1])[:3])
    assert np.allclose(weld.points[0].direction, m[:3, :3] @ before)
    new = from_edge(part, geo, 1, "manual")
    assert new.points == weld.points
    weld.flip()
    assert weld.points[0].xyz == new.points[-1].xyz
    assert np.allclose(weld.points[0].direction, -np.asarray(new.points[-1].direction))


def test_stl(tmp_path):
    path = tmp_path/"中文.stl"
    path.write_bytes(trimesh.creation.box([1, 2, 3]).export(file_type="stl"))
    part, geo = import_part(path)
    assert geo.mesh.volume == pytest.approx(6)
    assert len(geo.edges) == 18 and len(geo.face_ids) == 12
    assert from_edge(part, geo, 1, "S").length > 0
    assert not detect_fillets(geo)


def test_bad_stp(tmp_path):
    path = tmp_path/"bad.stp"
    path.write_bytes(b"not a STEP file")
    with pytest.raises(WeldError, match="ERR_CAD"):
        import_part(path)


def test_manual_root_has_outward_approach(demo, scene):
    part = demo.parts[0]
    geo = scene[part.id]
    edge = next(e for e in geo.edges.values()
                if np.allclose(e.points[:, 1:], [[-5, 0], [-5, 0]]))
    manual = from_edge(part, geo, edge.edge_id, "root")
    assert manual.approach_dir == pytest.approx(demo.welds[0].approach_dir)
    assert manual.name == "root" and manual.part_id == part.id


def test_tessellate_skips_degenerate_faces(monkeypatch):
    from OCP.BRep import BRep_Tool
    box = BRepPrimAPI_MakeBox(10., 10., 10.).Shape()
    real = BRep_Tool.Triangulation_s
    calls = {"n": 0}

    def fake_tri(face, loc):
        calls["n"] += 1
        return None if calls["n"] == 1 else real(face, loc)

    monkeypatch.setattr(BRep_Tool, "Triangulation_s", staticmethod(fake_tri))
    geo = tessellate(box)
    assert geo.skipped_faces == 1
    assert len(geo.faces) == 5
    assert len(geo.mesh.faces) > 0


def test_tessellate_fails_when_all_faces_empty(monkeypatch):
    from OCP.BRep import BRep_Tool
    box = BRepPrimAPI_MakeBox(10., 10., 10.).Shape()
    monkeypatch.setattr(BRep_Tool, "Triangulation_s", staticmethod(lambda face, loc: None))
    with pytest.raises(WeldError, match="STEP 无有效曲面"):
        tessellate(box)
