"""Tests for auto_lay_flat_on_table and align_face_to_table (arbitrary 3D tilt + skew)."""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from scipy.spatial.transform import Rotation

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.cad.importer import import_part
from weldstudio.core.models import Project, WeldError
from weldstudio.robot.layout import align_face_to_table, auto_lay_flat_on_table, bearing_surface
from weldstudio.robot.platforms import build_stable_workcell
from weldstudio.welds.classify import classify_project_welds
from weldstudio.welds.detector import detect_fillets


def _tilted_t_joint():
    part, geo = import_part(EXAMPLES / "t_joint_assembly.step")
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("xyz", [33.7, -21.4, 41.2], degrees=True).as_matrix()
    m[:3, 3] = [48200.0, -31500.0, 12750.0]
    part.matrix = tuple(m.ravel().tolist())
    return part, geo


def test_auto_lay_flat_eliminates_arbitrary_3d_tilt_and_skew():
    part, geo = _tilted_t_joint()
    p = Project(parts=[part])
    gmap = {part.id: geo}

    res = auto_lay_flat_on_table(p, gmap)
    assert res.source == "brep_exterior"
    assert res.tilt_corrected_deg > 10.0
    mesh = geo.world_mesh(part)
    lo, hi = mesh.bounds
    # Flush on Z=0 and centered on XY origin.
    assert lo[2] == pytest.approx(0.0, abs=1e-5)
    assert (lo[0] + hi[0]) * 0.5 == pytest.approx(0.0, abs=1e-5)
    assert (lo[1] + hi[1]) * 0.5 == pytest.approx(0.0, abs=1e-5)
    # Longest horizontal edge aligned along +X, original true T-joint dimensions restored.
    ext = hi - lo
    assert ext[0] >= ext[1] - 1e-3
    assert sorted(ext.tolist()) == pytest.approx(sorted(geo.mesh.extents.tolist()), abs=0.2)

    # Stiffener/web faces UP so fillets classify as flat PB/2F, not overhead PD/4F.
    p.welds = detect_fillets(geo, part)
    cls = classify_project_welds(p, gmap)
    assert len(p.welds) == 2
    assert all(c.position_code == "PB/2F" for c in cls.values())

    # Second call is idempotent.
    res2 = auto_lay_flat_on_table(p, gmap)
    assert res2.tilt_corrected_deg == pytest.approx(0.0, abs=1e-3)
    assert res2.yaw_corrected_deg == pytest.approx(0.0, abs=1e-3)


def test_auto_lay_flat_respects_worktable_and_risers_bearing_z():
    part, geo = _tilted_t_joint()
    p = Project(parts=[part])
    gmap = {part.id: geo}
    auto_lay_flat_on_table(p, gmap)
    build_stable_workcell(p, gmap, table_preset="table_compact", add_pedestal=False, add_risers=True)
    surface = bearing_surface(p)
    # Re-tilt the part above the table and lay it flat again onto the current bearing surface.
    m = np.eye(4)
    m[:3, :3] = Rotation.from_euler("xyz", [18.5, 27.3, -15.0], degrees=True).as_matrix()
    m[:3, 3] = [120.0, -85.0, 200.0]
    part.matrix = tuple(m.ravel().tolist())

    auto_lay_flat_on_table(p, gmap)
    lo, hi = geo.world_mesh(part).bounds
    assert lo[2] == pytest.approx(surface.top_z, abs=1e-5)
    assert (lo[0] + hi[0]) * 0.5 == pytest.approx(surface.center_xy[0], abs=1e-5)
    assert (lo[1] + hi[1]) * 0.5 == pytest.approx(surface.center_xy[1], abs=1e-5)


def test_align_face_to_table_planar_and_rejects_curved():
    part, geo = _tilted_t_joint()
    p = Project(parts=[part])
    gmap = {part.id: geo}
    # Pick any planar face from the T-joint and align it strictly downward.
    fid, face = next((k, f) for k, f in geo.faces.items() if f.normal is not None and len(f.triangles))
    align_face_to_table(p, gmap, part, fid)
    rot = np.reshape(part.matrix, (4, 4))[:3, :3]
    n_after = rot @ np.asarray(face.normal, float)
    assert n_after == pytest.approx([0.0, 0.0, -1.0], abs=1e-5)
    assert geo.world_mesh(part).bounds[0, 2] == pytest.approx(0.0, abs=1e-5)

    # Curved cylinder face on pipe_plate_assembly must raise a clear error.
    pipe_part, pipe_geo = import_part(EXAMPLES / "pipe_plate_assembly.step")
    p2 = Project(parts=[pipe_part])
    cyl_fid = next(k for k, f in pipe_geo.faces.items() if f.normal is None)
    with pytest.raises(WeldError, match="不是平面"):
        align_face_to_table(p2, {pipe_part.id: pipe_geo}, pipe_part, cyl_fid)


def test_ui_auto_lay_flat_and_picked_face_buttons(qtbot):
    win = MainWindow()
    qtbot.addWidget(win, before_close_func=lambda widget: widget.modified(False))
    win.setAttribute(Qt.WA_DontShowOnScreen, True)
    win.resize(1520, 960)
    win.show()
    qtbot.wait(120)

    part, geo = _tilted_t_joint()
    win.geometry[part.id] = geo
    win.project.parts.append(part)
    win.select("part", part, reset=True)

    # One-click auto lay flat button in properties panel.
    win.properties.fields["auto_lay_flat"].click()
    lo, hi = geo.world_mesh(part).bounds
    assert lo[2] == pytest.approx(0.0, abs=1e-5)
    assert (hi[0] - lo[0]) >= (hi[1] - lo[1]) - 1e-3

    # Simulate picking a planar face in 3D -> align_face_button enables and works.
    fid = next(k for k, f in geo.faces.items() if f.normal is not None and len(f.triangles))
    win.viewport.selection = (part.id, "face", fid)
    win._picked(part.id, "face", fid)
    assert win.align_face_button.isEnabled()
    win.align_face_button.click()
    rot = np.reshape(part.matrix, (4, 4))[:3, :3]
    n_after = rot @ np.asarray(geo.faces[fid].normal, float)
    assert n_after == pytest.approx([0.0, 0.0, -1.0], abs=1e-5)
    assert not win.align_face_button.isEnabled()
