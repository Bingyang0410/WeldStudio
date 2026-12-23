"""Real CAD, native container safety, package round trips and library/viewport integration."""
from io import BytesIO
import struct
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest
from PySide6.QtCore import Qt

from weldstudio.app.library_dialog import LibraryDialog, _AddModelDialog
from weldstudio.app.main_window import MainWindow
from weldstudio.cad import hecz
from weldstudio.cad.importer import import_part, read_geometry
from weldstudio.core.model_library import (
    add_library_item, library_item_file, list_library_items, read_library_thumbnail,
)
from weldstudio.core.models import Project, WeldError
from weldstudio.core.project_io import load_project, save_project
from weldstudio.robot.robot_lib import (
    default_layout_assets, iaii_cas_root, inspect_component_archive, read_archive_thumbnail,
)


ROOT = iaii_cas_root()/"components"
FLIP = ROOT/"Machine/FlipTable.hecz"
ABB = ROOT/"Robot/ABB/IRB2600-20_1.65.hecz"
KUKA = ROOT/"Robot/KUKA/KR100-2_HA.hecz"
DAMAGED = ROOT/"Robot/KUKA/KR120_R3500_press.hecz"
FANUC = ROOT/"Robot/Fanuc/M-20iA 35M.hemz"
LAYOUT = default_layout_assets()["archive"]


@pytest.mark.parametrize("path,counts,dimensions", [
    (FLIP, (1008, 790, 6), (900, 850, 1700)),
    (ABB, (61621, 52988, 15), (1430.973, 546.668, 1381.824)),
    (KUKA, (27542, 25619, 16), (2244.429, 1184, 2209.943)),
    (FANUC, (20443, 39667, 15), (1267.713, 530.192, 1682.981)),
    (LAYOUT, (78987, 112745, 38), (2527.325, 2200.036, 1899.998)),
])
def test_assembled_geometry_in_millimetres(path, counts, dimensions, iaii_assets):
    part, geo = import_part(path)
    mesh = geo.mesh
    assert part.data == path.read_bytes() and part.format == path.suffix[1:]
    assert (len(mesh.vertices), len(mesh.faces), mesh.metadata["mesh_count"]) == counts
    assert np.isfinite(mesh.vertices).all()
    assert 0 <= mesh.faces.min() <= mesh.faces.max() < len(mesh.vertices)
    assert mesh.units == "mm" and mesh.extents == pytest.approx(dimensions, abs=.01)
    assert np.array_equal(geo.face_ids, np.arange(1, len(mesh.faces)+1))
    assert mesh.visual.kind == "face"
    if path == FLIP:
        assert geo.edges and mesh.bounds[0] == pytest.approx([-450, -400, 0])
    if path == ABB:
        assert not geo.edges
        # Axis 6 flange at x=1030, centred at z=1260. A hidden reach envelope
        # or a row-major translation misread would swamp these physical bounds.
        tip = mesh.vertices[mesh.vertices[:, 0] > 1029.9]
        assert len(tip) > 3 and np.max(np.abs(tip[:, 2]-1260)) < 32
        assert mesh.bounds[0, 2] == pytest.approx(0, abs=.001)


@pytest.mark.parametrize("path", [FLIP, FANUC])
def test_project_and_user_library_roundtrip(path, tmp_path, iaii_assets):
    part, geo = import_part(path)
    project = tmp_path/"装配.weldproj"
    save_project(Project(parts=[part]), project)
    reopened, = load_project(project).parts
    assert reopened == part
    other = read_geometry(reopened).mesh
    assert np.array_equal(other.vertices, geo.mesh.vertices)
    assert np.array_equal(other.faces, geo.mesh.faces)
    assert np.array_equal(other.bounds, geo.mesh.bounds)
    item = add_library_item(path, root=tmp_path, category="robot")
    assert list_library_items(tmp_path) == [item]
    assert item.triangles == len(other.faces) and item.has_thumbnail
    assert item.dims_mm == pytest.approx(other.extents, abs=.002)
    assert library_item_file(item, tmp_path).read_bytes() == part.data
    assert read_library_thumbnail(item.id, tmp_path) == read_archive_thumbnail(path)


def test_truncated_source_rejected_everywhere(tmp_path, iaii_assets):
    for fn in (hecz.read_mesh, import_part, lambda p: add_library_item(p, root=tmp_path)):
        with pytest.raises(WeldError, match="ERR_PACKAGE"):
            fn(DAMAGED)
    assert not list(tmp_path.iterdir())


def _pack(value):
    """Small independent writer for the synthetic, non-executable test records below."""
    if value is None:
        return b"\xc0"
    if isinstance(value, bytes):
        return b"\xc5"+struct.pack(">H", len(value))+value
    if isinstance(value, str):
        return bytes([0xd9, len(value)])+value.encode()
    if isinstance(value, float):
        return b"\xcb"+struct.pack(">d", value)
    if isinstance(value, int):
        return bytes([value])
    if isinstance(value, dict):
        return bytes([0x80+len(value)])+b"".join(_pack(k)+_pack(v) for k, v in value.items())
    return b"\xdc"+struct.pack(">H", len(value))+b"".join(map(_pack, value))


def _body(*, first=0., index=2, cycle=False, direct=False, raw_indices=None, conflict=False):
    model, joint, part, geom, mesh, tri = [f"{n:032x}" for n in range(1, 7)]
    types = dict(zip([model, joint, part, geom, mesh, tri],
                     ["Model", "Joint", "Part", "GeomTriangleMesh", "TriangleMesh", "TriangleSet"]))
    records = []

    def record(key, **values):
        fields = [[name, "value", _pack(value)] for name, value in values.items()]
        if key == tri and raw_indices is not None:
            fields[-1][-1] = raw_indices
        if key == part and conflict:
            fields.append(["parent", "value", _pack(geom)])
        buf = _pack([key, fields])
        records.append(struct.pack("<I", len(buf))+buf)

    def translate(x, y, z):
        matrix = np.eye(4)
        matrix[:3, 3] = [x, y, z]
        return matrix.T.ravel().tolist()

    # Noncommuting chain: world translation, Z rotation, part and geometry offsets.
    record(model, position=translate(100, 200, 300))
    record(joint, parent=part if cycle else model,
           position=[0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.])
    record(part, parent=joint, geodata=geom, position=translate(10, 0, 0))
    record(geom, part=part, triangleMesh=mesh, position=translate(0, 20, 0))
    points = [[first, 0., 0.], [1., 0., 0.], [0., 2., 0.]]
    if direct:
        record(mesh, allVertexList=points, allTriangleList=[[0, 1, index]])
        del types[tri]
    else:
        record(mesh, ThisTriSet1=tri)
        record(tri, VertexArray=[3, 3, np.array(points).T.ravel().tolist()],
               VertexIndexArray=[0, 1, index])
    table = _pack(types)
    return b"binary"+b"".join(records)+table+struct.pack("<I", len(table))


def _zip(members):
    buf = BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as archive:
        for key, data in members.items():
            archive.writestr(key, data)
    return buf.getvalue()


@pytest.mark.parametrize("direct", [True, False])
def test_column_major_parent_first_and_axis_blocks(direct):
    mesh = hecz.parse_mesh(_body(direct=direct))
    np.testing.assert_allclose(mesh.vertices, [[80, 210, 300], [80, 211, 300], [78, 210, 300]])
    assert mesh.faces.tolist() == [[0, 1, 2]]


@pytest.mark.parametrize("data", [
    b"broken"+_body()[6:], _body()[:-1], _body()[:25], _body(first=float("nan")),
    _body(first=float("inf")), _body(index=3), _body(index=255), _body(cycle=True),
    _body(conflict=True), _body(raw_indices=b"\xdd\xff\xff\xff\xff"),
    _body(raw_indices=b"\x93\x00\x01\xcd"), _body(raw_indices=b"\x91"*90+b"\xc0"),
    b"binary"+b"\x91"*90+b"\xc0"+struct.pack("<I", 91),
])
def test_corrupt_inner_data_reports_package_error(data):
    with pytest.raises(WeldError, match="ERR_PACKAGE"):
        hecz.parse_mesh(data)
    with pytest.raises(WeldError, match="ERR_PACKAGE"):
        hecz.read_mesh(_zip({"part.hecz": data}))


@pytest.mark.parametrize("extra", ["../escape", r"bad\path", "NUL.txt", "asset:stream", "other.hemz"])
def test_checked_in_memory_zip_rejects_unsafe_or_ambiguous_members(extra):
    archive = _zip({"part.hecz": _body(), extra: b"data"})
    if extra == r"bad\path":
        # Windows ZipFile.writestr normalizes backslashes when creating the fixture.
        archive = archive.replace(b"bad/path", b"bad\\path")
        assert archive.count(b"bad\\path") == 2
    with pytest.raises(WeldError, match="ERR_PACKAGE"):
        hecz.read_mesh(archive)


def test_payload_bounds_and_metadata_only_contract(monkeypatch):
    archive = _zip({"part.hecz": _body()})
    monkeypatch.setattr(hecz, "MAX_BODY_BYTES", 4)
    assert inspect_component_archive(archive) == ["part.hecz"]
    assert read_archive_thumbnail(archive) is None
    with pytest.raises(WeldError, match="ERR_PACKAGE"):
        hecz.read_mesh(archive)


def test_messagepack_scalar_and_container_variants():
    assert hecz._decode(b"\x94\xc0\xc2\xc3\xff") == [None, False, True, -1]
    assert hecz._decode(b"\xca\x3f\x80\x00\x00") == 1.
    for tag, size in [(0xcc, 1), (0xcd, 2), (0xce, 4), (0xcf, 8)]:
        assert hecz._decode(bytes([tag])+bytes([255])*size) == 256**size-1
        assert hecz._decode(bytes([tag+4])+bytes([255])*size) == -1
    for i, size in enumerate([1, 2, 4]):
        payload = (1).to_bytes(size, "big")+b"x"
        assert hecz._decode(bytes([0xd9+i])+payload) == "x"
        assert hecz._decode(bytes([0xc4+i])+payload) == b"x"
    for i, size in enumerate([2, 4]):
        length = (1).to_bytes(size, "big")
        assert hecz._decode(bytes([0xde+i])+length+b"\xa1X\x02") == {"X": 2}
        assert hecz._decode(bytes([0xdc+i])+length+b"\x03") == [3]


def test_library_buttons_add_and_import_real_component(qtbot, tmp_path, monkeypatch, iaii_assets):
    win = MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen)
    qtbot.addWidget(win, before_close_func=lambda w: w.modified(False))
    dlg = LibraryDialog(win, component_root=ROOT, robot_lib_root=tmp_path, model_lib_root=tmp_path)
    dlg.setAttribute(Qt.WA_DontShowOnScreen)
    qtbot.addWidget(dlg)

    def choose(path):
        nodes = dlg.asset_tree.findItems(path.stem, Qt.MatchExactly | Qt.MatchRecursive)
        node = next(item for item in nodes if item.data(0, Qt.UserRole) == ("component", path))
        dlg.asset_tree.setCurrentItem(node)
        return node

    choose(DAMAGED)
    assert not dlg.btn_asset_import.isEnabled() and not dlg.btn_asset_save_user.isEnabled()
    assert "ERR_PACKAGE" in dlg.asset_info.toPlainText()
    choose(ABB)
    assert dlg.btn_asset_import.isEnabled() and dlg.btn_asset_save_user.isEnabled()
    assert not dlg.btn_asset_xcaf.isEnabled()
    monkeypatch.setattr(_AddModelDialog, "exec", lambda self: True)
    dlg.btn_asset_save_user.click()
    item, = list_library_items(tmp_path)
    assert item.category == "robot" and item.triangles == 52988
    dlg.tabs.setCurrentIndex(0)
    dlg.btn_asset_import.click()
    part, = win.project.parts
    assert part.name == ABB.name and part.id in win.viewport.parts
    assert win.viewport.parts[part.id][1].n_cells == 52988
    assert "包围盒" in win.log_box.toPlainText()
    node = choose(FLIP)
    dlg.asset_tree.itemDoubleClicked.emit(node, 0)
    assert [p.name for p in win.project.parts] == [ABB.name, FLIP.name]
