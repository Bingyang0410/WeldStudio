"""M10c. Generated solid T-joint and the built-in six-axis demo cell only."""
from copy import copy, deepcopy
import csv
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO, StringIO
import json
import subprocess
import sys

from OCP.BRep import BRep_Builder
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt
from OCP.TopoDS import TopoDS_Compound
import pytest
import trimesh
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

from weldstudio import EXAMPLES
from weldstudio.app.main_window import MainWindow
from weldstudio.app.process_library_dialog import ProcessLibraryDialog
from weldstudio.cad.importer import read_geometry, tessellate
from weldstudio.core.models import (IDENTITY, Positioner, PositionerAxis, Project, Workpiece, WeldError,
                                    WeldProcess, uid)
from weldstudio.core.project_io import load_project, save_project
from weldstudio.core.schema import validate_pass
from weldstudio.export import export_program
from weldstudio.export.report import export_report
from weldstudio.robot import load_robot
from weldstudio.trajectory.diagnostics import fully_clear
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.program import process_for
from weldstudio.welds.creator import from_polyline
from weldstudio.welds.process_library import (
    MAX_BYTES, NOTICE, POSITIONS, apply_process_matches, export_process_library, load_builtin_process_library,
    load_process_library, preview_process_matches, validate_process_library_dict,
)


def cell():
    return load_project(EXAMPLES/"demo_mvp2_cell.weldproj")


def t_joint(base=20., rib=16.):
    compound, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(compound)
    builder.Add(compound, BRepPrimAPI_MakeBox(gp_Pnt(-150, -80, -base), 300, 160, base).Shape())
    builder.Add(compound, BRepPrimAPI_MakeBox(gp_Pnt(-150, 0, 0), 300, rib, 100).Shape())
    part = Workpiece("加筋件", "step", b"generated")
    w = from_polyline("T1", [(-100., 0., 0.), (100., 0., 0.)], (0., -1., 1.), part_id=part.id)
    return Project(parts=[part], welds=[w]), {part.id: tessellate(compound)}


@pytest.fixture
def library():
    return load_builtin_process_library()


def test_pure_import():
    subprocess.run([sys.executable, "-c", "import sys, weldstudio.welds.process_library as lib\n"
                    "assert len(lib.load_builtin_process_library().entries)==24\n"
                    "assert not any(n.startswith(('PySide6','vtk','pyvista')) for n in sys.modules)"], check=True)


def test_complete_bands_and_passes(library):
    bands = [(4, 6), (6, 10), (10, 14), (14, 20), (20, 30), (30, 40)]
    assert len(library.entries) == len({e.id for e in library.entries}) == 24
    assert set(POSITIONS) == {"PB/2F", "PF/3F", "PC/2G", "PD/4F"}
    for position in POSITIONS:
        for low, high in bands:
            entry = library.match(position, low)
            assert entry == library.match(position, high-.01) and entry.thickness_max_mm == high
            assert entry.thickness_min_mm == low and entry.position == position and NOTICE in entry.note
            for spec in entry.passes:
                validate_pass(asdict(spec), 45, 0)
            names = [s.name for s in entry.passes]
            if high > 12:
                assert names[0] == "Root" and names[-1] == "Cap"
                if low >= 14:
                    assert "Fill" in names
            else:
                assert len(names) == 1
        assert library.match(position, 40) and not library.match(position, 40.1)
        assert not library.match(position, 3.99)


@pytest.mark.parametrize("key,value", [
    ("current_a", 999), ("voltage_v", -1), ("travel_speed_mm_s", 0), ("arc_start_s", 0),
    ("arc_end_s", float("inf")), ("leg_size_mm", True), ("wire_diameter_mm", float("nan")),
    ("position", "XX"), ("thickness_min_mm", 6), ("thickness_max_mm", 201), ("weave_enabled", 1),
    ("passes", []), ("passes", [{"name": "bad", "height_offset_mm": 999}]),
    ("passes", [{"name": "bad", "work_angle_delta_deg": 70}]),
    ("passes", [{"name": "bad", "current_a": 10000}]),
])
def test_invalid_fields(library, key, value):
    raw = json.loads(json.dumps(asdict(library)))
    raw["entries"][0][key] = value
    with pytest.raises(WeldError, match="ERR_PROCESS_LIBRARY"):
        validate_process_library_dict(raw)


def test_closed_schema(library):
    for edit in (lambda raw: raw.update(schema="2"), lambda raw: raw["entries"][0].pop("note"),
                 lambda raw: raw["entries"][0].update(extra=True),
                 lambda raw: raw["entries"][1].update(id=raw["entries"][0]["id"]),
                 lambda raw: raw["entries"][0].update(thickness_max_mm=7)):
        raw = json.loads(json.dumps(asdict(library)))
        edit(raw)
        with pytest.raises(WeldError, match="ERR_PROCESS_LIBRARY"):
            validate_process_library_dict(raw)


def test_custom_files_and_rejection(tmp_path, library):
    path = tmp_path/"自定义.json"
    export_process_library(library, path)
    assert load_process_library(path) == library
    raw = json.loads(path.read_bytes())
    raw["entries"][0]["name"] = "试验自定义"
    path.write_text(json.dumps(raw), "utf8")
    custom = load_process_library(path)
    assert custom.entries[0].name == "试验自定义"
    export_process_library(custom, path)
    assert load_process_library(path) == custom
    with pytest.raises(WeldError):
        export_process_library(replace(custom, entries=()), path)
    assert load_process_library(path) == custom
    for data in (b"{[", b"\xff", b'{"schema":1,"schema":2}', b'{"schema":NaN}', b' '*MAX_BYTES+b'0'):
        path.write_bytes(data)
        with pytest.raises(WeldError, match="ERR_PROCESS_LIBRARY"):
            load_process_library(path)
    for bad in (tmp_path/".."/"escape.json", tmp_path/"bad.exe", tmp_path/"bad.json:ads.json",
                r"\\server\share\bad.json", "bad\0path.json"):
        with pytest.raises(WeldError, match="ERR_PROCESS_LIBRARY"):
            load_process_library(bad)
        with pytest.raises(WeldError, match="ERR_PROCESS_LIBRARY"):
            export_process_library(library, bad)


@pytest.mark.parametrize("base,rib,low,num", [(5., 8., 4, 1), (20., 16., 14, 3), (30., 35., 30, 5)])
def test_real_closed_plates(library, base, rib, low, num):
    p, g = t_joint(base, rib)
    row, = preview_process_matches(p, g, library)
    assert row.position == "PB/2F" and row.thickness_source == "估算板厚"
    assert row.thickness_mm == min(base, rib) and row.entry.thickness_min_mm == low
    assert sorted(row.estimate.parent_thicknesses_mm) == sorted((base, rib))
    assert row.pass_count == num
    assert row.estimated_time_s == pytest.approx(sum(200/s.speed_mm_s+row.entry.arc_start_s+row.entry.arc_end_s
                                                     for s in row.entry.passes))


def test_closed_and_open_stl(library):
    p, _ = t_joint()
    plates = [trimesh.creation.box((300, 160, 20)).apply_translation((0, 0, -10)),
              trimesh.creation.box((300, 16, 100)).apply_translation((0, 8, 50))]
    mesh = trimesh.util.concatenate(plates)
    p.parts[0].format = "stl"
    for opened in (False, True):
        if opened:
            mesh.update_faces(range(len(mesh.faces)-1))
        part = p.parts[0]
        part.data = mesh.export(file_type="stl")
        row, = preview_process_matches(p, {part.id: read_geometry(part)}, library)
        assert row.thickness_source == ("默认回退" if opened else "估算板厚")
        assert row.thickness_mm == (10 if opened else 16)


def test_saved_positioner_angles_survive_rebinding(library):
    p = cell()
    axis = (0., 0., 1., 0., 0., 1., 0., 0., -1., 0., 0., 0., 0., 0., 0., 1.)
    p.positioners = [Positioner("turntable", IDENTITY, axes=[PositionerAxis("revolute", axis)], id="ROT")]
    target = {"ROT": (180.,)}
    next(s for s in p.programs[0].segments if s.phase == "weld").positioner_targets = target
    row, = preview_process_matches(p, {}, library, default_thickness_mm=16)
    assert row.position == "PD/4F"
    apply_process_matches(p, [row])
    assert not apply_process_matches(p, [row]).created_processes
    assert [s.positioner_targets for s in p.programs[0].segments if s.phase == "weld"] == [target]*3
    with BytesIO() as f:
        save_project(p, f)
        assert load_project(f) == p


def test_no_solid_or_unique_back(library):
    p, g = t_joint()
    key = p.parts[0].id
    geo = g[key]
    # Duplicate the opposite face. Two equally close backs are ambiguous.
    back = next(f for f in geo.faces.values() if (f.triangles[:, :, 2] == -20).all())
    ambiguous = replace(geo, faces={**geo.faces, 999: copy(back)})
    for item in (None, {}, {key: replace(geo, solids=[])}, {key: replace(geo, mesh=None)}, {key: ambiguous}):
        for v in (6., 16., 48.):
            row, = preview_process_matches(p, item, library, default_thickness_mm=v)
            assert row.thickness_source == "默认回退" and row.thickness_mm == v
            assert (row.entry is None) == (v == 48)
    with pytest.raises(WeldError):
        preview_process_matches(p, g, library, default_thickness_mm=-1)


def test_selection_no_overwrite_and_atomicity(library):
    p, g = t_joint()
    w = p.welds[0]
    other = deepcopy(w)
    other.enabled, other.id = False, uid()
    p.welds.append(other)
    name = library.match("PB/2F", 16).name
    p.settings.append(WeldProcess(name))
    other.settings["weld_process"] = name
    assert len(preview_process_matches(p, g, library)) == 1
    rows = preview_process_matches(p, g, library, only_enabled=False)
    before = deepcopy(p)
    with pytest.raises(WeldError):
        apply_process_matches(p, rows, selected_weld_ids=[w.id, "missing"])
    assert before == p
    other.work_angle_deg = 88
    with pytest.raises(WeldError):
        apply_process_matches(p, rows)
    assert process_for(p, w).name == "默认"
    rows = preview_process_matches(p, g, library, only_enabled=False)
    invalid = replace(rows[1].entry, passes=(replace(rows[1].entry.passes[0], work_angle_delta_deg=5),))
    with pytest.raises(WeldError):
        apply_process_matches(p, [rows[0], replace(rows[1], entry=invalid)])
    assert process_for(p, w).name == "默认"
    result = apply_process_matches(p, rows, selected_weld_ids=[w.id])
    assert result.created_processes == (name+" (2)",) and result.applied_weld_ids == (w.id,)
    assert process_for(p, other).name == name and not process_for(p, other).passes
    assert not apply_process_matches(p, preview_process_matches(p, g, library)).created_processes


def test_apply_roundtrip_scan_and_exports(library):
    p = cell()
    w, = p.welds
    for value, count in ((5., 1), (24., 4), (16., 3)):
        result = apply_process_matches(p, preview_process_matches(p, {}, library, default_thickness_mm=value))
        assert result.total_passes == count
        assert len(p.programs[0].segments) == 1+4*count
        with BytesIO() as f:
            save_project(p, f)
            assert p == load_project(f)
    arm = p.robots[0]
    solved = plan_program(p, arm, load_robot(arm, p.assets), p.welds, program=p.programs[0], use_rrt=True)
    assert fully_clear(solved)
    specs = process_for(p, w).passes
    assert [s.name for s in specs] == ["Root", "Fill", "Cap"]
    for brand in ("fanuc_ls", "abb_rapid", "yaskawa_inform"):
        text = export_program(brand, p, solved).text
        for i, spec in enumerate(specs, 1):
            assert f"Pass {i} {spec.name}".lower() in text.lower()
            assert f"{spec.voltage_v:g}V {spec.current_a:g}A" in text
            assert (f"Travel {spec.speed_mm_s:g} mm/sec" if brand == "fanuc_ls" else f"{spec.speed_mm_s:g}mm/s") in text
    for fmt in ("md", "json", "csv"):
        text = export_report(p, solved, fmt=fmt).text
        assert all(s.name in text for s in specs)
        if fmt == "md":
            continue
        rows = json.loads(text)["welds"] if fmt == "json" else [
            r for r in csv.DictReader(StringIO(text)) if r["phase"] == "weld"]
        assert len(rows) == 3
        for row, spec in zip(rows, specs):
            assert row["pass_name"] == spec.name and row["process_name"] == process_for(p, w).name
            for key in ("current_a", "voltage_v", "speed_mm_s", "weave_width_mm"):
                assert float(row[key]) == getattr(spec, key)


def test_baseline_hashes():
    p = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    arm = p.robots[0]
    solved = plan_program(p, arm, load_robot(arm, p.assets), p.welds, program=p.programs[0])
    expected = [
        "4044d68cf8948f094272ac746980e5199640ec058c2bb88df740dba635890d7a",
        "8da2060ecaa923437a9ce9ef39aa60cb4a1b45340419acfa3734e14d6c98b1b2",
        "591bb0b06ce8f5648c28e115a00187216b74259363d4d5141a28be87b73e5ba4",
        "809c9406c26d86a9c8fa161ebdeac52952be468f05bb49decabb24f279c21e73",
        "ed3c7e0639dca8e7e9918bdb9da6f2990db7d81d24844421752abea5bf9103c7",
        "50ddf252825f9ca0f985e96e0abf5331edd1fddad490e2c42ba52d7f6ee262c1",
        "c4ffc7a8db897a9995e74a7ea552576723671ef14476e652fb07e5ebef60f22d",
        "2895e08bbb6228b6d60d04b3b5e5c030cc96e450cc3d5a1c2b51a6f1efaf6f94",
        "53efd35328565df8ba781e47fcbbc27659b91fbdcb9c00814d1a067e9a4d98dc",
    ]
    files = [export_program(plugin, p, solved, pose_mode=mode)
             for plugin in ("fanuc_ls", "abb_rapid", "yaskawa_inform")
             for mode in ("cartesian", "pulse" if plugin == "yaskawa_inform" else "joint")]
    files.extend(export_report(p, solved, fmt=f) for f in ("md", "json", "csv"))
    assert [sha256(f.content).hexdigest() for f in files] == expected


def test_qt_library_preview_apply_and_f8(qtbot, tmp_path, monkeypatch):
    win = MainWindow()
    win.setAttribute(Qt.WA_DontShowOnScreen)
    qtbot.addWidget(win, before_close_func=lambda obj: obj.modified(False))
    p = cell()
    win.resize(1860, 1220)
    # Keep the complete collision mesh but duplicate its CAD faces. The
    # ambiguous parent pair must follow the spinner instead of measuring 10.
    geometry = {part.id: read_geometry(part) for part in p.parts}
    for geo in geometry.values():
        geo.faces.update({-i: copy(face) for i, face in list(geo.faces.items())})
    win.set_project(p, prepared_geometry=geometry)
    win.show()
    win.select("welds_root", None)
    assert "船舶工艺库" in win.actions_by_key["process_library"].text()
    win.actions_by_key["scan"].trigger()
    qtbot.waitUntil(lambda: not win.station.busy, timeout=60000)
    assert fully_clear(win.station.solved)
    seen = []

    def exercise(dlg):
        seen.append(dlg)
        dlg.setAttribute(Qt.WA_DontShowOnScreen)
        dlg.show()
        assert dlg.library_table.rowCount() == 24
        dlg.position.setCurrentText("PB/2F")
        assert dlg.library_table.rowCount() == 6
        dlg.keyword.setText("GMAW")
        assert dlg.library_table.rowCount() == 2
        dlg.band.setCurrentIndex(1)
        assert dlg.library_table.rowCount() == 1
        path = tmp_path/"工艺库.json"
        dlg.export_file(path)
        raw = json.loads(path.read_bytes())
        raw["entries"][12]["name"] = "测试多道焊"
        path.write_text(json.dumps(raw), "utf8")
        dlg.import_file(path)
        assert dlg.library.entries[12].name == "测试多道焊"
        original = dlg.library
        messages = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *args: messages.append(args[-1]))
        path.write_text("{", encoding="utf8")
        dlg.import_file(path)
        assert dlg.library is original and messages and "JSON" in messages[0]
        assert "默认回退" in dlg.preview_table.item(0, 3).text()
        dlg.preview_table.item(0, 0).setCheckState(Qt.Unchecked)
        assert not dlg.apply_button.isEnabled()
        dlg.default_thickness.setValue(16.)
        assert not dlg.selected_rows()
        assert dlg.preview_table.item(0, 4).text() == "测试多道焊"
        assert dlg.preview_table.item(0, 7).text() == "3"
        dlg.select_all(True)
        assert dlg.apply_button.isEnabled()
        qtbot.mouseClick(dlg.apply_button, Qt.LeftButton)
        assert dlg.applied.total_passes == 3

    monkeypatch.setattr(ProcessLibraryDialog, "exec", exercise)
    qtbot.mouseClick(win.properties.fields["process_library"], Qt.LeftButton)
    assert seen and win.station.solved is None
    assert win.properties.pass_editor.table.rowCount() == 3
    assert "船舶工艺匹配" in win.log_box.toPlainText() and process_for(p, p.welds[0]).name == "测试多道焊"
    win.actions_by_key["scan"].trigger()
    qtbot.waitUntil(lambda: not win.station.busy, timeout=60000)
    assert fully_clear(win.station.solved)
    assert [s.pass_index for s in win.station.solved.program.segments if s.phase == "weld"] == [0, 1, 2]
