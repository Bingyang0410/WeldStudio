"""Reproducible M8b acceptance case using an original in-memory ribbed panel."""
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from OCP.BRep import BRep_Builder
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCP.gp import gp_Pnt
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopoDS import TopoDS_Compound

from weldstudio import EXAMPLES
from weldstudio.cad.importer import read_geometry
from weldstudio.collision.checker import check_project
from weldstudio.core.models import Project, Workpiece
from weldstudio.core.project_io import load_project, save_project
from weldstudio.trajectory.program import make_program
from weldstudio.welds.classify import classify_project_welds, classify_weld
from weldstudio.welds.creator import from_polyline
from weldstudio.welds.detector import detect_fillets

OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"


def panel():
    builder = BRep_Builder()
    compound = TopoDS_Compound()
    builder.MakeCompound(compound)
    for x, y, z, length, width, height in [
            (-148, -93, -12, 296, 186, 12), (-110, -68, 0, 10, 136, 74),
            (-100, -32, 0, 205, 9, 64), (-100, 28, 0, 205, 9, 64)]:
        builder.Add(compound, BRepPrimAPI_MakeBox(gp_Pnt(x, y, z), length, width, height).Shape())
    writer = STEPControl_Writer()
    writer.Transfer(compound, STEPControl_AsIs)
    data = BytesIO()
    assert writer.WriteStream(data) == IFSelect_RetDone
    part = Workpiece("双纵筋与横向肋板.step", "step", data.getvalue())
    geo = read_geometry(part)
    # Select the front flanks, their ends, the upright returns and the rear rib.
    def pick(w):
        x, y, z = w.points[0].xyz
        return z == 0 and (x == -110 or y in (-32, 28))

    welds = [w for w in detect_fillets(geo, part) if pick(w)]
    welds.sort(key=lambda w: w.points[0].xyz)
    for index, w in enumerate(welds, 1):
        w.name = f"W{index:03}"
    p = Project("船体分段 · 加筋板焊接", parts=[part], welds=welds)
    target, excluded = sorted((w for w in welds if w.length == 205), key=lambda w: w.points[0].xyz[1])
    return p, {part.id: geo}, target, excluded


def metrics(result):
    return dict(strategy=result.strategy, enabled=result.enabled_count, disabled=result.disabled_count,
                flipped=len(result.flipped_ids), order=[w.name for w in result.ordered_welds],
                before_travel_mm=result.before_travel_mm, after_travel_mm=result.after_travel_mm,
                reduction_mm=result.travel_reduction_mm, reduction_pct=result.travel_reduction_pct,
                before_min_spacing_mm=result.before_min_spacing_mm, after_min_spacing_mm=result.after_min_spacing_mm,
                before_mean_spacing_mm=result.before_mean_spacing_mm, after_mean_spacing_mm=result.after_mean_spacing_mm,
                summary=result.summary_zh)


def verify_package(p, geometry, excluded):
    with TemporaryDirectory(dir=OUT, prefix="m8b_") as folder:
        path = Path(folder)/"panel.weldproj"
        save_project(p, path)
        with ZipFile(path) as archive:
            rows = json.loads(archive.read("welds.json"))
        assert [w["id"] for w in rows if "enabled" in w] == [excluded.id]
        assert rows[-1]["enabled"] is False
        assert load_project(path) == p
    reports = check_project(p, geometry)
    cell = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
    program = make_program(p, cell.robots[0], p.welds)
    runs = [s.weld_id for s in program.segments if s.phase == "weld"]
    assert runs == [w.id for w in p.welds if w.enabled]
    assert set(runs) == set(reports) and excluded.id not in reports
    return dict(roundtrip=True, enabled_default_omitted=True, disabled_persisted=True,
                excluded=excluded.name, checked=len(reports), programmed=len(runs),
                all_explicit_checks=len(check_project(p, geometry, only_enabled=False)))


def desktop():
    os.environ["QT_SCALE_FACTOR"] = "1"
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from weldstudio.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    win.resize(1860, 1220)
    win.show()
    try:
        p, geometry, target, excluded = panel()
        win.set_project(p, prepared_geometry=geometry)
        win.resizeDocks([win.left, win.right], [365, 340], Qt.Horizontal)
        win.resizeDocks([win.bottom], [234], Qt.Vertical)
        for key in ("show_frames", "show_torch"):
            win.actions_by_key[key].setChecked(False)
        win.log(f"加筋板    ·    已载入 {len(p.welds)} 条角焊缝    ·    底板 12 mm，纵筋 9 mm，横肋 10 mm")
        win.weld_items[excluded.id].setCheckState(0, Qt.Unchecked)
        shortest = win.sequence_welds("shortest_travel")
        thermal = win.sequence_welds("thermal_balanced")
        assert shortest.after_travel_mm < shortest.before_travel_mm
        assert thermal.after_min_spacing_mm > thermal.before_min_spacing_mm
        assert thermal.after_mean_spacing_mm > thermal.before_mean_spacing_mm
        info = classify_project_welds(p, geometry)
        assert info[target.id].plate_thickness_mm == (12., 9.)
        assert all(i.plate_thickness_mm is None for i in info.values() if i.end_wrap)
        assert any(i.end_wrap for i in info.values())
        assert any(i.position_code == "PF/3F" for i in info.values())
        win.select("weld", target)
        app.processEvents()
        view = win.viewport
        view.camera_position = ((-325., -1320., 575.), (0., 0., 0.), (0., 0., 1.))
        center = win.focus_weld(target)
        assert np.allclose(center, (2.5, -32., 0.))
        assert view.weld_actors[excluded.id].GetProperty().GetOpacity() < 1.
        assert win.weld_items[excluded.id].checkState(0) == Qt.Unchecked
        win.tabs.setCurrentIndex(0)
        QTest.qWait(450)
        shot = win.grab()
        name = "02_m8b_weld_semantics_checkbox_sequence.png"
        assert (shot.width(), shot.height()) == (1860, 1220)
        assert shot.save(str(OUT/name))
        return dict(image=name, size=[shot.width(), shot.height()], focus=target.name,
                    focal_point_mm=center, parallel_scale=view.camera.parallel_scale,
                    shortest_travel=metrics(shortest), thermal_balanced=metrics(thermal),
                    persistence_and_gates=verify_package(p, geometry, excluded),
                    seams=[dict(name=w.name, position=info[w.id].display_label, length_mm=w.length,
                                end_wrap=info[w.id].end_wrap, enabled=w.enabled,
                                plate_thickness_mm=info[w.id].plate_thickness_mm) for w in p.welds])
    finally:
        win.modified(False)
        win.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = desktop()
    probes = [from_polyline("root", [(0, 0, 0), end], approach) for end, approach in [
        ((100, 0, 0), (0, -1, 1)), ((0, 0, 100), (1, 1, 0)),
        ((100, 0, 0), (0, -1, 0)), ((100, 0, 0), (0, -1, -1))]]
    result["position_labels"] = [classify_weld(w).display_label for w in probes]
    for w in probes:
        w.flip()
    assert result["position_labels"] == [classify_weld(w).display_label for w in probes]
    result["flip_invariant"] = True
    path = OUT/"verify_m8b_semantics.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(path)


if __name__ == "__main__":
    main()
