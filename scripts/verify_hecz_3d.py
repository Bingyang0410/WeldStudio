"""Verify every archived component and exercise real Qt/VTK library imports."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from weldstudio.cad.importer import import_part
from weldstudio.core.models import WeldError
from weldstudio.robot.robot_lib import default_layout_assets, iaii_cas_root


ROOT = iaii_cas_root()
COMPONENTS = ROOT/"components"
OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"
VIEWS = [
    ("Machine/FlipTable.hecz", "01_hecz_fliptable_3d.png"),
    ("Robot/ABB/IRB2600-20_1.65.hecz", "02_hecz_robot_3d.png"),
]


def measure(path):
    start = perf_counter()
    row = {"path": path.relative_to(ROOT).as_posix()}
    try:
        _, geometry = import_part(path)
        mesh = geometry.mesh
        if (mesh.is_empty or not np.isfinite(mesh.vertices).all()
                or not 0 <= mesh.faces.min() <= mesh.faces.max() < len(mesh.vertices)
                or len(mesh.faces) != len(geometry.face_ids)):
            raise RuntimeError(f"Invalid mesh: {path}")
        row.update(status="OK", vertices=len(mesh.vertices), triangles=len(mesh.faces),
                   mesh_count=mesh.metadata["mesh_count"], bounds_mm=mesh.bounds.tolist(),
                   dimensions_mm=mesh.extents.tolist())
    except WeldError as exc:
        row.update(status=exc.code, detail=exc.detail)
    row["duration_s"] = round(perf_counter()-start, 6)
    return row


def batch():
    paths = sorted(p for p in COMPONENTS.rglob("*") if p.suffix.lower() in {".hecz", ".hemz"})
    rows = [measure(p) for p in paths]
    layout = measure(default_layout_assets()["archive"])
    failed = [r["path"] for r in rows if r["status"] != "OK"]
    summary = dict(components=len(rows), components_ok=len(rows)-len(failed), rejected=failed,
                   default_layout=layout["status"], total_duration_s=round(
                       sum(r["duration_s"] for r in rows)+layout["duration_s"], 6))
    report = {"summary": summary, "components": rows, "default_layout": layout}
    (OUT/"verify_hecz_3d.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n",
                                          encoding="utf-8")
    print(summary, flush=True)
    if len(rows) != 217 or failed != ["components/Robot/KUKA/KR120_R3500_press.hecz"] or layout["status"] != "OK":
        raise RuntimeError("Unexpected component inventory or failure. See verify_hecz_3d.json")


def capture():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from weldstudio.app.library_dialog import LibraryDialog
    from weldstudio.app.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    for relative, filename in VIEWS:
        win = MainWindow()
        try:
            win.resize(1860, 1220)
            win.show()
            win.resizeDocks([win.bottom], [175], Qt.Vertical)
            app.processEvents()
            dialog = LibraryDialog(win, component_root=COMPONENTS,
                                   model_lib_root=OUT/"empty_library", robot_lib_root=OUT/"empty_templates")
            path = COMPONENTS/relative
            matches = dialog.asset_tree.findItems(path.stem, Qt.MatchExactly | Qt.MatchRecursive)
            node = next(x for x in matches if x.data(0, Qt.UserRole) == ("component", path))
            dialog.asset_tree.setCurrentItem(node)
            if not dialog.btn_asset_import.isEnabled():
                raise RuntimeError(dialog.asset_info.toPlainText())
            dialog.btn_asset_import.click()
            if not win.viewport.parts:
                raise RuntimeError(win.log_box.toPlainText())
            app.processEvents()
            win.viewport.orient()
            win.viewport.render()
            QTest.qWait(350)
            image = win.grab()
            if (image.width(), image.height()) != (1860, 1220) or not image.save(str(OUT/filename)):
                raise RuntimeError(f"Window capture failed: {image.size()}")
            print(filename, image.size(), flush=True)
        finally:
            win.modified(False)
            win.close()
            app.processEvents()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--screens-only", action="store_true")
    mode.add_argument("--batch-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.screens_only:
        batch()
    if not args.batch_only:
        capture()
