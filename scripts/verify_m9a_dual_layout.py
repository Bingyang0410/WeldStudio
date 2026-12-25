"""Real Home snapshots only. No source CAD or project package is written."""
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepCheck import BRepCheck_Analyzer
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from weldstudio.app.main_window import MainWindow
from weldstudio.app.workcell_wizard import WorkcellSpec, install_workcell, prepare_workcell
from weldstudio.collision.checker import reference_collision
from weldstudio.collision.scene import build_dual_home_world, check_world
from weldstudio.cad.importer import import_part
from weldstudio.core.models import Project
from weldstudio.robot.layout import rotate_part_90, center_on_table
from weldstudio.robot.platforms import DUAL_PEDESTALS, ENV_GANTRY, ENV_TABLE
from weldstudio.robot.robot_lib import iaii_cas_root

ROOT = Path(r"E:\Welding Software\组立数模汇总\数模汇总")
ABB = iaii_cas_root()/"components"/"Robot"/"ABB"/"IRB2600-20_1.65.hecz"
CASES = (("Sample_asm.stp", "dual_floor_opposed"),
         ("1：3缩小版真实组立件/10-BM30B.STEP", "dual_gantry_inverted"))


def draft(path, mode):
    part, geo = import_part(ROOT/path)
    source = SimpleNamespace(project=Project(parts=[part]), geometry={part.id: geo})
    if geo.mesh.extents[1] > geo.mesh.extents[0]:
        rotate_part_90(source.project, source.geometry, part, "z", angle_deg=-90.)
    center_on_table(source.project, source.geometry)
    robot = ABB if ABB.is_file() else "weld6_demo"
    spec = WorkcellSpec(layout_mode=mode, table_preset="table_adaptive", robot=robot,
                        gantry_lateral_mm=-500. if ABB.is_file() else -260., part_mode="current")
    return prepare_workcell(source, spec)


OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"


def verify_solids(part, geo, robot_bounds):
    """Bound the gap independently of the tessellation of the STEP solids."""
    pose = np.reshape(part.matrix, (4, 4))
    checks = []
    for index, solid in enumerate(geo.solids, 1):
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(solid, box, False, True)
        corners = np.array(list(product(*np.reshape(box.Get(), (2, 3)).T)))
        world = corners @ pose[:3, :3].T+pose[:3, 3]
        lo, hi = world.min(0), world.max(0)
        distance, key = min((float(np.linalg.norm(np.maximum(np.maximum(a-hi, lo-b), 0.))), k)
                            for k, (a, b) in robot_bounds.items())
        checks.append(dict(solid=index, brep_valid=BRepCheck_Analyzer(solid).IsValid(),
                           aabb_lower_bound_mm=distance, nearest_body_box=key))
    return checks


def cross_check(project, kins, geometry, axes=None):
    """Compare full pair identities with the independent reference query."""
    def pairs():
        world = build_dual_home_world(project, kins, geometry, axes)
        return sorted(h.pair for h in check_world(world))

    fast = pairs()
    with reference_collision():
        reference = pairs()
    assert fast == reference
    return dict(axes_mm=axes, matched=True, count=len(fast), pairs=fast)


def verify(win, path, mode):
    start = perf_counter()
    source = ROOT/path
    digest = sha256(source.read_bytes()).hexdigest()
    cell = draft(path, mode)
    p, geometry, kins, layout = cell
    part = p.parts[0]
    geo = geometry[part.id]
    gantry = bool(layout.get("tracks"))
    world = build_dual_home_world(p, kins, geometry)
    hits = check_world(world)
    assert hits == list(layout["home_hits"])
    reference = cross_check(p, kins, geometry)
    meshes = {b.key: b.mesh for b in world.bodies}
    # Disjoint AABBs certify separation even for an open or compound part mesh.
    lo, hi = meshes["part:"+part.id].bounds
    robot_bounds = {b.key: meshes[b.key].bounds for b in (*world.robot_links, *world.torch, *world.positioners)}
    offsets = [np.linalg.norm(np.maximum(np.maximum(a-hi, lo-b), 0.)) for a, b in robot_bounds.values()]
    checks = verify_solids(part, geo, robot_bounds)
    supports = (ENV_GANTRY,) if gantry else DUAL_PEDESTALS
    floor = [float(meshes["fixture:"+key].bounds[0, 2]) for key in (ENV_TABLE, *supports)]
    assert all(meshes["fixture:"+key].is_volume for key in (ENV_TABLE, *supports))
    assert np.ptp(floor) < .001
    gaps = []
    for i, kin in enumerate(kins):
        base = meshes[f"link:Arm-{i+1}:"+kin.links[0]].bounds
        if gantry:
            seat = meshes["positioner:"+layout["tracks"][i].id].bounds
            gaps.append(float(seat[0, 2]-base[1, 2]))
        else:
            seat = meshes["fixture:"+supports[i]].bounds
            gaps.append(float(base[0, 2]-seat[1, 2]))
    assert max(map(abs, gaps)) < 1e-6
    install_workcell(win, cell)
    assert win.station.is_dual and win.station.home_hits == tuple(hits)
    win.select("robot", p.robots[1])
    win.actions_by_key["show_frames"].setChecked(True)
    win.actions_by_key["show_reach"].setChecked(False)
    win.resizeDocks([win.left, win.right], [336, 365], Qt.Horizontal)
    win.resizeDocks([win.bottom], [156], Qt.Vertical)
    QTest.qWait(120)
    view = win.viewport
    direction = (1.1, -4., 1.72) if gantry else (3.9, -1.55, 2.45)
    view.fit_workcell(win.station.view.world_points(), direction)
    view.renderer.ResetCameraClippingRange()
    view.render()
    QTest.qWait(340)
    shot = win.grab()
    assert (shot.width(), shot.height()) == (1860, 1220)
    image = "01_m9a_dual_gantry_cell.png" if gantry else "01b_m9a_dual_opposed_and_wizard.png"
    assert shot.save(str(OUT/image))
    assert digest == sha256(source.read_bytes()).hexdigest() == sha256(part.data).hexdigest()
    report = dict(file=source.name, layout=mode, sha256=digest, source_unchanged=True,
                  solids=len(geo.solids), faces=len(geo.faces), mesh_is_volume=bool(geo.mesh.is_volume),
                  mesh_watertight=bool(geo.mesh.is_watertight), solid_checks=checks,
                  support_mesh_is_volume={key: bool(meshes["fixture:"+key].is_volume)
                                          for key in (ENV_TABLE, *supports)},
                  extents_mm=geo.world_mesh(part).extents.tolist(), demo_fallback=not ABB.is_file(),
                  robot_part_aabb_lower_bound_mm=float(min(offsets)), skipped_faces=geo.skipped_faces,
                  robots=[k.model.name for k in kins], table_mm=layout["table_dims_mm"],
                  floor_z_mm=floor[0], floor_error_mm=float(np.ptp(floor)), mount_gap_mm=gaps,
                  base_matrices=layout["base_matrices"], overlap=layout["overlap"],
                  home_tcp_mm=[h["tcp_xyz"] for h in layout["home_torches"]],
                  home_status=layout["home_status"], contact_pairs=[h.pair for h in hits], home_check=reference,
                  image=image, size=[shot.width(), shot.height()], seconds=perf_counter()-start)
    if gantry:
        a, b = layout["home_positions"]
        # Synthetic static counterexample only, independent of the installed Home.
        overlap = cross_check(p, kins, geometry, {t.id: (0.,) for t in layout["tracks"]})
        assert any(all(k.startswith("positioner:") for k in pair) for pair in overlap["pairs"])
        report.update(coincident_saddle_check=overlap, stroke_mm=layout["gantry_stroke_mm"], clearance_height_mm=layout["gantry_height_mm"],
                      lateral_mm=layout["gantry_lateral_mm"], home_mm=[a, b], pitch_mm=b-a,
                      minimum_pitch_mm=layout["min_saddle_gap_mm"], saddle_clearance_mm=b-a-650.,
                      tracks=[t.id for t in layout["tracks"]])
    else:
        report.update(side=layout["opposed_axis"], clearance_mm=layout["clearance_mm"],
                      pedestal_heights_mm=[s["height_mm"] for s in layout["pedestals"]])
        if digest == SAMPLE_DIGEST:
            report["source_note"] = "该版本源文件读取时 OCCT 提示一条未解析引用，仅按成功导入的实体检查。"
    print(source.name, report["home_status"], report["solids"], gaps, floor, flush=True)
    return report


SAMPLE_DIGEST = "98c53299bd7743dce3ff4c1034365242a7a2399569e1bc422a89635aba445b75"


def main():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    OUT.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    win.resize(1860, 1220)
    win.show()
    try:
        report = {mode: verify(win, path, mode) for path, mode in CASES}
        report["scope"] = "仅检查两臂 Home 静态互碰及环境干涉，未执行协同轨迹规划。"
        path = OUT/"verify_m9a_dual_layout.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
        print(path)
        for _, mode in CASES:
            case = report[mode]
            assert case["home_status"] == "CLEAR" and not case["contact_pairs"]
            assert case["solid_checks"] and all(s["brep_valid"] for s in case["solid_checks"])
    finally:
        win.modified(False)
        win.close()


if __name__ == "__main__":
    main()
