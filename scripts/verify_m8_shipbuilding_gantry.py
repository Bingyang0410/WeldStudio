"""Read-only shipbuilding validation. Never persist source data or project packages."""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from weldstudio.app.workcell_wizard import _robot_source
from weldstudio.cad.importer import import_part
from weldstudio.collision.scene import StaticScene, build_world
from weldstudio.export.base import export_program
from weldstudio.robot.layout import center_on_table, place_gantry_inverted_workcell, rotate_part_90
from weldstudio.robot.platforms import GANTRY_TRACK
from weldstudio.robot.robot_lib import iaii_cas_root
from weldstudio.trajectory.diagnostics import auto_heal_plan, diagnose_plan, fully_clear
from weldstudio.trajectory.plan import plan_program
from weldstudio.trajectory.program import make_program
from weldstudio.welds.classify import classify_project_welds
from weldstudio.welds.detector import detect_fillets
from weldstudio.welds.editor import trim_weld
from weldstudio.welds.sequencing import order_welds, apply_weld_order

SOURCE = Path(r"E:\Welding Software\组立数模汇总\数模汇总\1：3缩小版真实组立件")
ABB = iaii_cas_root()/"components"/"Robot"/"ABB"/"IRB2600-20_1.65.hecz"
OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"


def read_ship(name):
    path = SOURCE/(name+".STEP")
    part, geometry = import_part(path)
    digest = sha256(part.data).hexdigest()
    print(name, geometry.mesh.bounds, len(geometry.faces), len(geometry.solids), flush=True)
    welds = detect_fillets(geometry, part)
    print(len(welds), "fillets", flush=True)
    return part, geometry, welds, digest


def prepare(name, height):
    part, geo, seams, digest = read_ship(name)
    robot = ABB if ABB.is_file() else "weld6_demo"
    p, kin = _robot_source(robot)
    p.parts, p.welds = [part], seams
    geometry = {part.id: geo}
    if name == "10-BM30B":
        rotate_part_90(p, geometry, part, "z", angle_deg=-90.)
    center_on_table(p, geometry)
    labels = classify_project_welds(p, geometry)
    settings = (dict(gantry_height_mm=height, gantry_lateral_mm=-500.) if robot == ABB
                else dict(gantry_lateral_mm=-260.))
    result = place_gantry_inverted_workcell(p, geometry, kin, **settings)
    scene = StaticScene(p, kin.model, kin, geometry=geometry)
    world = build_world(p, kin.model, kin, kin.model.joint_zeros, static_scene=scene)
    floor_delta = abs(np.ptp([f.mesh.bounds[0, 2] for f in world.fixtures]))
    assert floor_delta < .001 and all(f.mesh.is_volume for f in world.fixtures)
    gap = world.positioners[0].mesh.bounds[0, 2]-world.robot_links[0].mesh.bounds[1, 2]
    assert abs(gap) < 1e-5
    for w in seams:
        w.work_angle_deg = 45. if robot == ABB else 70.
        w.travel_angle_deg = p.cell.travel_angle_deg
    data = dict(source=name, sha256=digest, robot=kin.model.name, demo_fallback=robot != ABB,
                solids=len(geo.solids), extents_mm=geo.world_mesh(part).extents.tolist(), detected=len(seams),
                positions=dict(Counter(c.position_code for c in labels.values())),
                end_wrap=[w.name for w in seams if labels[w.id].end_wrap],
                work_angle_deg=seams[0].work_angle_deg, travel_angle_deg=seams[0].travel_angle_deg,
                floor_error_mm=float(floor_delta), saddle_gap_mm=float(gap), table_mm=result["table_dims_mm"],
                stroke_mm=result["gantry_stroke_mm"], height_mm=result["gantry_height_mm"],
                lateral_mm=result["gantry_lateral_mm"], geometric_coverage_pct=result["assessment"]["coverage_pct"])
    return p, kin, geometry, scene, data


def solve(p, kin, scene):
    p.programs = [make_program(p, kin.model, p.welds)]
    start = perf_counter()
    solved = plan_program(p, kin.model, kin, p.welds, static_scene=scene, program=p.programs[0], use_rrt=True)
    result = metrics(solved)
    result["seconds"] = perf_counter()-start
    result["diagnosis"] = diagnose_plan(p, solved, kin).summary_zh
    print(result, flush=True)
    return solved, result


def metrics(solved):
    return dict(status=solved.status, stations=len(solved.frames), duration_s=solved.duration_s,
                conflicts=len(solved.report.conflicts), errors=solved.report.code_counts,
                rail_targets_mm=list(dict.fromkeys(f.positioner_joints[GANTRY_TRACK][0]
                                                   for f in solved.frames if f.phase == "weld")),
                pairs=dict(Counter(" / ".join(d.detail["names"]) for f in solved.frames
                                   for d in f.diagnostics if "names" in d.detail)))


def export(p, solved):
    assert fully_clear(solved) and solved.matches_source(p, p.robots[0])
    expected = [f.positioner_joints[GANTRY_TRACK][0] for f in solved.frames]
    patterns = {"fanuc_ls": (r"J1 = (-?[\d.]+) mm", "GP2:"),
                "abb_rapid": (r"CONST robtarget p\d+ := .*\[(-?[\d.]+),9E9", "9E9"),
                "yaskawa_inform": (r"EC\d{5}=(-?[\d.]+)", "ST1")}
    files = {}
    for plugin, (pattern, group) in patterns.items():
        output = export_program(plugin, p, solved, program_name="BM30BZ6")
        values = [float(v) for v in re.findall(pattern, output.text)]
        if plugin == "abb_rapid":
            joints = re.findall(r"CONST jointtarget j(\d+) := .*\[(-?[\d.]+),9E9", output.text)
            assert joints and all(abs(float(v)-expected[int(i)-1]) < 1e-8 for i, v in joints)
        assert group in output.text and len(values) == len(expected), (plugin, len(values))
        err = float(np.max(np.abs(np.subtract(values, expected))))
        assert err < 5.1e-7
        path = OUT/output.filename
        path.write_bytes(output.content)
        files[plugin] = dict(path=path.name, axis_frames=len(values), max_error_mm=err, warnings=output.warnings)
    return files


def unchanged(data):
    path = SOURCE/(data["source"]+".STEP")
    data["unchanged"] = sha256(path.read_bytes()).hexdigest() == data["sha256"]
    assert data["unchanged"]


def long_case():
    p, k, geometry, scene, data = prepare("10-BM30B", 1940.)
    # The full solid assembly stays in the collision scene for both programs.
    seam = next(w for w in p.welds if w.name == "W018")
    offset = 250.
    data.update(seam=seam.name, seam_mm=seam.length, selected_mm=[offset, seam.length],
                scope="仅 W018 后六个连续焊段。起始 250 mm 单列试算，其余焊缝仅分类。")
    p.welds = [trim_weld(seam, 0., seam.length-offset)]
    _, data["first_250_mm"] = solve(p, k, scene)
    length = (seam.length-offset)/6
    zones = [trim_weld(seam, offset+i*length, (5-i)*length) for i in range(6)]
    for i, w in enumerate(zones, 1):
        w.name = f"W018-{i:02}"
    # Deliberately interleave the zones for the ordering comparison, measuring
    # endpoint gaps only, independently of approaches, retracts and rail motion.
    data["input_order"] = [z.name for z in zones[::2]+zones[1::2]]
    p.welds = zones[::2]+zones[1::2]
    seq = order_welds(p.welds, allow_flip=False)
    apply_weld_order(p, seq)
    assert p.welds == zones
    data.update(sequence=seq.summary_zh, before_mm=seq.before_travel_mm, after_mm=seq.after_travel_mm)
    p.name = "10-BM30B  ·  W018（250 mm 至末端） ·  倒挂龙门六分区"
    solved, data["six_zones"] = solve(p, k, scene)
    if fully_clear(solved):
        assert len(data["six_zones"]["rail_targets_mm"]) == 6
        data["exports"] = export(p, solved)
        data["desktop"] = desktop(p, k, geometry, solved)
    unchanged(data)
    return data


def narrow_case():
    p, k, geo, scene, data = prepare("8-BK1AS", 2350.)
    p.welds = [next(w for w in p.welds if w.name == "W001")]
    data.update(seam="W001", seam_mm=p.welds[0].length, scope="窄间隙 W001 自愈，保留完整三实体碰撞场景。")
    solved, data["before"] = solve(p, k, scene)
    original = deepcopy(p)
    result = auto_heal_plan(p, k.model, k, solved=solved, geometry=geo)
    assert original == p and not result.cancelled
    data.update(healed=result.healed, attempts=[asdict(a) for a in result.attempts],
                summary=result.summary_zh, after=metrics(result.solved), original_unchanged=True)
    unchanged(data)
    return data


def desktop(p, kin, geometry, solved):
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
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
        win.set_project(p, prepared_kin=kin, prepared_geometry=geometry)
        win.actions_by_key["show_frames"].setChecked(False)
        win.actions_by_key["show_reach"].setChecked(False)
        station = win.station
        win.select("weld", p.welds[2])
        station.show_result(solved)
        frames = [f for f in solved.frames if f.weld_id == p.welds[2].id and f.phase == "weld"]
        frame = frames[len(frames)//2]
        station.timeline.seek(frame.t_s)
        win.table.scrollToItem(win.table.item(frame.segment_index, 0), win.table.ScrollHint.PositionAtCenter)
        win.resizeDocks([win.left, win.right], [342, 346], Qt.Horizontal)
        win.resizeDocks([win.bottom], [351], Qt.Vertical)
        app.processEvents()
        view = win.viewport
        view.fit_workcell(station.view.world_points(), (1.25, -3.8, 1.7))
        view.renderer.ResetCameraClippingRange()
        view.render()
        QTest.qWait(450)
        assert win.table.rowCount() and all(win.table.item(i, 0).text().strip() == "CLEAR"
                                            for i in range(win.table.rowCount()))
        shot = win.grab()
        assert (shot.width(), shot.height()) == (1860, 1220)
        name = "03_m8c_gantry_inverted_long_part_clear.png"
        assert shot.save(str(OUT/name))
        return dict(image=name, size=[shot.width(), shot.height()], time_s=frame.t_s,
                    rail_mm=frame.positioner_joints[GANTRY_TRACK][0])
    finally:
        win.modified(False)
        win.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"10-BM30B": long_case(), "8-BK1AS": narrow_case()}
    path = OUT/"verify_m8_shipbuilding_gantry.json"
    path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+"\n", encoding="utf8")
    print(path)


if __name__ == "__main__":
    main()
