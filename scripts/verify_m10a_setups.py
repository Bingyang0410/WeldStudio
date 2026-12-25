"""M10a acceptance. Production STEP and the archive round-trip stay in memory."""
from collections import Counter
from copy import deepcopy
import csv
from hashlib import sha256
from io import BytesIO, StringIO
import json
import os
from time import monotonic, sleep
from pathlib import Path

import numpy as np

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from weldstudio.app.main_window import MainWindow
from weldstudio.core.project_io import save_project, load_project
from weldstudio.app.workcell_wizard import _robot_source
from weldstudio.cad.importer import import_part
from weldstudio.robot.layout import auto_lay_flat_on_table, bearing_surface, place_gantry_inverted_workcell
from weldstudio.robot.layout import compute_gantry_stationing
from weldstudio.collision.scene import StaticScene, build_world, carrier_motion, check_world
from weldstudio.robot.kinematics import solve_ik
from weldstudio.trajectory.plan import weld_targets
from weldstudio.trajectory.program import make_program
from weldstudio.trajectory.diagnostics import fully_clear
from weldstudio.welds.setups import activate_setup, auto_split_double_sided_setups
from weldstudio.welds.editor import trim_weld
from weldstudio.robot.robot_lib import iaii_cas_root
from weldstudio.welds.classify import classify_project_welds
from weldstudio.welds.detector import detect_fillets

ROOT = Path(r"E:\Welding Software\组立数模汇总\数模汇总")
LB = ROOT/"1：3缩小版真实组立件"/"4-LB5M.STEP"
FR = ROOT/"FR116Q.STEP"
ABB = iaii_cas_root()/"components"/"Robot"/"ABB"/"IRB2600-20_1.65.hecz"
OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"
TARGET = OUT/"m10a_exports"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def prepare(path):
    assert path in (LB, FR)
    before = digest(path)
    part, geo = import_part(path)
    assert sha256(part.data).hexdigest() == before == digest(path)
    p, kin = _robot_source(ABB if ABB.is_file() else "weld6_demo")
    p.parts = [part]
    g = {part.id: geo}
    p.welds = detect_fillets(geo, part)
    for w in p.welds:
        w.work_angle_deg = 45. if ABB.is_file() else 70.
        w.travel_angle_deg = p.cell.travel_angle_deg
    flat = auto_lay_flat_on_table(p, g)
    data = dict(source=path.name, sha256_before=before, robot=kin.model.name, fallback=not ABB.is_file(),
                solids=len(geo.solids), watertight=bool(geo.mesh.is_watertight), detected=len(p.welds),
                extent_mm=flat.after_extents_mm, tilt_deg=flat.tilt_corrected_deg, yaw_deg=flat.yaw_corrected_deg,
                positions=dict(Counter(c.position_code for c in classify_project_welds(p).values())))
    print(data, flush=True)
    return p, g, kin, data


def coordinates(p):
    return np.asarray([[*pt.xyz, *pt.direction, *(pt.approach_dir or w.approach_dir), *w.approach_dir]
                       for w in p.welds for pt in w.points])


def verify_setups(p, g, data):
    p.setups = auto_split_double_sided_setups(p, g)
    assert len(p.setups) == 2
    data["setups"] = []
    old = classify_project_welds(p)
    overhead = {wid for wid, c in old.items() if c.position_code == "PD/4F"}
    assert set(p.setups[1].weld_ids) == overhead
    initial = coordinates(p)
    top = bearing_surface(p).top_z
    for setup in p.setups:
        activate_setup(p, setup.id)
        assert {w.id for w in p.welds if w.enabled} == set(setup.weld_ids)
        labels = classify_project_welds(p)
        positions = Counter(labels[wid].position_code for wid in setup.weld_ids)
        gap = abs(min(g[part.id].world_mesh(part).bounds[0, 2] for part in p.parts)-top)
        assert gap < 1e-5
        with BytesIO() as archive:
            save_project(p, archive)
            restored = load_project(archive)
        assert restored == p
        data["setups"].append(dict(id=setup.id, name=setup.name, count=len(setup.weld_ids), note=setup.flip_note,
                                   positions=dict(positions), gap_mm=float(gap), bearing_top_z=top,
                                   matrices=list(setup.part_matrices.values()), archive_in_memory_equal=True))
    assert positions == {"PB/2F": len(overhead)}
    assert all(w.approach_dir[2] > 0 for w in p.welds if w.id in overhead)
    turned = coordinates(p)
    maximum = 0.
    for _ in range(12):
        for item, reference in zip(p.setups, (initial, turned)):
            activate_setup(p, item.id)
            assert all(part.matrix == item.part_matrices[part.id] for part in p.parts)
            maximum = max(maximum, float(np.max(abs(coordinates(p)-reference))))
    assert maximum < 1e-5
    data.update(flipped_pd_to_pb=len(overhead), cycles=12, max_coordinate_or_direction_error=maximum,
                max_matrix_error=0.)
    print(data["source"], data["setups"], "drift", maximum, flush=True)


def lifted_home(p, k, w):
    # Retract along the local approach before moving the carriage. F8 checks the
    # actual Home pose at slide zero and the entire inbound transition.
    axes = compute_gantry_stationing(p, [w], k)[0]
    base = carrier_motion(p, k.model).delta(axes) @ np.reshape(k.model.base_matrix, (4, 4))
    target = weld_targets(p, w)[0][1]
    q = k.model.joint_zeros
    for lift in (30., 90., 160., 260., 360.):
        pose = target.copy()
        pose[:3, 3] += lift*pose[:3, 2]
        goal = np.linalg.inv(base) @ pose @ np.linalg.inv(np.reshape(p.cell.tcp_matrix, (4, 4)))
        solution = solve_ik(k, goal, prev_q=q).solution
        assert solution is not None
        q = solution.q_deg
    return q


def scan(win, setup, w, k):
    p = win.project
    assert p.active_setup_id == setup.id and w.enabled
    win.set_weld_enabled([a for a in p.welds if a.enabled and a is not w], False)
    assert [a.id for a in p.welds if a.enabled] == [w.id]
    home = k.model.joint_zeros if setup.id == "SETUP1" else lifted_home(p, k, w)
    p.programs = [make_program(p, k.model, [w], home_joints=home)]
    win.select("welds_root", None)
    start = monotonic()
    print("F8", setup.id, w.name, home, flush=True)
    win.actions_by_key["scan"].trigger()
    while win.station.busy and monotonic()-start < 480:
        QApplication.processEvents()
        sleep(.025)
    solved = win.station.solved
    assert solved is not None, win.log_box.toPlainText()[-600:]
    result = dict(id=setup.id, weld=w.name, length_mm=w.length, home_deg=list(home), status=solved.status,
                  samples=len(solved.frames), errors=solved.report.code_counts, duration_s=solved.duration_s,
                  checked_program_welds=[s.weld_id for s in solved.program.segments if s.phase == "weld"],
                  rail_mm=next(f.positioner_joints["gantry_track"][0] for f in solved.frames if f.phase == "weld"),
                  elapsed_s=monotonic()-start)
    print(result, flush=True)
    assert result["checked_program_welds"] == [w.id] and fully_clear(solved)
    return result


def compare_homes(project, g, kin, scans):
    """Record cross-clamping interference separately from the two verified runs."""
    p = deepcopy(project)
    checks = []
    for setup in p.setups:
        activate_setup(p, setup.id)
        robot = p.robots[0]
        scene = StaticScene(p, robot, kin, geometry=g)
        for run in scans:
            world = build_world(p, robot, kin, run["home_deg"], static_scene=scene)
            assert not world.diagnostics
            hits = check_world(world)
            if setup.id == run["id"]:
                assert not hits
            checks.append(dict(setup=setup.id, home_from=run["id"],
                               hit_pairs=[h.names for h in hits], contacts_mm=[h.point_mm for h in hits]))
    print("Home checks", checks, flush=True)
    return checks


def export(win, setup):
    results = []
    for ext, plugin in (("ls", "fanuc_ls"), ("mod", "abb_rapid"), ("jbi", "yaskawa_inform"),
                        ("md", None), ("json", None), ("csv", None)):
        name = "LB5M" if plugin else "LB5M_REPORT"
        base = TARGET/f"{name}.{ext}"
        saved = TARGET/f"{name}_{setup.id}.{ext}"
        result = win.export_robot_program(base, plugin) if plugin else win.export_process_report(base)
        assert result.content == saved.read_bytes() == result.text.encode("utf-8")
        assert result.filename == saved.name and not base.exists()
        expected = dict(setup_id=setup.id, setup_name=setup.name, flip_note=setup.flip_note)
        for key, value in expected.items():
            assert value in result.text
            if plugin:
                assert f"{key} = {value}" in result.text[:1800]
            if ext == "json":
                assert json.loads(result.text)[key] == value
            if ext == "csv":
                rows = list(csv.DictReader(StringIO(result.text)))
                assert rows and all(r[key] == value for r in rows)
        results.append(dict(file=saved.name, sha256=digest(saved)))
    return results


def capture(win, results, setup, w):
    win.actions_by_key["show_frames"].setChecked(False)
    win.actions_by_key["show_reach"].setChecked(False)
    win.resizeDocks([win.left, win.right], [426, 352], Qt.Horizontal)
    win.resizeDocks([win.bottom], [307], Qt.Vertical)
    win.tree.scrollToItem(win.weld_items[w.id], win.tree.ScrollHint.PositionAtCenter)
    times = [f.t_s for f in win.station.solved.frames if f.phase == "weld"]
    win.station.timeline.seek(times[len(times)//2])
    QTest.qWait(150)
    v = win.viewport
    v.fit_workcell(win.station.view.world_points(), (1.55, -4., 2.3))
    v.renderer.ResetCameraClippingRange()
    v.render()
    win.tabs.setCurrentIndex(0)
    win.log("装夹复核    ·    4-LB5M.STEP    ·    正面 35 条    /    原仰焊 37 条翻身后全部为 PB/2F")
    win.log("4-LB5M.STEP    /    双面装夹    ·    72 条识别焊缝    ·    每工步仅规划下列代表焊段")
    win.log(setup.name+"    ·    "+setup.flip_note)
    for record in results:
        win.log(f"{record['id']}    ·    {record['weld']}    ·    {record['length_mm']:.2f} mm    ·    "
                f"F8  {record['status']}    ·    {record['samples']} 站    ·    节拍 {record['duration_s']:.2f} s")
        win.log("已导出    "+"    /    ".join(f["file"] for f in record["exports"]))
    win.log("两面使用不同 Home，须分别装夹与复核。未验证翻身、换位、连续扫掠及实体控制器，严禁直接上机。")
    win.log_box.verticalScrollBar().setValue(win.log_box.verticalScrollBar().maximum())
    QTest.qWait(400)
    name = "01b_m10a_setup1_front.png" if setup.id == "SETUP1" else "01_m10a_double_sided_setups.png"
    shot = win.grab()
    assert (shot.width(), shot.height()) == (1860, 1220) and shot.save(str(OUT/name))
    return name


def verify(path, win):
    p, g, k, data = prepare(path)
    if path == LB:
        p.name = "LB5M"
        layout = place_gantry_inverted_workcell(p, g, k, gantry_height_mm=2020., gantry_lateral_mm=-800.)
        data.update(gantry_height_mm=layout["gantry_height_mm"], rail_length_mm=layout["gantry_stroke_mm"],
                    lateral_mm=layout["gantry_lateral_mm"])
    verify_setups(p, g, data)
    if path == LB:
        activate_setup(p, "SETUP1")
        # Retain all roots for the assignment display. Trim only the representative front run.
        original = next(w for w in p.welds if w.name == "W064")
        trimmed = trim_weld(original, 35., 35.)
        original.points = trimmed.points
        data.update(scope="正面 W064 两端各裁去 35 mm，背面 W024 全段。其余焊缝仅作分面，不纳入 CLEAR。",
                    home="正面使用原 Home，背面使用 W024 沿进枪方向退开 360 mm 的 IK 解。两面分别从导轨零位扫描。",
                    limitations="19 个实体合并网格非水密，包含检测仅对闭合分量有效。未规划实体翻转过程。")
        win.set_project(p, prepared_geometry=g, prepared_kin=k)
        win.show()
        QTest.qWait(180)
        data["scans"] = []
        for index, (item, name) in enumerate(zip(p.setups, ("W064", "W024"))):
            win.setup_combo.setCurrentIndex(index)
            w = next(w for w in p.welds if w.name == name)
            result = scan(win, item, w, k)
            result["exports"] = export(win, item)
            data["scans"].append(result)
            result["screenshot"] = capture(win, data["scans"], item, w)
        data["rail_home_checks"] = compare_homes(p, g, k, data["scans"])
    data["sha256_after"] = digest(path)
    assert data["sha256_before"] == data["sha256_after"]
    return data


def main():
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    TARGET.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    win.resize(1860, 1220)
    try:
        report = {path.name: verify(path, win) for path in (FR, LB)}
        filename = OUT/"verify_m10a_setups.json"
        filename.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
        print(filename)
    finally:
        win.modified(False)
        win.close()


if __name__ == "__main__":
    main()
