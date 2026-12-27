"""M11b offline benchmarks. Read only the three authorised STEP inputs, never persist CAD."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from weldstudio.cad.importer import import_part
from weldstudio.collision.scene import StaticScene
from weldstudio.core.models import Project
from weldstudio.core.standard_scenes import build_standard_scene
from weldstudio.export import build_ir, export_program
from weldstudio.welds.setups import auto_split_yaw180_setups, activate_setup
from weldstudio.robot.kinematics import fk, residuals, solve_ik
from weldstudio.robot.layout import auto_lay_flat_on_table
from weldstudio.trajectory.diagnostics import fully_clear
from weldstudio.trajectory.plan import plan_program
from weldstudio.welds.classify import classify_project_welds
from weldstudio.welds.detector import detect_fillets
from weldstudio.welds.editor import trim_weld

SOURCE = Path(r"E:\Welding Software\组立数模汇总\数模汇总\1：3缩小版真实组立件")
CASES = ("4-LB5M", "3-FR33", "10-BM30B")
OUT = Path(__file__).resolve().parents[1] / "outputs" / "mvp3_verification"
EXPORTS = OUT / "m11b_exports"


@contextmanager
def workcell(key, hashes):
    if key not in CASES:
        raise ValueError(key)
    path = SOURCE/(key+".STEP")
    before = sha256(path.read_bytes()).hexdigest()
    print("read", key, before, flush=True)
    try:
        part, geo = import_part(path)
        assert sha256(part.data).hexdigest() == before
        p, geos = Project(parts=[part]), {part.id: geo}
        auto_lay_flat_on_table(p, geos)
        p.welds = detect_fillets(geo, part)
        cell = build_standard_scene("zhongke_v1_large", p, geos, robot_source="zhongke_kr70_r2100")
        yield cell["project"], cell["kin"], geos
    finally:
        after = sha256(path.read_bytes()).hexdigest()
        hashes[key] = dict(before=before, after=after)
        print("read-only", key, after == before, flush=True)
        assert after == before


def demo_gantry(width=2093., *, wide=False):
    """One closed test coupon, two opposed welds for yaw or a single full-length seam."""
    import trimesh
    from weldstudio.cad.importer import read_geometry
    from weldstudio.core.models import Workpiece, WeldPoint, WeldSeam
    from weldstudio.robot.layout import place_gantry_inverted_workcell, center_on_table
    from weldstudio.app.workcell_wizard import _robot_source

    p, k = _robot_source("weld6_demo")
    y = 420. if wide else 0.
    mesh = trimesh.creation.box((max(width+120., 1400.), 2*y+180., 12.)).apply_translation((0., 0., 6.))
    part = Workpiece("合成板", "stl", mesh.export(file_type="stl"))
    p.parts = [part]
    g = {part.id: read_geometry(part)}
    center_on_table(p, g)
    for sign in ((1., -1.) if wide else (1.,)):
        pts = [WeldPoint((sign*x, -sign*y, 12.), (sign, 0., 0.)) for x in (-width/2, width/2)]
        normal = tuple(np.array((0., -sign, 1.))/np.sqrt(2.))
        p.welds.append(WeldSeam("W"+str(len(p.welds)+1), pts, normal, work_angle_deg=70.,
                                travel_angle_deg=0., part_id=part.id))
    place_gantry_inverted_workcell(p, g, k, gantry_lateral_mm=-260.-y)
    # Same verified retracted demo Home as the M10a gantry fixture.
    k.model.joint_zeros = (-97.1355572, -124.8113221, 110.9422645, -2.926876, -56.308219, 98.333867)
    return p, k, g


PATTERNS = {
    "fanuc_ls": r"J1 = (-?[\d.]+) mm",
    "abb_rapid": r"CONST robtarget p\d+ := .*?\[(-?[\d.]+),9E9",
    "yaskawa_inform": r"^EC\d{5}=(-?[\d.]+)",
    "kuka_krl": r"^DECL E6(?:AXIS|POS) WSP\d+=.*?\bE1 (-?[\d.]+)",
}


def audit_exports(p, solved, name, folder=None):
    """Compare the physical file fields and IR against every checked station, including transit."""
    from weldstudio.app.export_dialog import _commit_pair
    assert fully_clear(solved)
    ir = build_ir(p, solved)
    uid, = ir.external_units
    assert list(ir.external_units[uid]) == ["mm"]
    e1 = [f.positioner_joints[uid][0] for f in solved.frames]
    assert [pt.positioner_joints[uid][0] for pt in ir.points] == e1
    errors, files = {}, []
    for brand, pattern in PATTERNS.items():
        result = export_program(brand, p, solved, program_name=name)
        if p.active_setup_id:
            assert f"setup_id = {p.active_setup_id}" in result.text and "flip_note =" in result.text
            assert all(p.active_setup_id in f.filename for f in result.files)
        text = result.files[-1].text
        values = np.array([float(x) for x in re.findall(pattern, text, re.M)])
        assert len(values) == len(e1), (brand, len(values), len(e1))
        errors[brand] = float(abs(values-e1).max())
        assert errors[brand] < 1e-6
        files.extend(result.files)
    assert len({f.filename for f in files}) == len(files) == 5
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
        _commit_pair([folder/f.filename for f in files], files)
        for f in files:
            assert (folder/f.filename).read_bytes() == f.content
    return dict(max_error_mm=errors, points=len(e1),
                sha256={f.filename: sha256(f.content).hexdigest() for f in files})


def plan(p, k, geo, *, scene=None, **kw):
    scene = scene or StaticScene(p, k.model, k, geometry=geo)
    start = perf_counter()
    s = plan_program(p, k.model, k, [w for w in p.welds if w.enabled],
                     static_scene=scene, rrt_seed=20261223, **kw)
    elapsed = perf_counter()-start
    print(s.status, len(s.frames), s.report.code_counts, round(elapsed, 3), "s", kw, flush=True)
    return s, elapsed


def record(p, s, name, start_mm, *, moving=True):
    from weldstudio.robot.layout import TRACKING_SPEED_MM_S, TRACKING_STEP_MM
    assert fully_clear(s) and sum(seg.phase == "weld" for seg in s.program.segments) == 1
    p.programs = [s.program]
    w, = [w for w in p.welds if w.enabled]
    frames = [f for f in s.frames if f.phase == "weld"]
    axis = s.carrier.pos.axes[0]
    lo, hi = axis.operating_limit
    x = np.array([f.positioner_joints[s.carrier.pos.id][0] for f in frames])
    assert np.all((x >= lo) & (x <= hi))
    dx = abs(np.diff(x))
    speed = dx/np.diff([f.t_s for f in frames])
    assert dx.max() <= TRACKING_STEP_MM+1e-7 and speed.max() <= TRACKING_SPEED_MM_S+1e-6
    assert (np.ptp(x) > 1.) if moving else (np.ptp(x) == 0.)
    if moving:
        assert np.all(np.diff(x) > 0) or np.all(np.diff(x) < 0)
    return dict(status=s.status, robot=p.robots[0].name, weld=w.name, from_mm=start_mm,
                to_mm=start_mm+w.length, length_mm=w.length, work_deg=w.work_angle_deg,
                travel_deg=w.travel_angle_deg, approach_mm=s.program.segments[2].approach_mm,
                duration_s=s.duration_s, points=len(s.frames), weld_points=len(x),
                e1_start_mm=x[0], e1_end_mm=x[-1], e1_limits_mm=[lo, hi],
                e1_abs_step_mm=[dx.min(), dx.max()], e1_max_speed_mm_s=speed.max(),
                tracking=moving, use_rrt=True, rrt_transitions=s.transitions_rrt,
                exports=audit_exports(p, s, name, EXPORTS))


def rejected(p, s, w):
    from weldstudio.core.models import WeldError
    assert not fully_clear(s)
    blocked = {}
    for brand in PATTERNS:
        try:
            export_program(brand, p, s)
        except WeldError as err:
            assert err.code == "ERR_EXPORT_UNSAFE"
            blocked[brand] = err.code
    assert len(blocked) == 4
    events = [dict(index=i, phase=f.phase, distance_mm=sample.distance_mm, xyz=sample.xyz,
                   axes=f.positioner_joints, hits=sample.hits,
                   diagnostics=[dict(code=d.code, detail=d.detail) for d in f.diagnostics])
              for i, (f, sample) in enumerate(zip(s.frames, s.report.samples, strict=True)) if sample.codes]
    assert any(e["phase"] == "weld" and e["hits"] for e in events)
    return dict(status=s.status, weld=w.name, from_mm=0., to_mm=w.length, points=len(s.frames),
                work_deg=w.work_angle_deg, travel_deg=w.travel_angle_deg, use_rrt=False,
                conflict_stations=len(events), weld_conflict_stations=sum(e["phase"] == "weld" for e in events),
                approach_mm=s.program.segments[2].approach_mm,
                reason="距起点约 55 mm 的横筋根部 15×15 mm 过焊孔附近焊中碰撞。转场绕障无法消除焊中干涉，禁止全长导出。",
                codes=s.report.code_counts, events=events, refused=blocked)


def bm30b(p, k, g, *, speedups):
    w, = [w for w in p.welds if w.name == "W018"]
    p.welds = [w]
    scene = StaticScene(p, k.model, k, geometry=g)
    original, _ = plan(p, k, g, scene=scene, use_rrt=False)
    full = rejected(p, original, w)
    piece = trim_weld(w, 200.)
    piece.work_angle_deg, piece.travel_angle_deg = 45., 10.
    assert piece.length > 3000.
    p.welds = [piece]
    s, _ = plan(p, k, g, scene=scene, approach_mm=140., use_rrt=True)
    row = record(p, s, "BM30B", 200.)
    capture(p, k, g, s, "BM30B", row, [
        f"原 W018    0–{w.length:.3f} mm    横筋根部碰撞    ·    全长四品牌拒导",
        f"实测 W018    200–{w.length:.3f} mm    ·    连续 {piece.length:.3f} mm    ·    单段 CLEAR",
        f"7 轴焊中跟随    E1 {row['e1_start_mm']:+.2f} → {row['e1_end_mm']:+.2f} mm    ·    "
        f"最大步长 {row['e1_abs_step_mm'][1]:.3f} mm    ·    {s.duration_s:.2f} s",
        f"同进程中位提速    ·    热启动 IK {speedups[0]:.2f}×    ·    连续 300 焊站 {speedups[1]:.2f}×"
        f"    ·    FR33 整机规划 {speedups[2]:.2f}×"])
    return dict(full_length=full, continuous=row)


def capture(p, k, g, s, name, row, logs):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from weldstudio.app.main_window import MainWindow
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    win = MainWindow()
    yaw = bool(p.active_setup_id)
    try:
        win.resize(1860, 1220)
        win.set_project(p, prepared_geometry=g, prepared_kin=k)
        win.show()
        QTest.qWait(450)
        assert win.windowHandle().isExposed()
        for key in ("show_frames", "show_reach"):
            win.actions_by_key[key].setChecked(False)
        win.resizeDocks([win.left, win.right], [412, 392], Qt.Horizontal)
        win.resizeDocks([win.bottom], [368], Qt.Vertical)
        win.log_box.setStyleSheet("font-size:14px; color:#1f4565; padding:4px;")
        win.select("welds_root", None)
        weld = [f for f in s.frames if f.phase == "weld"]
        mid = weld[len(weld)//2]
        if yaw:
            win.station.axes = dict(mid.positioner_joints)
        win.station.show_result(s)
        win.station.timeline.seek(mid.t_s)
        actual = win.export_robot_program(EXPORTS/(name+".src"), "kuka_krl", program_name=name)
        for f in actual.files:
            assert row["exports"]["sha256"][f.filename] == sha256(f.content).hexdigest()
        for line in logs:
            win.log(line)
        win.log(f"四品牌逐站复核    ·    {len(s.frames)} 站    ·    E1 最大误差 "
                f"{max(row['exports']['max_error_mm'].values()):.3g} mm    ·    离线采样，禁止上机")
        win.tabs.setCurrentIndex(0)
        QTest.qWait(240)
        log_scroll = win.log_box.verticalScrollBar()
        log_scroll.setValue(log_scroll.maximum())
        v = win.viewport
        v.fit_workcell(win.station.view.world_points(), (1.6, 3.8, 2.4))
        v.renderer.ResetCameraClippingRange()
        v.render()
        QTest.qWait(550)
        picture = win.grab()
        assert (picture.width(), picture.height()) == (1860, 1220)
        file = "02_m11b_4lb5m_yaw180_setups.png" if yaw else "02b_m11b_7axis_sync_tracking.png"
        if not picture.save(str(OUT/file)):
            raise OSError("截图保存失败")
        row["capture"] = dict(file=file, sha256=sha256((OUT/file).read_bytes()).hexdigest(),
                              e1_mm=mid.positioner_joints[s.carrier.pos.id][0])
    finally:
        win.modified(False)
        win.close()


def lb5m(p, k, g):
    names = {w.id: w.name for w in p.welds}
    labels = classify_project_welds(p, g)
    a = auto_split_yaw180_setups(p, g, k, details=True)
    print(a.summary, flush=True)
    assert len(names) == 72 and len(a.setups[0].weld_ids) == 28
    p.setups = a.setups
    rows = {}
    for setup, label, start, angle, offset in (("YAW1", "W064", 190., 45., 404.5),
                                              ("YAW2", "W039", 0., 55., -19.5)):
        activate_setup(p, setup)
        source = next(w for w in p.welds if w.name == label and w.enabled)
        for other in p.welds:
            other.enabled = other is source
        if start:
            source.points = trim_weld(source, start).points
        source.work_angle_deg = angle
        axes = {p.positioners[0].id: (offset,)}
        s, _ = plan(p, k, g, positioner_joints=axes, use_rrt=True)
        row = record(p, s, "LB5M", start, moving=False)
        rows[setup] = row
        if setup == "YAW2":
            capture(p, k, g, s, "LB5M", row, [
                a.summary,
                f"S2 代表缝 {label}    0–{source.length:.3f} mm    ·    工作角 {angle:g}°    ·    "
                f"E1 {offset:+.2f} mm    ·    {len(s.frames)} 站 CLEAR",
                f"两侧贴台误差 ≤ {max(a.seating_errors_mm):.3g} mm    ·    holds 接触复核通过    ·    须人工重装夹"])
    counts = [len(i.weld_ids) for i in a.setups[:2]]
    return dict(summary=a.summary, seating_errors_mm=a.seating_errors_mm, holds_checked=True,
                weld_count=len(names), s1=counts[0], s2=counts[1], combined=sum(counts),
                original_fraction=counts[0]/len(names), combined_fraction=sum(counts)/len(names),
                positions=Counter(v.position_code for v in labels.values()),
                within_envelope={i.id: [names[x] for x in i.weld_ids] for i in a.setups[:2]},
                overhead_pending_review=[names[x] for x in a.overhead_ids],
                uncovered={names[x]: reason for x, reason in a.uncovered.items()}, representative=rows)


def benchmark_ik(k, n=100):
    rng = np.random.default_rng(20261223)
    q = np.array(k.model.joint_zeros)
    poses = [fk(k, q+d) for d in rng.uniform(-.6, .6, (n, 6))]
    rows = {"ikpy": [], "dls": []}
    worst, passes = np.zeros(2), 0
    for i, goal in enumerate(poses[:4]+poses):
        for mode in (i % 2 == 0, i % 2 == 1):
            t = perf_counter()
            result = solve_ik(k, goal, prev_q=q, use_dls=mode)
            ms = 1000*(perf_counter()-t)
            sol = result.solution
            assert not result.diagnostics and sol and sol.converged
            if i < 4:
                continue
            worst = np.maximum(worst, residuals(fk(k, sol.q_deg), goal))
            passes += int(sol.detail.get("solver") == "dls")
            rows["dls" if mode else "ikpy"].append(ms)
    assert worst[0] < .1 and worst[1] < .001 and passes == n
    stats = {key: dict(median_ms=float(np.median(v)), p95_ms=float(np.percentile(v, 95)))
             for key, v in rows.items()}
    return dict(**stats, count=n, dls_converged=passes, max_error_mm=worst[0], max_error_rad=worst[1],
                median_speedup=stats["ikpy"]["median_ms"]/stats["dls"]["median_ms"],
                p95_speedup=stats["ikpy"]["p95_ms"]/stats["dls"]["p95_ms"])


def benchmark_plan(p, k, g, rounds=3):
    """Warm both solvers, then alternate order. Include all station checks, exclude import/export."""
    scene = StaticScene(p, k.model, k, geometry=g)
    timings = {"ikpy": [], "dls": []}
    last, reference = None, None
    for i in range(rounds+1):
        for mode in (i % 2 == 0, i % 2 == 1):
            solved, duration = plan(p, k, g, scene=scene, use_dls=mode, use_rrt=True)
            assert fully_clear(solved)
            if mode:
                last = solved
            samples = [(f.phase, f.positioner_joints) for f in solved.frames]
            if reference is None:
                reference = samples
            assert samples == reference
            if i:
                timings["dls" if mode else "ikpy"].append(duration)
    slow, fast = (float(np.median(v)) for v in timings.values())
    return last, dict(median_ikpy_s=slow, median_dls_s=fast, speedup=slow/fast, samples_s=timings,
                      weld_stations=sum(f.phase == "weld" for f in last.frames), points=len(last.frames))


def synthetic():
    p, k, g = demo_gantry(1495.)
    single = benchmark_ik(k)
    _, path = benchmark_plan(p, k, g)
    assert path["weld_stations"] == 300
    p, k, g = demo_gantry()
    assert p.welds[0].length > 2*k.reach_mm
    s, _ = plan(p, k, g, use_rrt=True)
    return dict(single=single, path_300=path, reach_radius_mm=k.reach_mm, continuous=record(p, s, "DEMO", 0.))


def fr33(p, k, g):
    p.welds = [w for w in p.welds if w.name == "W003"]
    s, timing = benchmark_plan(p, k, g)
    return dict(full_length=record(p, s, "FR33", 0.), benchmark=timing)


def main():
    from weldstudio.robot.layout import SADDLE_HEIGHT
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    EXPORTS.mkdir(parents=True, exist_ok=True)
    assert SADDLE_HEIGHT == 140.
    hashes = {}
    report = dict(scene="zhongke_v1_large", saddle_height_mm=SADDLE_HEIGHT, seed=20261223,
                  method="同进程交替顺序，单站预热四组后100组。规划预热后各三次取中位，含全站复验，不含建场及导出。",
                  scope="离线离散仿真。几何包络仅筛选候选，未验证整件、连续扫掠、装夹定位或控制器联锁，严禁直接上机。",
                  step_sha256=hashes, synthetic=synthetic(), assemblies={})
    for key, run in (("3-FR33", fr33), ("10-BM30B", bm30b), ("4-LB5M", lb5m)):
        with workcell(key, hashes) as (p, k, g):
            assert "KR 70 R2100-2" in k.model.name
            geo, = g.values()
            info = dict(watertight=bool(geo.mesh.is_watertight), solids=len(geo.solids), seams=len(p.welds))
            options = {}
            if run is bm30b:
                options["speedups"] = (report["synthetic"]["single"]["median_speedup"],
                                       report["synthetic"]["path_300"]["speedup"],
                                       report["assemblies"]["3-FR33"]["benchmark"]["speedup"])
            report["assemblies"][key] = dict(geometry=info, **run(p, k, g, **options))
    assert set(hashes) == set(CASES)
    for key, pair in hashes.items():
        assert pair["before"] == pair["after"] == sha256((SOURCE/(key+".STEP")).read_bytes()).hexdigest()
    target = OUT/"verify_m11b_p1_benchmark.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(target, report["synthetic"]["single"], report["synthetic"]["path_300"],
          report["assemblies"]["3-FR33"]["benchmark"], flush=True)


if __name__ == "__main__":
    main()
