"""Sequential reproducible M14 acceptance. Run from a source checkout with local station assets."""
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"outputs/mvp3_verification/m14_planning_accel"
SOURCE = Path(r"E:\Welding Software\组立数模汇总\数模汇总")
BASE = "65a6be9"
OLD = "--baseline" in sys.argv
KERNEL = OUT/"original" if OLD else ROOT
OUT.mkdir(exist_ok=True, parents=True)
if OLD:
    archive = OUT/"original.zip"
    if not archive.exists():
        subprocess.run(["git", "archive", "--format=zip", "--output="+str(archive), BASE, "src"],
                       cwd=ROOT, check=True)
    with zipfile.ZipFile(archive) as snapshot:
        assert snapshot.comment.decode().startswith(BASE)
        snapshot.extractall(KERNEL)
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(KERNEL/"src"))

import numpy as np
import weldstudio
if OLD:
    assert Path(weldstudio.__file__).is_relative_to(KERNEL)
    # Source code comes from git archive, only read the installed scene resources.
    weldstudio.resource_root = lambda: ROOT
    weldstudio.EXAMPLES = ROOT/"examples"

from weldstudio.app.agent_run_dialog import dual_scene
from weldstudio.cad.importer import import_part
from weldstudio.collision import scene as world
from weldstudio.core.models import Project
from weldstudio.core.standard_scenes import build_standard_scene
from weldstudio.robot import load_robot
from weldstudio.robot.layout import auto_lay_flat_on_table
from weldstudio.robot.dual_arm import assign_dual_welds
from weldstudio.trajectory.diagnostics import fully_clear
from weldstudio.trajectory.dual_plan import plan_dual_program, _scenes
from weldstudio.trajectory import plan as pl
from weldstudio.trajectory.optimize import optimize_torch_angles
from weldstudio.trajectory.program import cell_mounts, make_program
from weldstudio.welds.classify import classify_project_welds
from weldstudio.welds.detector import detect_fillets
from weldstudio.welds.sequencing import order_welds

CASES = {
    "4DEN-FR44A": ["D012"],
    "FR182A": ["D003", "J003", "S009", "F009"],
    "12_18_fr185ga-2": ["D008", "J008", "S004", "A004", "F004"],
    "FR116Q": ["I021", "I027", "D021", "D027"],
    "4-LB5M": ["D068", "D071"],
    "10-BM30B": ["D026"],
    "1-BK3Q": ["all"], "2-XYZS": ["all"], "7-LB1": ["all"],
    "3-FR33": ["S001"], "6-Y7505": ["S004", "S009", "F004", "F009"],
}
BENCH = {"4DEN-FR44A": "D012", "FR182A": "D003", "12_18_fr185ga-2": "D008"}
TAG = "baseline" if OLD else "m14"


def save(key, data):
    (OUT/(key+".json")).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2,
                                    default=lambda v: v.tolist()), encoding="utf8")


def read(key):
    return json.loads((OUT/(key+".json")).read_text(encoding="utf8"))


def inventory():
    items = {f.relative_to(SOURCE).as_posix(): dict(size=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest())
             for f in sorted(SOURCE.rglob("*")) if f.is_file() and f.suffix.lower() in (".step", ".stp")}
    assert len(items) == 16
    return items


def cell(name, dual):
    part, geo = import_part(next(SOURCE/f for f in read("before") if Path(f).stem == name))
    p, g = Project(name=name, parts=[part]), {part.id: geo}
    auto_lay_flat_on_table(p, g)
    p.welds = detect_fillets(geo, part)
    labels = classify_project_welds(p, g)
    station = "dual_gantry_inverted" if dual else "zhongke_v1" if name in (
        "1-BK3Q", "2-XYZS", "7-LB1") else "zhongke_v1_large"
    p = dual_scene(p, g) if dual else build_standard_scene(station, p, g, robot_source="zhongke_kr70_r2100")["project"]
    for w in p.welds:
        lb = labels[w.id]
        w.enabled = not lb.end_wrap and not lb.position_code.startswith("PD")
    ks = [load_robot(r, p.assets) for r in p.robots]
    assert all("KR 70" in r.name for r in p.robots)
    active = [w for w in p.welds if w.enabled]
    if dual:
        a = assign_dual_welds(p, ks, strategy="spatial_split", welds=active, geometry=g)
        arms = {w.name: a.robot_ids.index(a.assignments[w.id]) for w in active if w.id in a.assignments}
        scenes = list(_scenes(p, ks, g).values())
    else:
        arms = {w.name: 0 for w in active}
        scenes = [world.StaticScene(p, p.robots[0], ks[0], geometry=g, mounts=cell_mounts(p))]
    meta = dict(station=station, robot=p.robots[0].name, home=p.robots[0].joint_zeros,
                tcp=p.cell.tcp_matrix, enabled=[w.name for w in active],
                excluded={w.name: ("端面包角" if labels[w.id].end_wrap else "PD") for w in p.welds if not w.enabled},
                length_mm={w.name: w.length for w in p.welds}, faces={k: len(v.mesh.faces) for k, v in scenes[0].indices.items()})
    save(f"{TAG}_{name}_{station}", meta)
    return p, g, ks, arms, scenes, active


def approach(sc, w):
    planner = pl._Planner(sc, make_program(sc.project, sc.robot, [w]), 5., 60., None, None, None)
    planner.previous = sc.robot.joint_zeros
    poses = pl.weld_targets(sc.project, w)
    tr = pl.carrier_tracking(sc.project, sc.kin, poses)
    if tr is not None:
        poses = pl.weld_targets(sc.project, w, 5.)
        tr = pl.carrier_tracking(sc.project, sc.kin, poses)
    axes = pl.compute_gantry_stationing(sc.project, [w], sc.kin)[0] if tr is None else {sc.carrier.id: (tr[0],)}
    tcp = pl._offset(poses[0][1], 30.)
    with pl.dls_mode(w.length > 320.):
        a = planner.solve(tcp, axes)
    return dict(tcp=tcp, axes=axes, attempts=a.attempts, solution_detail=a.solution.detail if a.solution else {},
                status="IK_OK" if a.solution else "IK_FAILED",
                q=a.solution.q_deg if a.solution else None, diagnostics=[(v.code, v.detail) for v in a.diagnostics])


def brief(a):
    return dict(status=a.status, clear=fully_clear(a), cancelled=a.cancelled, frames=len(a.frames),
                codes=a.report.code_counts, checked=sum(s.joints is not None and "PE_NOT_CHECKED" not in s.codes
                                                      for s in a.report.samples),
                pairs=sorted({str(h) for s in a.report.samples for h in s.hits}),
                trace=getattr(a, "planning_details", {}))


def evaluate(name, code, assembled, limit):
    p, g, ks, arms, scenes, active = assembled
    dual = code[0] in "DIJ"
    welds = [w for w in order_welds(p.welds, allow_flip=False).ordered_welds if w.enabled] if code == "all" else [
        next(w for w in active if w.name == "W"+code[1:])]
    w = welds[0]
    sc = scenes[arms[w.name]]
    t = perf_counter()

    def stop():
        return perf_counter()-t > limit

    arm = arms[w.name]+1
    opt = None
    a = None
    if code.startswith("I"):
        data = approach(sc, w)
    elif code.startswith("J"):
        a = plan_dual_program(p, ks, welds=welds, geometry=g, use_rrt=True, cancel_check=stop)
        assigned = a.assignment.assignments.get(w.id)
        arm = a.robot_ids.index(assigned)+1 if assigned else None
        data = dict(status=a.status, clear=a.status == "CLEAR" and a.matches_verification()
                    and a.matches_source(p) and not a.cancelled,
                    cancelled=a.cancelled, codes=a.code_counts, frames=len(a.sample_times_s),
                    gap=a.observed_min_saddle_gap_mm, arms=[brief(v) for v in a.arm_trajectories.values()],
                    conflicts=len(a.conflicts), verified=a.matches_verification(), trace=getattr(a, "planning_details", {}))
    else:
        if code.startswith("F"):
            result = optimize_torch_angles(sc.project, sc.robot, sc.kin, w, static_scene=sc, cancel_check=stop)
            opt = dict(seconds=perf_counter()-t, evaluations=len(result.candidates), reason=result.reason,
                       candidates=[vars(c) for c in result.candidates])
            if result.work_angle_deg is None:
                return dict(status="未完成", clear=False, cancelled=stop(), arm=arm, work=None, travel=None,
                            welds=[w.name], opt=opt, budget=limit, seconds=opt["seconds"]), None
            w.work_angle_deg, w.travel_angle_deg = result.work_angle_deg, result.travel_angle_deg
        elif code.startswith("A"):
            w.work_angle_deg = 65.
        a = pl.plan_program(sc.project, sc.robot, sc.kin, welds, static_scene=sc, use_rrt=True,
                            home_joints=sc.robot.joint_zeros, return_home=dual, cancel_check=stop)
        data = brief(a)
        if data["clear"]:
            assert a.matches_source(sc.project, sc.robot)
    data.update(arm=arm, work=w.work_angle_deg, travel=w.travel_angle_deg, opt=opt,
                seconds=perf_counter()-t, welds=[x.name for x in welds], budget=limit)
    return data, a


def measure(selected):
    if selected:
        assert set(selected) <= {f"{n}_{c}" for n, codes in CASES.items() for c in codes}
    for name, codes in CASES.items():
        previous = assembled = None
        for code in codes:
            key = f"{name}_{code}"
            if selected and key not in selected:
                continue
            dual = code[0] in "DIJ"
            if previous != dual or code.startswith(("F", "A")):
                assembled = cell(name, dual)
                previous = dual
            print(TAG, key, "begin", flush=True)
            data, a = evaluate(name, code, assembled, 300 if code.startswith("J") else 240 if code.startswith("D") else 150)
            if OLD and code == BENCH.get(name):
                save("frames_"+key, [dict(phase=f.phase, q=f.joints_deg, axes=f.positioner_joints)
                                     for f in a.frames if f.joints_deg is not None])
            save(TAG+"_"+key, data)
            print(key, data["status"], data["seconds"], data.get("codes"), flush=True)


def capture_rejected():
    # Observe the old kernel, including raised routes discarded before publication.
    from weldstudio.collision.checker import Obstacle
    name = "4DEN-FR44A"
    assembled = cell(name, True)
    sc = assembled[4][0]
    original, original_check = Obstacle.contact, world.check_world
    frames, slow = [], {}
    keys = {obj: key.split(":")[0] if key.startswith("part:") else key for key, obj in sc.indices.items()}

    def trace(self, tool, transform=None):
        started = perf_counter()
        hit = original(self, tool, transform)
        elapsed = perf_counter()-started
        pair = " / ".join((keys[self], keys[tool]))
        if elapsed > slow.get(pair, {}).get("seconds", .001):
            slow[pair] = dict(seconds=elapsed, index=len(frames)-1, hit=bool(hit))
        return hit

    def check(w, *args):
        frames.append([b.matrix for b in w.bodies])
        return original_check(w, *args)

    Obstacle.contact, world.check_world = trace, check
    try:
        data, _ = evaluate(name, "D012", assembled, 300)
        assert data["status"] == "COLLISION"
    finally:
        Obstacle.contact, world.check_world = original, original_check
    save("candidate_frames", dict(slow=slow, frames={i: frames[i] for i in sorted({s["index"] for s in slow.values()})}))
    print(slow)


def collision_bench(name, *, full=False):
    """Replay the same fixed old-kernel commands, not two independently solved paths."""
    from weldstudio.collision.checker import reference_collision
    from statistics import median
    code = BENCH[name]
    assembled = cell(name, True)
    sc = assembled[4][assembled[3]["W"+code[1:]]]
    samples = read("frames_"+name+"_"+code)
    welding = [i for i, f in enumerate(samples) if f["phase"] == "weld"]
    indices = sorted({0, len(samples)//4, welding[0], welding[len(welding)//2],
                      welding[-1], 3*len(samples)//4, len(samples)-1})
    if full:
        indices = range(len(samples))
    worlds = {}
    for i in indices:
        f = samples[i]
        worlds[str(i)] = world.build_world(sc.project, sc.robot, sc.kin, f["q"],
                                           static_scene=sc, positioner_joints=f["axes"])
    if name == "4DEN-FR44A" and not full:
        trace = read("candidate_frames")
        ref = worlds["0"]
        for pair in ("link:upper_arm / fixture:env_gantry_frame", "link:forearm / fixture:env_gantry_frame",
                     "link:forearm / part", "link:upper_arm / link:wrist_roll"):
            idx = str(trace["slow"][pair]["index"])
            mats = iter(trace["frames"][idx])
            worlds["candidate-"+idx] = replace(ref, **{
                group: tuple(replace(b, matrix=np.asarray(next(mats))) for b in getattr(ref, group))
                for group in ("robot_links", "torch", "parts", "fixtures", "positioners")})

    # STEP imports allocate fresh UUIDs. Canonicalize them by body index.
    canonical = {b.key: "part:"+str(i) for i, b in enumerate(worlds["0"].parts)}

    def pairs(hits):
        return sorted([[canonical.get(k, k) for k in h.pair]+[h.kind] for h in hits])

    if full:
        # Separate full-trajectory equivalence audit, not part of the timed microbenchmarks.
        from collections import Counter
        fingerprint = hashlib.sha256((OUT/("frames_"+name+"_"+code+".json")).read_bytes()).hexdigest()
        if OLD:
            raw = {}
            for i, w in worlds.items():
                raw[i] = pairs(world.check_world(w))
            save("baseline_full_"+name, dict(sha256=fingerprint, frames=raw))
            print("baseline", name, len(raw), flush=True)
            return
        base = read("baseline_full_"+name)
        assert base["sha256"] == fingerprint
        tally = Counter()
        audited = {}
        for i, w in worlds.items():
            start = perf_counter()
            with reference_collision():
                oracle = pairs(world.check_world(w))
            actual = pairs(world.check_world(w))
            tally[samples[int(i)]["phase"]] += 1
            assert oracle == actual == base["frames"][i], (name, i, oracle, actual, base["frames"][i])
            audited[i] = dict(reference=oracle, actual=actual, seconds=perf_counter()-start)
            if len(audited) % 20 == 0 or i == "0" or len(audited) == len(worlds):
                print(name, len(audited), "/", len(worlds), "frames matched",
                      round(sum(row["seconds"] for row in audited.values()), 1), "s", flush=True)
                save("m14_full_"+name, dict(sha256=fingerprint, equal=True, phases=tally, frames=audited))
        return

    print("bench", TAG, name, len(worlds), flush=True)
    checks = {}
    for idx, w in worlds.items():
        if not OLD:
            with reference_collision():
                start = perf_counter()
                ref = pairs(world.check_world(w))
                elapsed = perf_counter()-start
            checks[idx] = dict(reference=ref, seconds=elapsed)
            print(name, idx, "oracle", elapsed, len(ref), flush=True)
        else:
            checks[idx] = {}
        checks[idx]["actual"] = pairs(world.check_world(w))
        if not OLD:
            assert checks[idx]["actual"] == ref, checks[idx]
    durations = []
    for _ in range(3):
        start = perf_counter()
        for w in worlds.values():
            world.check_world(w)
        durations.append(perf_counter()-start)
    micro = {}
    if name == "4DEN-FR44A":
        for label, data in trace["slow"].items():
            idx = "candidate-"+str(data["index"])
            if idx not in worlds:
                continue
            objs = {b.key.split(":")[0] if b.key.startswith("part:") else b.key: b for b in worlds[idx].bodies}
            target, tool = (objs[k] for k in label.split(" / "))
            m = np.linalg.inv(target.matrix) @ tool.matrix
            times = []
            for _ in range(3):
                start = perf_counter()
                hit = target.obstacle.contact(tool.obstacle, m)
                times.append(perf_counter()-start)
                assert bool(hit) == data["hit"]
            micro[label] = dict(hit=bool(hit), times=times, median=median(times))
    save(TAG+"_bench_"+name, dict(times=durations, median=median(durations), tests=checks, pairs=micro))
    print("bench", name, durations, flush=True)


def screenshots(which):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    from weldstudio.app.main_window import MainWindow
    from weldstudio.export import export_program
    from weldstudio.core.models import WeldError

    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    jobs = [("6-Y7505", "F004", "01_m14_recovered_seam_clear.png"),
            ("FR182A", "J003", "02_m14_dual_arm_gantry_accel.png"),
            ("6-Y7505", "S009", "03_m14_structured_diagnostics.png")]
    for name, code, filename in jobs:
        if which and code not in which:
            continue
        joint = code.startswith("J")
        context = cell(name, joint)
        p, g, ks, _, _, active = context
        w = next(w for w in active if w.name == "W"+code[1:])
        if code == "F004":
            result = read("m14_"+name+"_"+code)
            assert result["clear"]
            w.work_angle_deg, w.travel_angle_deg = result["work"], result["travel"]
        # Explicit display scope; keep the rest in the model, not in the program.
        for item in p.welds:
            item.enabled = item is w
        p.name = f"{name}  ·  {w.name}  ·  离线全程复验"
        if joint:
            data, solved = evaluate(name, code, context, 300)
            assert data["clear"] and data["verified"]
            times = [f.t_s for a in solved.arm_trajectories.values() for f in a.frames if f.phase == "weld"]
            save("m14_"+name+"_"+code, data)
        else:
            data, solved = evaluate(name, "S"+code[1:], context, 180)
            p.programs = [solved.program]
            assert solved.matches_source(p, p.robots[0])
            if code == "F004":
                assert fully_clear(solved)
                times = [f.t_s for f in solved.frames if f.phase == "weld"]
            else:
                assert solved.status == "COLLISION"
                try:
                    export_program("kuka_krl", p, solved)
                except WeldError as exc:
                    assert "ERR_EXPORT_UNSAFE" in str(exc)
                    data["export_blocked"] = "ERR_EXPORT_UNSAFE"
                else:
                    raise AssertionError("unsafe export")
                times = [f.t_s for f in solved.frames if f.status == "COLLISION"]
        win = MainWindow(llm_config_path=OUT/"offline.json")
        try:
            win.resize(1860, 1220)
            win.set_project(p, prepared_geometry=g, prepared_kin=ks if joint else ks[0])
            win.show()
            QTest.qWait(350)
            assert win.windowHandle().isExposed()
            for action in ("show_frames", "show_reach"):
                win.actions_by_key[action].setChecked(False)
            win.actions_by_key["show_paths"].setChecked(True)
            win.resizeDocks([win.left, win.right], [370, 485], Qt.Horizontal)
            win.resizeDocks([win.bottom], [350 if joint else 320], Qt.Vertical)
            win.select("weld", w)
            win.station.show_result(solved)
            win.station.timeline.seek(times[len(times)//2])
            win.tree.scrollToTop()
            win.log(f"{name} · {w.name} · 工作角 {w.work_angle_deg:g}° / 行走角 {w.travel_angle_deg:g}° · "
                    f"{solved.status} · 离线仿真，不替代实机标定与验收")
            win.tabs.setCurrentIndex(1)
            QTest.qWait(180)
            view = win.viewport
            view.fit_workcell(win.station.view.world_points(), (1.8, -4., 2.1) if joint else (1.6, 3.8, 2.))
            view.renderer.ResetCameraClippingRange()
            view.render()
            QTest.qWait(450)
            shot = win.grab()
            assert (shot.width(), shot.height()) == (1860, 1220)
            assert shot.save(str(OUT/filename))
            data.update(image=filename, size=[shot.width(), shot.height()], caption=win.diagnostic_bar.trace.text())
            save("picture_"+code, data)
            print(filename, data["caption"], flush=True)
        finally:
            win.modified(False)
            win.close()
            app.processEvents()


def compare_kernels():
    comparisons = {}
    for name, code in BENCH.items():
        b, m = [read(k+"_bench_"+name) for k in ("baseline", "m14")]
        assert b["tests"].keys() == m["tests"].keys()
        for i, record in m["tests"].items():
            assert record["actual"] == record["reference"] == b["tests"][i]["actual"], (name, i)
        ratios = {}
        for pair, record in m["pairs"].items():
            old = b["pairs"][pair]
            assert old["hit"] == record["hit"]
            ratios[pair] = old["median"]/record["median"]
        comparisons[name] = dict(weld="W"+code[1:], frames=len(m["tests"]), equal=True,
                                 baseline=b, m14=m, speedup=b["median"]/m["median"], pair_speedup=ratios)
    return comparisons


def cases_checked():
    rows, scenes = {}, {}
    for name, codes in CASES.items():
        for code in codes:
            key = name+"_"+code
            station = ("dual_gantry_inverted" if code[0] in "JID" else
                       "zhongke_v1" if code == "all" else "zhongke_v1_large")
            scene = name+"_"+station
            meta = read("m14_"+scene)
            scenes[scene] = meta
            new = read("m14_"+key)
            old = read("baseline_"+key)
            for result in (old, new):
                result["timed_out"] = result["seconds"] > result["budget"]
                if result["timed_out"] or result.get("cancelled"):
                    result["clear"] = False
            assert all(w in meta["enabled"] for w in new["welds"])
            if code == "all":
                assert sorted(meta["enabled"]) == sorted(new["welds"])
                assert new["clear"] and old["clear"]
            if code[0] not in "FA":
                assert (new["work"], new["travel"]) == (45., 0.)
            if new.get("clear"):
                assert new["status"] == "CLEAR" and not new["cancelled"]
                assert new["trace"]["checked_frames"] == new["trace"]["total_frames"] == new["frames"]
                if code.startswith("J"):
                    assert new["verified"] and not new["conflicts"] and all(a["clear"] for a in new["arms"])
            rows[key] = dict(station=station, name=name, mode=code, baseline=old, m14=new)
    return rows, scenes


def report():
    from struct import unpack
    before, after = read("before"), inventory()
    save("after", after)
    assert before == after
    bench = compare_kernels()
    cases, scenes = cases_checked()
    pictures = [read("picture_"+code) for code in ("F004", "J003", "S009")]
    for item in pictures:
        png = (OUT/item["image"]).read_bytes()
        assert png.startswith(bytes.fromhex("89504e470d0a1a0a")) and unpack(">II", png[16:24]) == (1860, 1220)
        item["sha256"] = hashlib.sha256(png).hexdigest()
    assert pictures[0]["clear"] and pictures[1]["verified"] and pictures[1]["clear"]
    assert pictures[2]["export_blocked"] == "ERR_EXPORT_UNSAFE"
    count = sum(v["frames"] for v in bench.values())
    audit = {}
    for name, code in BENCH.items():
        key = name+"_"+code
        digest = hashlib.sha256((OUT/("frames_"+key+".json")).read_bytes()).hexdigest()
        old, new = read("baseline_full_"+name), read("m14_full_"+name)
        assert old["sha256"] == new["sha256"] == digest
        assert len(old["frames"]) == len(new["frames"]) == cases[key]["baseline"]["frames"]
        for i, row in new["frames"].items():
            assert old["frames"][i] == row["actual"] == row["reference"]
        audit[key] = dict(baseline=old, m14=new, frames=len(new["frames"]),
                          hits=sum(bool(v) for v in old["frames"].values()))
    complete = sum(a["frames"] for a in audit.values())
    notice = "仅离线几何与运动学计算，不可替代实机标定与安全验收。"
    scope = "按既有工艺范围排除已分类端面包角和 PD，逐项记录排除依据，未按长度删缝。"
    timings = ("两核各单进程，BLAS、MKL、OMP 均限 1 线程。固定帧回放与 6-Y7505 W004 的 F9 专测单独串行执行。"
               "其他场景各自单进程计墙钟，首轮部分作业时间重叠，仅供定位，不据此推算整机加速比。")
    payload = dict(baseline=BASE, interpreter=sys.executable, source=str(SOURCE), before=before, after=after,
                   unchanged=len(after), scope=scope, notice=notice, timings=timings, benchmark=bench,
                   timed_frames=count, full_path_frames=complete, audit=audit, scenes=scenes, cases=cases, screenshots=pictures)
    md = ["# WeldStudio M14 轨迹规划与碰撞验证", "", notice, "",
          f"基线 `{BASE}`，解释器 `{sys.executable}`。核对 {len(before)} 份只读数模，"
          f"其中 {len(CASES)} 件进入关键场景规划。{scope}", "",
          "## 固定位姿等价性和墙钟对照", "", timings, "",
          "旧核由 git archive 仅提取 src。回放旧核的首尾、四分位、焊接首中尾帧，另含 4DEN 旧核抬升候选中的慢帧。"
          "每帧对照 reference_collision、旧核与新核，比较碰撞布尔、全部体对键及接触类型。"
          "按工件索引归一化每次导入生成的 ID。预热后计时三轮取中位数，不计装配和参考算法耗时。"
          f"共 {count} 帧，差异 0。该抽样只用于内核对照，实际 F8 仍按完整路径检查。", "",
          "| 样件与焊缝 | 帧数 | 旧核 ms | M14 ms | 倍数 |", "|---|---:|---:|---:|---:|"]
    for name, v in bench.items():
        md.append(f"| {name} {v['weld']} | {v['frames']} | {v['baseline']['median']*1000:.3f} | "
                  f"{v['m14']['median']*1000:.3f} | {v['speedup']:.2f} |")
    md += ["", f"另逐帧核对三条旧核发布轨迹的全部 {complete} 帧，含首尾、转场与回程。"
           "实际轨迹帧与计时样本有重叠，不叠加统计。逐帧体对、阶段统计与输入轨迹摘要在 JSON 的 audit 中。", "",
           "| 样件与焊缝 | 帧数 | 有碰撞帧 | 漏检 | 误判 |", "|---|---:|---:|---:|---:|"]
    for key, record in audit.items():
        md.append(f"| {key} | {record['frames']} | {record['hits']} | 0 | 0 |")
    md += ["", "### 4DEN 候选姿态单对精检", "", "每项为固定姿态三次调用的中位数，不代表整条轨迹。", "",
           "| 碰撞体 | 命中 | 旧核 ms | M14 ms | 倍数 |", "|---|---|---:|---:|---:|"]
    v = bench["4DEN-FR44A"]
    for label, ratio in v["pair_speedup"].items():
        b, m = [v[k]["pairs"][label] for k in ("baseline", "m14")]
        md.append(f"| {label} | {'是' if m['hit'] else '否'} | {1000*b['median']:.3f} | "
                  f"{1000*m['median']:.3f} | {ratio:.2f} |")
    md += ["", "## 规划对照", "",
           "标准台整件按已启用工艺范围一次连续规划。大型地轨使用单臂。龙门分臂含返回 Home，"
           "联合行另做双臂时空全检，此处一条焊缝由一臂执行，另一臂待机。单缝结果不累加为整件 CLEAR。"
           "未完成、超预算取消、IK 单点收敛及 WARNING 均不放行。F9 行含再次完整 F8 的耗时。", "",
           "| 样件 | 检查范围 | 焊缝 | 角度 ° | 旧核 / 秒 | M14 / 秒 | 已检/总帧 | 首个异常阶段 / RRT |",
           "|---|---|---|---:|---|---|---:|---|"]
    labels = {"a": "标准台整件", "S": "地轨默认", "F": "地轨 F9", "A": "地轨定角",
              "D": "龙门分臂", "I": "接近位 IK", "J": "龙门联合"}
    for row in cases.values():
        old, new = row["baseline"], row["m14"]
        trace = new.get("trace", {})
        frames = f"{trace['checked_frames']}/{trace['total_frames']}" if trace else "—"
        stage = trace.get("failed_stage") or "—"
        angles = f"{new['work']:g}/{new['travel']:g}" if new["work"] is not None else "未完成"
        old_flag = "（超时）" if old["timed_out"] else ""
        new_flag = "（超时）" if new["timed_out"] else ""
        md.append(f"| {row['name']} | {labels[row['mode'][0]]} | {','.join(new['welds'])} | "
                  f"{angles} | {old['status']}{old_flag} {old['seconds']:.3f} | "
                  f"{new['status']}{new_flag} {new['seconds']:.3f} | {frames} | {stage} / {trace.get('rrt_reason', '—')} |")
    md += ["", "### 双臂联合复验", "",
           "联合检查使用两臂指令网格与 0.05 秒时间网格的并集。对比的两次任务均按单条焊缝重新分配。"
           "分臂诊断行沿用整件分配，分到的机械臂可能不同。", "",
           "| 焊缝 | 实际手臂 | 旧核帧 | 新核帧 | 新核最小滑鞍间距 mm | 联合冲突 | 校验匹配 |",
           "|---|---|---:|---:|---:|---:|---|"]
    for row in cases.values():
        if row["mode"].startswith("J"):
            b, m = row["baseline"], row["m14"]
            md.append(f"| {row['name']} W{row['mode'][1:]} | Arm-{m['arm']} | {b['frames']} | "
                      f"{m['frames']} | {m['gap']:.2f} | {m['conflicts']} | {m['verified']} |")
    md += ["", "## F9 与复验", "",
           "F9 先按关键位姿筛除风险候选。此类候选标记 NOT_CHECKED，不能用作合格结果。"
           "表中 F9 秒数仅计寻优，放行以再次完整 F8 为准。候选预算不等于全部可行角度。", "",
           "| 样件 | 焊缝 | 旧 F9 秒 | 新 F9 秒 | 筛出/候选 | 复验 |", "|---|---|---:|---:|---:|---|"]
    for row in cases.values():
        if row["mode"][0] != "F":
            continue
        b, m = [row[k]["opt"] for k in ("baseline", "m14")]
        rejected = sum(bool(c.get("rejection")) for c in m["candidates"])
        md.append(f"| {row['name']} | W{row['mode'][1:]} | {b['seconds']:.3f} | {m['seconds']:.3f} | "
                  f"{rejected}/{m['evaluations']} | {row['m14']['status']} |")
    f9 = cases["6-Y7505_F004"]
    ratio = f9["baseline"]["opt"]["seconds"]/f9["m14"]["opt"]["seconds"]
    payload["f9_speedup_6_Y7505_W004"] = ratio
    new_ik = cases["FR116Q_I021"]["m14"]
    old_ik = cases["FR116Q_I021"]["baseline"]["diagnostics"][0][1]
    outside = cases["FR116Q_I027"]["m14"]["diagnostics"][0][1]
    md += ["", f"6-Y7505 W004 的独立 F9 比值为 {ratio:.2f} 倍。"
           "默认角失败后评估备用腕和站位会增加耗时，尤其是 6-Y7505 W004 和 FR182A W009。"
           "调角恢复相对各自的默认角判断，旧核已能找到的解不计为新增能力。", "",
           "## 诊断和安全边界", "",
           f"- FR116Q W021 接近位原先 {old_ik['seed_count']} 次搜索耗尽，最小残差 {old_ik['residual_mm']:.3f} mm。"
           f"新增兜底后共 {new_ik['attempts']} 次尝试，残差 {new_ik['solution_detail']['residual_mm']:.3g} mm。"
           f"完整路径仍为 {cases['FR116Q_D021']['m14']['status']}，存在奇异点，不放行。",
           f"- FR116Q W027 腕心超界下界 {outside['wrist_gap_mm']:.3f} mm，"
           f"参考姿态残差 {outside['reference_residual_mm']:.3f} mm，两者分别记录。",
           "- 3-FR33 W001 为数值搜索耗尽，不能据此断言几何无解。6-Y7505 W009 的喷嘴碰撞经实际调用导出接口核实，返回 ERR_EXPORT_UNSAFE。",
           "- 4DEN-FR44A 读入时 OCC 报一处未解析引用，结论仅适用于本次解析几何。W012 约 9 mm，仍参与计算。",
           "- 窗口只启用展示目标，工程保留其余焊缝。安全门禁沿用原始阈值、全部采样与显式豁免对。",
           "", "| 非通过项 | 最早错误 | 完整路径错误计数 | 体对 |", "|---|---|---|---|"]
    for key, row in cases.items():
        m = row["m14"]
        if m.get("clear") or "trace" not in m:
            continue
        t = m["trace"]
        err = t.get("first_error") or {}
        pairs = "、".join(" ↔ ".join(pair) for pair in t["collision_pairs"])
        codes = "、".join(f"{code} × {n}" for code, n in m["codes"].items())
        md.append(f"| {key} | {err.get('code', '—')} | {codes or '—'} | {pairs or '—'} |")
    md += ["", "## 真实窗口", ""]
    for item in pictures:
        md.append(f"- [{item['image']}]({item['image']}) · {item['caption']}")
    md += ["", "## 复现和证据", "",
           "从工程根目录使用上述解释器执行 scripts/verify_m14_planning_accel.py。"
           "无参数时分进程串行完成基线、新核、全帧复核与窗口抓取。需使用本机 KR 70 资源及只读数模。"
           "只汇总已完成的分阶段结果可加 --report。", "",
           "verification.json 的 cases 记录各项耗时、预算、候选和完整路径错误。"
           "trace.first_error 给出最早异常，trace.routes 区分 RRT 实际进入与端点阻断，"
           "trace.candidates 保留被阻分支，opt.candidates 记录寻优角度、预筛和有效站数。"
           "benchmark 是固定帧计时，audit 是全帧对照，scenes 含 Home、TCP、启用范围和每条实长。"]
    md += ["", "## 外部只读文件", "", "下表每个文件的前后字节数和 SHA-256 相同。两份明细均在 verification.json。", "",
           "| 文件 | 字节数 | SHA-256 |", "|---|---:|---|"]
    for path, record in before.items():
        md.append(f"| {path} | {record['size']} | {record['sha256']} |")
    save("verification", payload)
    (OUT/"verification.md").write_text("\n".join(md)+"\n", encoding="utf8")
    print(f"{len(cases)} runs per kernel, {count} fixed frames, {complete} trajectory checks, {len(before)} immutable source files", flush=True)



def main():
    current = inventory()
    if not (OUT/"before.json").exists():
        save("before", current)
    assert current == read("before"), "STEP 文件较开工前已有变动"
    args = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    if len(sys.argv) == 1:
        # No parallel Qt or timing jobs. Import only one kernel in each process.
        for flags in (["--baseline"], ["--baseline", "--capture"], ["--baseline", "--bench"],
                      ["--bench"], ["--baseline", "--full-frames"], ["--full-frames"], ["--current"], ["--screens"]):
            subprocess.run([sys.executable, "-u", __file__, *flags], check=True, cwd=ROOT)
        report()
    elif "--screens" in sys.argv:
        screenshots(args)
    elif "--bench" in sys.argv or "--full-frames" in sys.argv:
        for item in args or BENCH:
            collision_bench(item, full="--full-frames" in sys.argv)
    elif "--capture" in sys.argv:
        assert OLD
        capture_rejected()
    elif "--report" in sys.argv:
        report()
    else:
        measure(args)
    assert inventory() == current, "外部只读数模发生变化"


if __name__ == "__main__":
    main()
