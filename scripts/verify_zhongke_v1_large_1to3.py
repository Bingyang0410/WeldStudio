"""Reproduce the two-station 1:3 comparison. All production CAD stays in memory."""
import argparse
import csv
import re
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from weldstudio.cad.importer import import_part
from weldstudio.collision.checker import reference_collision
from weldstudio.collision.scene import StaticScene, build_world, check_world
from weldstudio.core.models import Project
from weldstudio.core.project_io import validate_project
from weldstudio.core.standard_scenes import build_standard_scene, _floor_rail_mesh
from weldstudio.export import export_program
from weldstudio.export.report import export_report
from weldstudio.robot.layout import (assess_gantry_reach, auto_lay_flat_on_table, bearing_surface,
                                     compute_gantry_stationing, rail_geometry)
from weldstudio.robot.platforms import SADDLE_HEIGHT
from weldstudio.trajectory.diagnostics import fully_clear
from weldstudio.trajectory.plan import plan_program
from weldstudio.welds.classify import classify_project_welds
from weldstudio.welds.detector import detect_fillets
from weldstudio.welds.editor import trim_weld

SOURCE = Path(r"E:\Welding Software\组立数模汇总\数模汇总\1：3缩小版真实组立件")
FILES = "1-BK3Q 2-XYZS 3-FR33 4-LB5M 5-HP1B 6-Y7505 7-LB1 8-BK1AS 9-FR345A 10-BM30B".split()
OUT = Path(__file__).resolve().parents[1] / "outputs" / "mvp3_verification"
TARGET = OUT / "zhongke_1to3_exports"
SCENES = ("zhongke_v1", "zhongke_v1_large")
PREFIX = "zhongke_v1_and_large_1to3_"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2,
                               default=lambda x: x.tolist()) + "\n", encoding="utf-8")


def coverage(p, k, geos):
    if p.positioners:
        direction, shoulder, limits = rail_geometry(p, k)
        positions = compute_gantry_stationing(p, p.welds, k)
    else:
        base = np.reshape(k.model.base_matrix, (4, 4))
        shoulder = base[:3, 3] + base[:3, :3] @ k.reach_center_mm
        direction, limits, positions = np.array([1., 0., 0.]), [0., 0.], [{}] * len(p.welds)
    covered, fixed, missed = [], [], {}
    for w, axes in zip(p.welds, positions, strict=True):
        delta = np.array([pt.xyz for pt in w.points]) - shoulder
        x = delta @ direction
        r = delta - x[:, None] * direction
        gap = np.linalg.norm(delta - np.clip(x, *limits)[:, None]*direction, axis=1).max() - k.reach_mm
        if gap <= 0:
            covered.append(w.name)
        else:
            cause = "横向或高度超包络" if np.linalg.norm(r, axis=1).max() > k.reach_mm else "纵向超行程"
            missed[w.name] = dict(reason=cause if p.positioners else "超固定臂包络", excess_mm=gap)
        station = next(iter(axes.values()), (0.,))[0]
        if np.linalg.norm(delta - station * direction, axis=1).max() <= k.reach_mm:
            fixed.append(w.name)
    if p.positioners:
        assert assess_gantry_reach(p, geos, k)["covered_welds"] == len(covered)
    return dict(shoulder_mm=shoulder, radius_mm=k.reach_mm, axis=direction if p.positioners else None,
                travel_mm=limits, covered=len(covered), covered_names=covered, one_station_names=fixed,
                coverage_pct=100*len(covered)/len(p.welds) if p.welds else None, missed=missed,
                reasons=dict(Counter(x["reason"] for x in missed.values())))


def verify_exports(folder, p, s):
    assert fully_clear(s)
    files = {}
    folder.mkdir(parents=True, exist_ok=True)
    for tag in ("fanuc_ls", "abb_rapid", "yaskawa_inform", "md", "csv", "json"):
        item = (export_program(tag, p, s) if "_" in tag else export_report(p, s, fmt=tag))
        dest = folder / item.filename
        assert item.is_complete and item.content and item.metadata["point_count"] == len(s.frames)
        dest.write_bytes(item.content)
        assert dest.read_bytes() == item.content
        if tag == "json":
            report = json.loads(dest.read_bytes())
            assert report["source_status"] == "CLEAR" and not report["unsafe"]
            assert report["point_count"] == len(s.frames)
            assert abs(report["duration_s"] - s.duration_s) < 1e-6
        files[tag] = dict(file=dest.relative_to(OUT).as_posix(), sha256=digest(dest),
                          points=item.metadata["point_count"])
    return files


def candidates(p, k, labels):
    # Prefer upward-facing welds near the nominal reach zone, away from edge returns.
    items = []
    for w in p.welds:
        if labels[w.id].position_code != "PB/2F" or w.length < 35:
            continue
        length = min(w.length, 160.)
        for f in ([.5, .25, .75, .12, .88] if w.length > 350. else [.5]):
            start = float(np.clip(w.length*f-length/2, 0., w.length-length))
            piece = trim_weld(w, start, w.length-length-start) if length < w.length else deepcopy(w)
            mid = np.mean([pt.xyz for pt in piece.points], axis=0)
            dist = np.linalg.norm(mid-np.reshape(k.model.base_matrix, (4, 4))[:3, 3])
            if p.positioners:
                dist = np.hypot(mid[1]-k.model.base_matrix[7], mid[2]-k.model.base_matrix[11])
            score = (abs(dist-1150.) + 300*max(0., piece.approach_dir[1]) +
                     1.5*max(0., 120.-length) + .08*abs(mid[0]) - .32*mid[2])
            items.append((score, w, piece, start))
    return sorted(items, key=lambda x: x[0])


def sample(p, k, labels, scene, folder):
    trials = []
    choices = candidates(p, k, labels)
    for _, w, piece, start in choices[:12]:
        for angle in (45., 57., 33.):
            piece.work_angle_deg = angle
            p.welds = [piece]
            for rrt in (False, True):
                t = perf_counter()
                s = plan_program(p, k.model, k, [piece], static_scene=scene, use_rrt=rrt, rrt_max_iters=100)
                row = dict(name=w.name, original_mm=w.length, range_mm=[start, start+piece.length],
                           length_mm=piece.length, work_deg=angle, travel_deg=piece.travel_angle_deg,
                           xyz_mm=[piece.points[0].xyz, piece.points[-1].xyz], rrt=rrt,
                           status=s.status, stations=len(s.frames), duration_s=s.duration_s,
                           clear_stations=sum(f.status == "CLEAR" for f in s.frames),
                           codes=s.report.code_counts, elapsed_s=perf_counter()-t,
                           hits=sorted({h for a in s.report.samples for h in a.hits}),
                           rail_mm=next((f.positioner_joints["zhongke_floor_rail"][0] for f in s.frames
                                         if f.phase == "weld" and f.positioner_joints), None))
                trials.append(row)
                print(folder.parent.name, folder.name, w.name, angle, rrt, s.status, row["codes"], flush=True)
                if fully_clear(s) and rrt:
                    p.programs = [s.program]
                    return dict(selected=row, attempts=trials, exports=verify_exports(folder, p, s))
                if any(f.status != "CLEAR" and f.phase != "transition" for f in s.frames):
                    break
                if not fully_clear(s) and (not row["hits"] or len(trials) > 5):
                    break
    return dict(selected=None, attempts=trials, exports={})


def measure(key):
    path = SOURCE / (key+".STEP")
    before = digest(path)
    print("reading", key, before, flush=True)
    part, geo = import_part(path)
    assert sha256(part.data).hexdigest() == before == digest(path)
    p, geos = Project(parts=[part]), {part.id: geo}
    raw = geo.world_mesh(part).bounds
    flat = auto_lay_flat_on_table(p, geos)
    world = geo.world_mesh(part).bounds
    p.welds = detect_fillets(geo, part)
    labels = classify_project_welds(p, geos)
    row = dict(file=path.name, sha256_before=before, solids=len(geo.solids), raw_bounds_mm=raw,
               watertight=bool(geo.mesh.is_watertight), triangles=len(geo.mesh.faces),
               extents_mm=world[1]-world[0], flat_bounds_mm=world, tilt_deg=flat.tilt_corrected_deg,
               yaw_deg=flat.yaw_corrected_deg, seams_total=len(p.welds),
               total_length_mm=sum(w.length for w in p.welds),
               position_counts=dict(Counter(c.position_code for c in labels.values())),
               seams=[dict(name=w.name, length_mm=w.length, position=labels[w.id].position_code,
                           start=w.points[0].xyz, end=w.points[-1].xyz) for w in p.welds], cells={})
    print(key, row["solids"], row["extents_mm"], row["position_counts"], flush=True)
    folder = TARGET / key
    folder.mkdir(parents=True, exist_ok=True)
    for sid in reversed(SCENES):
        result = build_standard_scene(sid, p, geos, robot_source="zhongke_kr70_r2100")
        cell, k = result["project"], result["kin"]
        validate_project(cell)
        static = StaticScene(cell, k.model, k, geometry=geos)
        home = build_world(cell, k.model, k, k.model.joint_zeros, static_scene=static)
        fast = sorted(h.names for h in check_world(home))
        with reference_collision():
            ref = sorted(h.names for h in check_world(home))
        assert fast == ref
        gap = float(abs(world[0, 2] - bearing_surface(cell).top_z))
        assert gap < 1e-5
        reach = coverage(cell, k, geos)
        dims = result["table_dims_mm"]
        seat = ("fixture:"+bearing_surface(cell).holder_fixture.id, "part:"+part.id)
        data = dict(robot=k.model.name, table_mm=dims, seating_error_mm=gap, holds=seat in static.allowed_pairs,
                    fits=bool(np.all(world[1, :2]-world[0, :2] <= np.array(dims[:2])+1e-5)),
                    home_fast=fast, home_reference=ref, reach=reach, home_deg=k.model.joint_zeros)
        if cell.positioners:
            saddle = home.positioners[0].mesh.bounds
            bed = next(x.mesh.bounds for x in home.fixtures if x.key.endswith("zhongke_rail"))
            data.update(stroke_mm=result["gantry_stroke_mm"], rail_y_mm=result["rail_y_mm"],
                        saddle_bounds_mm=saddle, saddle_height_mm=np.ptp(saddle[:, 2]),
                        saddle_bed_gap_mm=saddle[0, 2]-bed[1, 2],
                        base_saddle_gap_mm=home.robot_links[0].mesh.bounds[0, 2]-saddle[1, 2])
            assert abs(data["saddle_height_mm"]-SADDLE_HEIGHT) < 1e-6
        print(key, sid, "home", fast, "reach", reach["covered"], "/", len(p.welds), flush=True)
        row["cells"][sid] = data
        save(folder/"record.json", row)
        if not fast:
            data["f8"] = sample(cell, k, labels, static, folder/sid)
        else:
            data["f8"] = dict(selected=None, attempts=[], exports={}, blocked="Home 干涉")
        save(folder/"record.json", row)
    row["sha256_after"] = digest(path)
    assert before == row["sha256_after"]
    save(folder/"record.json", row)


def compare_control(key, record):
    """Isolate the former 220 mm placement assumption, without changing the solver or policies."""
    path = SOURCE / record["file"]
    assert digest(path) == record["sha256_before"]
    part, geo = import_part(path)
    assert sha256(part.data).hexdigest() == record["sha256_before"]
    p, geos = Project(parts=[part]), {part.id: geo}
    auto_lay_flat_on_table(p, geos)
    p.welds = detect_fillets(geo, part)
    assert [w.name for w in p.welds] == [w["name"] for w in record["seams"]]
    r = build_standard_scene(SCENES[1], p, geos, robot_source="zhongke_kr70_r2100")
    cell, k = r["project"], r["kin"]
    current = record["cells"][SCENES[1]]
    rail, = cell.positioners
    pose = list(rail.placement)
    pose[11] -= 220.-SADDLE_HEIGHT
    rail.placement = tuple(pose)
    bed = next(f for f in cell.fixtures if f.id.endswith("zhongke_rail"))
    mesh = _floor_rail_mesh(r["gantry_stroke_mm"]+1000., 580., pose[11]-5., r["floor_z"])
    cell.assets[bed.envelope["path"]] = mesh.export(file_type="stl")
    sc = StaticScene(cell, k.model, k, geometry=geos)
    home = build_world(cell, k.model, k, k.model.joint_zeros, static_scene=sc)
    hits = sorted(h.names for h in check_world(home))
    with reference_collision():
        assert hits == sorted(h.names for h in check_world(home))
    old = coverage(cell, k, geos)
    assert old["covered_names"] == current["reach"]["covered_names"]
    seat = ("fixture:"+bearing_surface(cell).holder_fixture.id, "part:"+part.id)
    saddle = home.positioners[0].mesh.bounds
    record["placement_control"] = dict(assumed_height_mm=220., saddle_bounds_mm=saddle,
                                       base_saddle_gap_mm=home.robot_links[0].mesh.bounds[0, 2]-saddle[1, 2],
                                       home_hits=hits, coverage_pct=old["coverage_pct"],
                                       holds=seat in sc.allowed_pairs)
    record["sha256_after"] = digest(path)
    assert record["sha256_after"] == record["sha256_before"]
    save(TARGET/key/"record.json", record)
    print("control", key, hits, old["covered"], flush=True)


def check_artifacts(data):
    f8 = data["f8"]
    chosen = f8["selected"]
    if chosen is None:
        assert not f8["exports"] and (f8["attempts"] or data["home_fast"])
        return
    assert not data["home_fast"] and chosen["stations"] == chosen["clear_stations"]
    assert chosen["rrt"] and chosen["status"] == "CLEAR" and not chosen["codes"]
    text = {}
    for kind, info in f8["exports"].items():
        path = OUT / info["file"]
        assert path.resolve().is_relative_to(TARGET.resolve()) and digest(path) == info["sha256"]
        text[kind] = path.read_text(encoding="utf-8")
    report = json.loads(text["json"])
    rows = list(csv.DictReader(text["csv"].splitlines()))
    n = chosen["stations"]
    assert report["point_count"] == sum(int(r["point_count"]) for r in rows) == n
    assert all(r["source_status"] == "CLEAR" and r["unsafe"] == "False" for r in rows)
    assert "CLEAR" in text["md"] and chosen["name"] in text["md"]
    assert len(re.findall(r"^P\[\d+\]\{", text["fanuc_ls"], re.M)) == n
    assert len(re.findall(r"CONST robtarget p\d+ :=", text["abb_rapid"])) == n
    assert len(re.findall(r"^C\d+=", text["yaskawa_inform"], re.M)) == n
    if chosen["rail_mm"] is not None:
        axes = [
            re.findall(r"GP2:\s*UF[^\n]+\s+J1\s*=\s*([-\d.]+) mm", text["fanuc_ls"]),
            re.findall(r"CONST robtarget p\d+ := .+,\[([-\d.]+),9E9", text["abb_rapid"]),
            re.findall(r"^EC\d+=([-\d.]+)", text["yaskawa_inform"], re.M),
        ]
        values = np.asarray(axes, dtype=float)
        assert values.shape == (3, n)
        weld, = [s for s in report["segments"] if s["phase"] == "weld"]
        during = values[:, weld["first_point"]-1:weld["last_point"]]
        error = np.max(abs(during-chosen["rail_mm"]))
        spread = np.max(np.ptp(values, axis=0))
        assert max(error, spread) < 1e-6
        f8.update(weld_axis_error_mm=error, three_brand_axis_spread_mm=spread)


def reconcile(d, historical):
    fixed, large = (d["cells"][k] for k in SCENES)
    for a in (fixed, large):
        assert a["home_fast"] == a["home_reference"]
        assert a["holds"] and a["seating_error_mm"] < 1e-5
        assert a["reach"]["covered"]+len(a["reach"]["missed"]) == d["seams_total"]
        check_artifacts(a)
    if d["file"] == "4-LB5M.STEP":
        reach = large["reach"]
        reach["lateral_only_exceeds_radius"] = [
            w["name"] for w in d["seams"] if w["name"] in reach["missed"] and
            max(abs(w[end][1]-reach["shoulder_mm"][1]) for end in ("start", "end")) > reach["radius_mm"]]
    old, = [x for x in historical["screened"] if x["file"] == d["file"]]
    prior = next((x for x in historical["tested"] if x["file"] == d["file"]), None)
    assert old["sha256"] == d["sha256_before"] == d["sha256_after"] == digest(SOURCE/d["file"])
    d["cross_check"] = dict(same_hash=True, old_extents_mm=old["extents_mm"],
                            rounded_extent_match=all(abs(a-b) <= .051 for a, b in
                                                     zip(old["extents_mm"], d["extents_mm"])),
                            old_screening=old["fit"], old_fixed_tested=prior is not None)
    if prior:
        d["cross_check"].update(previous_seams=prior["seams_total"],
                                delta_seams=d["seams_total"]-prior["seams_total"],
                                same_positions=d["position_counts"] == prior["position_counts"],
                                length_delta_mm=d["total_length_mm"]-prior["total_length_mm"],
                                old_f8_seams=prior["seams_tested"], old_f8_status=prior["raw_f8_status"])
    assert sum(d["position_counts"].values()) == d["seams_total"]
    assert abs(large["saddle_height_mm"] - 140.) < 1e-6


def dims(values):
    return " × ".join(f"{v:.1f}" for v in values)


def pct(a, n):
    return f"{a}/{n}（{100*a/n:.1f}%）"


def markdown(records, totals):
    lines = ["# 中科 1.0 两种工作站的 1∶3 船舶组立件复核", "",
             "固定台与 140 mm 滑鞍地轨台使用同一 KR 70 R2100-2 URDF。主测时每件导入一次，两档共享同一贴台姿态与识缝结果。安装高度对照另行只读载入。", "",
             f"**几何覆盖**从固定台的 {pct(totals[SCENES[0]]['covered'], totals['seams'])} "
             f"提高到地轨台的 {pct(totals[SCENES[1]]['covered'], totals['seams'])}。"
             "地轨能补足 X 方向的行程。4-LB5M 仍有焊缝超出横向包络。", "",
             f"**代表段规划**　固定台 {totals[SCENES[0]]['clear_runs']}/10，地轨台 "
             f"{totals[SCENES[1]]['clear_runs']}/10。每个通过项仅覆盖一个表列代表段，不能推定整件可焊。", "",
             "## 01　同姿态横向对比", "",
             "外形为贴台后的 X × Y × Z，单位 mm。固定台为 1500 × 1500 × 645，配 1050 × 1050 × 700 钢底座。"
             "大台下列尺寸为长 × 宽，台高 645。行程为 X 轴单边限位。Home 列给出加速核与参考核各自的碰撞对数。", "",
             "| 样件 | 外形 mm | 实体 / 缝 | 水密 | 固定台适配 | 固定 Home | 固定覆盖 | 大台 mm · X 限位 | 地轨 Home | 地轨覆盖 |",
             "|---|---|---:|:---:|---|:---:|---|---|:---:|---|"]
    for d in records:
        a, b = (d["cells"][k] for k in SCENES)
        n = d["seams_total"]
        home = [f"{len(c['home_fast'])}/{len(c['home_reference'])}" for c in (a, b)]
        lines.append(f"| {Path(d['file']).stem} | {dims(d['extents_mm'])} | {d['solids']} / {n} | "
                     f"{'是' if d['watertight'] else '否'} | {'台内' if a['fits'] else '悬伸'} | "
                     f"{home[0]} | {pct(a['reach']['covered'], n)} | {dims(b['table_mm'][:2])} · "
                     f"±{b['stroke_mm']/2:.0f} | {home[1]} | {pct(b['reach']['covered'], n)} |")
    lines += ["", "## 02　F6 分布与 F8 代表段", "",
              "焊位按 PB/2F、PF/3F、PC/2G、PD/4F 顺序计数。表中每个通过项依次给出焊缝名、沿缝起止里程 mm、"
              "整机采样站数、节拍 s，最后一列给出地轨焊接时坐标。两档独立筛选，区间不同的节拍不可用于比较提效。", "",
              "| 样件 | PB / PF / PC / PD | 固定台 F8 | 大型地轨 F8 | X mm | 包络外与干涉原因 |",
              "|---|---|---|---|---:|---|"]
    for d in records:
        notes, f8 = [], []
        pos = " / ".join(str(d["position_counts"].get(k, 0)) for k in ("PB/2F", "PF/3F", "PC/2G", "PD/4F"))
        for sid, tag in zip(SCENES, ("固定", "地轨")):
            cell = d["cells"][sid]
            for cause, count in cell["reach"]["reasons"].items():
                if sid == SCENES[0]:
                    notes.append(f"超出固定臂包络 {count} 条")
                else:
                    notes.append(f"地轨 · {cause} {count} 条")
            for names in cell["home_fast"]:
                notes.append(f"{tag} Home " + " 与 ".join(names) + " 干涉")
            s = cell["f8"]["selected"]
            if s:
                start, end = s["range_mm"]
                f8.append(f"CLEAR · {s['name']} {start:.2f}–{end:.2f} · {s['stations']} 站 · {s['duration_s']:.3f} s")
            else:
                f8.append(cell["f8"].get("blocked", "候选未通过") + "，未导出")
        x = f"{s['rail_mm']:+.3f}" if s else "—"
        lines.append(f"| {Path(d['file']).stem} | {pos} | {f8[0]} | {f8[1]} | {x} | {'，'.join(notes) or '未见包络外焊缝'} |")
    lines += ["", "## 03　两件重点样件", ""]
    for d in (records[9], records[3]):
        a = d["cells"][SCENES[1]]
        s = a["f8"]["selected"]
        lines += [f"### {d['file']}", "",
                  f"原始包围盒两角为 {tuple(round(x, 2) for x in d['raw_bounds_mm'][0])} 和 "
                  f"{tuple(round(x, 2) for x in d['raw_bounds_mm'][1])} mm。"
                  f"放平旋转 {d['tilt_deg']:.2f}°，平面校正 {d['yaw_deg']:.2f}°，贴台误差 {a['seating_error_mm']:.3g} mm。"
                  f"地轨中心 Y 为 {a['rail_y_mm']:.1f} mm，有效行程 {a['stroke_mm']:.0f} mm。", ""]
        if s:
            lines += [f"{s['name']} 全长 {s['original_mm']:.2f} mm，仅取 {s['length_mm']:.2f} mm。"
                      f"工作角 {s['work_deg']:g}°，行走角 {s['travel_deg']:g}°，{s['clear_stations']}/{s['stations']} 站通过。"
                      f"三品牌程序焊接段外轴与求解值最大偏差 {a['f8']['weld_axis_error_mm']:.3g} mm。"
                      f" [打开该段报表]({a['f8']['exports']['md']['file']})", ""]
        if d is records[9]:
            lines += ["固定台虽能完成该局部焊段，但工件两端悬伸，固定工位的结果不能代替夹紧与承载验证。", ""]
        else:
            lines += ["固定台在 Home 即与钢底座干涉，停止该档 F8，未输出程序。大台消除了底座干涉。"
                      f"其中 {len(a['reach']['lateral_only_exceeds_radius'])} 条焊缝至少有一个端点仅 Y 向距离就超过肩部包络半径。"
                      "仅增加 X 行程无效，需重新分面、调整横向站位或另设工位后复验。", ""]
    lines += ["## 04　旧数据与 140 mm 修复的影响", "",
              "旧版 [固定台记录](zhongke_v1_1to3_benchmark.json) 有 10 件外形筛查、6 件焊缝实测，未提供大型地轨历史 F8。"
              "下表保留旧测试范围。旧多缝状态与本次单段结果不可直接相减。", "",
              "| 样件 | 外形按旧精度一致 | 旧识缝 → 本次 | 焊位统计 | 旧固定台首轮 F8 |",
              "|---|:---:|---:|---|---|"]
    for d in records:
        c = d["cross_check"]
        previous = c.get("previous_seams", "未测")
        status = f"{c['old_f8_seams']} 条 · {c['old_f8_status']}" if c["old_fixed_tested"] else "未测"
        positions = ("一致" if c["same_positions"] else "变化") if c["old_fixed_tested"] else "—"
        lines.append(f"| {Path(d['file']).stem} | {'是' if c['rounded_extent_match'] else '否'} | "
                     f"{previous} → {d['seams_total']} | {positions} | {status} |")
    control = records[0]["placement_control"]
    now = records[0]["cells"][SCENES[1]]
    lines += ["", "### 滑鞍安装高度对照", "",
              "仅在内存中重建 220 mm 的旧安装假设，保持网格实际高度 140 mm、现有刚体、限位、碰撞规则和贴台姿态。"
              "这是单变量对照，不能视为运行旧版本的结果。", "",
              f"- 滑鞍下表面 Z 从 {control['saddle_bounds_mm'][0][2]:g} 移至 {now['saddle_bounds_mm'][0][2]:g} mm，"
              f"基座至鞍顶间距由 {control['base_saddle_gap_mm']:.3f} 降至 {now['base_saddle_gap_mm']:.3f} mm，"
              f"床身至滑鞍间隙为 {now['saddle_bed_gap_mm']:g} mm。",
              f"- 十件中，Home 碰撞对数变化 {totals['changed_home']} 件，覆盖数变化 {totals['changed_coverage']} 件。"
              "机器人基座与 X 轴限位保持不变。",
              "- 本批每件均以一个 CAD 部件贴台，20 组贴台接触复核均通过。修复后的 holds 复核对合法贴台没有改变。"
              "下沉 3 mm 的穿透由独立负对照测试拦截。", "",
              "## 05　验证口径与文件", "",
              f"- 肩部到焊缝折线顶点按 {now['reach']['radius_mm']:.3f} mm 的模型几何包络筛选。"
              "地轨按 X 投影裁剪到软硬限位交集。所有顶点在内才计一条。覆盖不保证姿态可解或转场无碰撞。",
              "- 在朝上 PB 焊缝中优先选靠近工作区的片段。候选先检查直达路径，通过项另启用 RRT 复核完整 Home、转场、"
              "进枪、焊接和退枪。未包含回 Home、翻身或其他焊缝，节拍为模拟运动时间。",
              f"- 本次逐项核对 {totals['files']} 份导出文件，三品牌外轴同站读数最大差 "
              f"{totals['max_rail_spread_mm']:.3g} mm。全批最大贴台误差 {totals['max_seating_error_mm']:.3g} mm。",
              f"- [结构化记录]({PREFIX}benchmark.json) 包含全部源文件前后 SHA-256、焊缝坐标、超距、失败尝试与导出文件摘要。"
              "全部 10 份哈希与旧记录一致。每个有效样本导出 FANUC、ABB、Yaskawa 程序和 Markdown、JSON、CSV 报表，"
              "位于 [分件目录](zhongke_1to3_exports/)。",
              "- **严禁直接上机。** 非水密网格不能保证内部包含检测，离散采样未覆盖连续扫掠。"
              "未核验实际夹紧、悬伸承载、线缆与送丝机、控制器及联锁。现场须重新标定、评定工艺并进行安全验证。", ""]
    return "\n".join(lines)


def report():
    old = OUT / "zhongke_v1_1to3_benchmark.json"
    historical = json.loads(old.read_text("utf-8-sig"))
    records = []
    for key in FILES:
        record = json.loads((TARGET/key/"record.json").read_text("utf-8"))
        assert record["file"] == key+".STEP"
        reconcile(record, historical)
        records.append(record)
    stats = dict(seams=sum(d["seams_total"] for d in records), sha256_verified=len(records),
                 changed_home=0, changed_coverage=0)
    for sid in SCENES:
        cells = [d["cells"][sid] for d in records]
        stats[sid] = dict(covered=sum(c["reach"]["covered"] for c in cells),
                          clear_runs=sum(bool(c["f8"]["selected"]) for c in cells),
                          clear_homes=sum(not c["home_fast"] for c in cells))
    for d in records:
        a, b = d["placement_control"], d["cells"][SCENES[1]]
        stats["changed_home"] += int(a["home_hits"] != b["home_fast"])
        stats["changed_coverage"] += int(a["coverage_pct"] != b["reach"]["coverage_pct"])
    stats["files"] = sum(len(c["f8"]["exports"]) for d in records for c in d["cells"].values())
    stats["max_rail_spread_mm"] = max(
        d["cells"][SCENES[1]]["f8"].get("three_brand_axis_spread_mm", 0.) for d in records)
    stats["max_seating_error_mm"] = max(c["seating_error_mm"] for d in records for c in d["cells"].values())
    text = markdown(records, stats)
    save(OUT/(PREFIX+"benchmark.json"), dict(summary=stats, source_dir=str(SOURCE), records=records,
         previous_file=old.name, old_sha256=digest(old),
         control="220 mm 仅重建旧安装高度假设，沿用当前碰撞规则。",
         limitations="代表段离散复核。未验证全件焊接、连续扫掠、实物夹紧和实体控制器。严禁直接上机。"))
    (OUT/(PREFIX+"report.md")).write_text(text, encoding="utf-8")
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("parts", nargs="*")
    parser.add_argument("--control-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    for key in ([] if args.report_only else args.parts or FILES):
        if key not in FILES:
            parser.error("不在授权的 10 件清单内")
        if not args.control_only:
            measure(key)
        compare_control(key, json.loads((TARGET/key/"record.json").read_text("utf-8")))
    if not args.parts or args.report_only:
        report()
