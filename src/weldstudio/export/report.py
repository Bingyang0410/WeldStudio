"""Pure, UTF-8 reports for a reviewed trajectory and its process settings."""
import csv
from dataclasses import asdict
from html import escape
from io import StringIO
from itertools import groupby
import json

from weldstudio.core.models import WeldError
from weldstudio.welds.classify import classify_project_welds
from weldstudio.welds.setups import active_setup
from weldstudio.trajectory.positioner_opt import positioner_metrics
from .base import ExportResult
from .dual import DualTrajectoryIR, build_dual_ir
from .ir import build_ir, require_current_source, require_exportable

DISCLAIMER = ("离散采样仿真仅覆盖已检站位，未验证连续扫掠或实体控制器。"
              "严禁直接上机。时间为仿真运动时间，不含控制器等待、起收弧及实际加减速。")


SETUP_FIELDS = ("setup_id", "setup_name", "flip_note")


def _report_name(data, stem, fmt):
    suffix = "_"+data["setup_id"] if "setup_id" in data else ""
    return stem+suffix+"."+fmt


def _setup_lines(data):
    if "setup_id" not in data:
        return []
    return [f"## 装夹工步 · {_md(data['setup_id'])}", "",
            f"**{_md(data['setup_name'])}**　{_md(data['flip_note'])}", ""]


def report_data(project, solved, ir):
    require_exportable(solved, allow_unsafe=ir.unsafe)
    require_current_source(project, solved)
    setup = active_setup(project)
    expected = dict(setup_id=setup.id, setup_name=setup.name, flip_note=setup.flip_note) if setup else {}
    if ir.setup_info != expected:
        raise WeldError("ERR_EXPORT_UNSAFE", "报表工步与当前装夹不一致")
    if (solved.program.id != ir.program_id or len(ir.points) != len(solved.frames)
            or solved.report.status != ir.source_status or solved.report.code_counts != ir.code_counts):
        raise WeldError("ERR_EXPORT_UNSAFE", "报表与轨迹来源不一致")
    welds = []
    seams = {w.id: w for w in project.welds}
    for summary in ir.weld_summaries:
        row = asdict(summary)
        process = row.pop("process")
        # Keep the historical report wire format for projects that never used
        # M15 weave extensions. New fields are emitted only for an active weave.
        if not process.get("weave"):
            for key in ("weave_pattern", "weave_frequency_hz", "weave_dwell_s", "weave_shape_mm"):
                process.pop(key, None)
        row["process_name"] = process.pop("name")
        details = {**row, **process}
        if summary.pass_index is None:
            for key in PASS_FIELDS:
                del details[key]
        targets = solved.program.segments[summary.segment_index].positioner_targets
        for key, q in targets.items():
            details.update(positioner_metrics(project, seams[summary.weld_id], key, q))
        welds.append(details)
    segments, t = [], 0.
    for index, group in groupby(ir.points, key=lambda p: p.segment_index):
        points = list(group)
        first, last = points[0], points[-1]
        segments.append(dict(segment_index=index, phase=first.phase, weld_id=first.weld_id,
                             weld_name=first.weld_name, point_count=len(points),
                             first_point=first.index, last_point=last.index,
                             duration_s=round(last.t_s-t, 9), speed_mm_s=first.speed_mm_s
                             if first.motion_type == "linear" else None,
                             speed_pct=first.speed_pct if first.motion_type == "joint" else None))
        if first.pass_index is not None:
            segments[-1]["pass_index"] = first.pass_index
        t = last.t_s
    extra = {"correction": asdict(solved.correction)} if solved.correction is not None else {}
    if solved.correction and solved.correction_weld_ids is not None:
        extra["correction"]["target_weld_ids"] = solved.correction_weld_ids
    return {**ir.setup_info, **extra, "report-schema": "weldstudio/report/1", "project_name": project.name,
            "program_name": ir.program_name, "program_id": ir.program_id, "robot_name": ir.robot_name,
            "dof": ir.dof, "frame_ref": asdict(ir.frame_ref),
            "workstation": dict(parts=[p.name for p in project.parts],
                                fixtures=[f.name for f in project.fixtures],
                                positioners=[dict(id=p.id, kind=p.kind, axes=len(p.axes))
                                             for p in project.positioners]),
            "source_status": ir.source_status, "code_counts": ir.code_counts,
            "unsafe": ir.unsafe, "warnings": ir.warnings, "point_count": len(ir.points),
            "duration_s": ir.duration_s, "welds": welds, "segments": segments, "disclaimer": DISCLAIMER}


def _md(value):
    text = escape(str(value)).replace("\\", "\\\\").replace("|", "\\|")
    return " ".join(text.splitlines())


def _markdown(data):
    cell = data["workstation"]
    ref = data["frame_ref"]
    axes = [f"{_md(p['id'])} ({_md(p['kind'])}, {p['axes']} 轴)" for p in cell["positioners"]]
    lines = [f"# {_md(data['project_name'])} · 工艺与程序报表", "", *_setup_lines(data)]
    lines.extend(f"> **{_md(w)}**" for w in data["warnings"])
    lines.extend([
        f"- 程序 **{_md(data['program_name'])}** · {_md(data['program_id'])}",
        f"- 机器人 {_md(data['robot_name'])} · {data['dof']} 轴 · UF {ref['uframe_num']} / UT {ref['utool_num']}",
        f"- 工件 {'、'.join(map(_md, cell['parts'])) or '无'}",
        f"- 夹具 {'、'.join(map(_md, cell['fixtures'])) or '无'} · 变位机 {'、'.join(axes) or '无'}",
        f"- 共 {data['point_count']} 个点 · {len(data['segments'])} 段 · 运动时间 {data['duration_s']:.3f} s",
        "", "## 整机诊断", "", f"扫描状态 **{data['source_status']}**", "",
    ])
    if "correction" in data:
        correction = data["correction"]
        m = correction["offset_matrix"]
        lines.extend(["### 传感纠偏", "",
                      f"方式 **{correction['method']}** · 置信度 {correction['confidence']:.4f} · 世界系偏移矩阵（mm）",
                      "", "```"])
        lines.extend(" ".join(f"{v:12.7f}" for v in m[i:i+4]) for i in range(0, 16, 4))
        lines.extend(["```", ""])
        if "target_weld_ids" in correction:
            lines.extend(["指定焊缝及关联工件 · "+", ".join(map(_md, correction["target_weld_ids"])), ""])
    counts = data["code_counts"]
    lines.extend([f"- {_md(code)} × {n}" for code, n in sorted(counts.items())] or ["无 PE 诊断记录。"])
    lines.extend(["", "## 焊缝工艺", "",
                  "| 焊缝 | 组别 | 工艺 | 长度 mm | 工作角 ° | 行走角 ° | 电压 V | 电流 A | 焊速 mm/s | 起弧 s | 收弧 s | 摆动 |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
    for w in data["welds"]:
        row = [_md(w[k]) for k in ("name", "group", "process_name")]
        row += [f"{w[k]:g}" for k in ("length_mm", "work_angle_deg", "travel_angle_deg", "voltage_v",
                                      "current_a", "speed_mm_s", "arc_start_s", "arc_end_s")]
        lines.append("| "+" | ".join([*row, "开启" if w["weave"] else "关闭"])+" |")
    rotary = [w for w in data["welds"] if "positioner_angles_deg" in w]
    if rotary:
        lines.extend(["", "## 船形焊变位机目标角", "",
                      "| 焊缝 | 变位机 | 目标角 (deg) | 原焊位 → 焊接焊位 | 与 +Z 夹角 |",
                      "|---|---|---|---|---|"])
        for w in rotary:
            angles = " / ".join(f"A{i} {v:+.9f}°" for i, v in enumerate(w["positioner_angles_deg"], 1))
            lines.append(f"| {_md(w['name'])} | {_md(w['positioner_id'])} | {angles} | "
                         f"{w['before_position']} → {w['after_position']} | "
                         f"{w['before_approach_z_deg']:.3f}° → {w['after_approach_z_deg']:.3f}° |")
    passes = [w for w in data["welds"] if "pass_index" in w]
    if passes:
        lines.extend(["", "## 多道焊明细", "",
                      "| 焊缝 | 道次 | 名称 | 横向 mm | 高度 mm | 摆幅 mm | 焊接段序 |",
                      "|---|---:|---|---:|---:|---:|---:|"])
        for w in passes:
            lines.append(f"| {_md(w['name'])} | {w['pass_index']+1} | {_md(w['pass_name'])} | "
                         f"{w['lateral_offset_mm']:g} | {w['height_offset_mm']:g} | "
                         f"{w['weave_width_mm']:g} | {w['segment_index']+1} |")
    lines.extend(["", "## 程序段序", "",
                  "| 段序 | 阶段 | 焊缝 | 点号 | 点数 | 时间 s | 速度 |",
                  "|---:|---|---|---|---:|---:|---:|"])
    for s in data["segments"]:
        speed = f"{s['speed_pct']}%" if s["speed_pct"] else f"{s['speed_mm_s']:g} mm/s"
        lines.append(f"| {s['segment_index']+1} | {s['phase']} | {_md(s['weld_name'] or '—')} | "
                     f"{s['first_point']}–{s['last_point']} | {s['point_count']} | {s['duration_s']:.3f} | {speed} |")
    lines += ["", "## 安全说明", "", data["disclaimer"], ""]
    return "\n".join(lines)


CSV_FIELDS = ("project_name", "program_name", "robot_name", "source_status", "unsafe", "segment_index",
              "phase", "first_point", "last_point", "point_count", "duration_s", "speed_pct", "speed_mm_s",
              "weld_id", "weld_name", "group", "process_name", "length_mm", "work_angle_deg",
              "travel_angle_deg", "voltage_v", "current_a", "arc_start_s", "arc_end_s", "weave")


PASS_FIELDS = ("pass_index", "pass_name", "lateral_offset_mm", "height_offset_mm", "weave_width_mm")


def _csv_value(value):
    if isinstance(value, str) and value.lstrip("\ufeff \t\r\n\v\f").startswith(("=", "+", "-", "@")):
        return "'"+value
    return value


def _csv(data):
    buffer = StringIO(newline="")
    writer = csv.writer(buffer, dialect="excel", lineterminator="\r\n")
    fields = CSV_FIELDS + (PASS_FIELDS if any("pass_index" in w for w in data["welds"]) else ())
    if "correction" in data:
        correction = data["correction"]
        fields += ("correction_method", "correction_confidence", "correction_offset_matrix")
        if "target_weld_ids" in correction:
            fields += ("target_weld_ids",)
            data = dict(data, target_weld_ids=json.dumps(correction["target_weld_ids"]))
        data = dict(data, correction_method=correction["method"], correction_confidence=correction["confidence"],
                    correction_offset_matrix=json.dumps(correction["offset_matrix"]))
    if "setup_id" in data:
        fields += SETUP_FIELDS
    if any("positioner_angles_deg" in w for w in data["welds"]):
        fields += ("positioner_id", "positioner_angles_deg", "before_position", "after_position",
                   "before_approach_z_deg", "after_approach_z_deg")
    writer.writerow(fields)
    welds = {w["segment_index"]: w for w in data["welds"]}
    for segment in data["segments"]:
        row = {**data, **welds.get(segment["segment_index"], {}), **segment}
        if "positioner_angles_deg" in row:
            row["positioner_angles_deg"] = json.dumps(row["positioner_angles_deg"])
        writer.writerow(_csv_value(row.get(k)) for k in fields)
    return buffer.getvalue()


def export_report(project, solved, ir=None, *, fmt="md") -> ExportResult:
    """One row per segment in CSV. Weld-only fields are blank on travel segments."""
    if ir is None:
        ir = build_ir(project, solved)
    data = report_data(project, solved, ir)
    fmt = fmt.lower().lstrip(".")
    if fmt == "md":
        text = _markdown(data)
    elif fmt == "json":
        text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n"
    elif fmt == "csv":
        text = _csv(data)
    else:
        raise WeldError("ERR_EXPORT_OPTION", f"未知报表格式 {fmt}")
    return ExportResult("report_"+fmt, "工艺报表", _report_name(data, "report", fmt), text.encode("utf-8"), text,
                        "utf-8", True, ir.warnings, {"point_count": len(ir.points),
                                                  "source_status": ir.source_status, "unsafe": ir.unsafe})


def _dual_data(project, solved, ir):
    labels = classify_project_welds(project)
    ids = ir.robot_ids
    slots = {rid: f"Arm-{slot}" for slot, rid in enumerate(ids, 1)}
    axes = [dict(id=p.id, name=p.name, kind=p.kind, carries_robot=p.carries_robot,
                 units=["mm" if a.kind == "prismatic" else "deg" for a in p.axes])
            for p in project.positioners]
    mode = "dual_gantry_inverted" if ir.min_saddle_gap_mm is not None else "dual_floor_opposed"
    cell = dict(layout_mode=mode, parts=[p.name for p in project.parts],
                fixtures=[f.name for f in project.fixtures], positioners=axes)
    barriers = [dict(asdict(b), waiting_arm=slots[b.waiting_robot_id], releasing_arm=slots[b.releasing_robot_id],
                     signal_num=100+b.sync_id, wait_s=b.wait_end_s-b.wait_start_s) for b in ir.sync_barriers]
    roots = {w.id: w for w in project.welds}
    arms, welds, segments = [], [], []
    for rid in ids:
        arm = ir.arm_irs[rid]
        events = {e.point_index: e for e in ir.arm_sync_events[rid]}
        owner = dict(arm_slot=slots[rid], robot_id=rid, robot_name=arm.robot_name, dof=arm.dof)
        ordered = solved.assignment.arm_weld_ids[rid]
        arms.append(dict(owner, duration_s=arm.duration_s, source_status=arm.source_status,
                         program_id=arm.program_id, point_count=len(arm.points), code_counts=arm.code_counts,
                         external_units=arm.external_units, weld_ids=ordered,
                         sync_events=[asdict(e) for e in events.values()]))
        by_segment = {}
        for uid in ordered:
            w, c = roots[uid], labels[uid]
            row = dict(owner, weld_id=uid, name=w.name, group=w.group, manual=w.robot_id is not None,
                       ownership="手动" if w.robot_id else "自动", position_code=c.position_code,
                       position_name=c.position_name, length_mm=w.length, work_angle_deg=w.work_angle_deg,
                       travel_angle_deg=w.travel_angle_deg, process_name=w.settings["weld_process"], passes=[])
            for item in arm.weld_summaries:
                if item.weld_id != uid:
                    continue
                process = asdict(item.process)
                process.pop("name")
                run = dict(process, pass_index=item.pass_index, segment_index=item.segment_index,
                           first_point=item.first_point, last_point=item.last_point, length_mm=item.length_mm,
                           work_angle_deg=item.work_angle_deg, travel_angle_deg=item.travel_angle_deg,
                           lateral_offset_mm=item.lateral_offset_mm, height_offset_mm=item.height_offset_mm)
                row["passes"].append(run)
                by_segment[item.segment_index] = dict(row, **run)
                del by_segment[item.segment_index]["passes"]
            welds.append(row)

        prior = 0.
        for index, group in groupby(arm.points, key=lambda pt: pt.segment_index):
            points = list(group)
            first, last = points[0], points[-1]
            row = dict(by_segment.get(index, owner), segment_index=index, phase=first.phase,
                       first_point=first.index, last_point=last.index, point_count=len(points),
                       segment_duration_s=last.t_s-prior, arm_duration_s=arm.duration_s,
                       arm_status=arm.source_status, weld_id=first.weld_id, weld_name=first.weld_name,
                       sync_event="")
            prior = last.t_s
            if last.index in events:
                e = events[last.index]
                b = barriers[e.sync_id-1]
                row.update(b, sync_event=e.role, sync_point=e.point_index)
            segments.append(row)
    return {**ir.arm_irs[ids[0]].setup_info, "report-schema": "weldstudio/dual-report/1", "project_name": project.name,
            "layout_mode": mode, "workstation": cell, "arms": arms, "welds": welds, "segments": segments,
            "strategy": solved.strategy, "arm_times_s": {r: ir.arm_irs[r].duration_s for r in ids},
            "duration_s": ir.duration_s, "single_arm_reference_s": ir.single_arm_reference_s,
            "speedup_ratio": ir.speedup_ratio, "balance_ratio": ir.balance_ratio,
            "mirror_pair_count": len(solved.assignment.mirror_pairs),
            "sync_count": len(barriers), "total_wait_s": sum(b["wait_s"] for b in barriers),
            "sync_barriers": barriers, "min_clearance_mm": ir.min_clearance_mm,
            "min_saddle_gap_mm": ir.min_saddle_gap_mm, "observed_min_saddle_gap_mm": ir.observed_min_saddle_gap_mm,
            "source_status": ir.source_status, "code_counts": ir.code_counts, "warnings": ir.warnings,
            "sample_count": len(solved.sample_times_s), "point_count": sum(a["point_count"] for a in arms),
            "disclaimer": " ".join(ir.warnings)}


def _dual_markdown(data):
    station = data["workstation"]
    axes = [f"{_md(a['id'])}（{_md(a['name'] or a['kind'])}，{' / '.join(a['units'])}）"
            for a in station["positioners"]]
    lines = [f"# {_md(data['project_name'])} · 双臂联合工艺报表", "", *_setup_lines(data),
             f"> **{data['disclaimer']}**", "", "## 工作站与节拍", "",
             f"- 构型 `{data['layout_mode']}`　分配策略 `{data['strategy']}`",
             f"- 工件　{'、'.join(map(_md, station['parts'])) or '无'}",
             f"- 夹具　{'、'.join(map(_md, station['fixtures'])) or '无'}",
             f"- 外轴　{'、'.join(axes) or '无'}", "",
             "| 归属臂 | 机器人 | 自由度 | 焊缝数 | 点数 | 工时 s | 检查 |",
             "|---|---|---:|---:|---:|---:|---|"]
    for a in data["arms"]:
        lines.append(f"| {a['arm_slot']} | {_md(a['robot_name'])} | {a['dof']} | {len(a['weld_ids'])} | "
                     f"{a['point_count']} | {a['duration_s']:.6f} | {a['source_status']} |")
    lines.extend(["", f"**联合节拍 {data['duration_s']:.6f} s　·　提效 {data['speedup_ratio']:.6f}×**",
                  "", f"独立工时之和 {data['single_arm_reference_s']:.6f} s，分配均衡比 {data['balance_ratio']:.6f}，"
                  f"对称配对 {data['mirror_pair_count']} 对。", "", "## 同步与安全", "",
                  f"联合检查 **{data['source_status']}**，共 {data['sample_count']} 帧，"
                  f"采样净距下界 {data['min_clearance_mm']:.6f} mm。",
                  "", f"同步等待 {data['sync_count']} 次，共 {data['total_wait_s']:.6f} s。"])
    if data["min_saddle_gap_mm"] is not None:
        lines += ["", f"最小滑鞍中心距 {data['observed_min_saddle_gap_mm']:.6f} mm，"
                  f"要求 ≥ {data['min_saddle_gap_mm']:g} mm。"]
    for b in data["sync_barriers"]:
        lines.extend(["", f"- 屏障 {b['sync_id']}（信号 {b['signal_num']}）　{b['waiting_arm']} 等待"
                      f" {b['releasing_arm']} 放行，{b['wait_start_s']:.6f}–{b['wait_end_s']:.6f} s，"
                      f"{_md(b['reason_zh'])}。"])
    lines += ["", "## 焊缝分配", "",
              "| 焊缝 | 分组 | 归属 | 方式 | 位置 | 焊长 mm | 工作角 ° | 行走角 ° | 工艺 |",
              "|---|---|---|---|---|---:|---:|---:|---|"]
    for w in data["welds"]:
        lines.append(f"| {_md(w['name'])} | {_md(w['group'])} | {w['arm_slot']} | {w['ownership']} | "
                     f"{w['position_name']} {w['position_code']} | {w['length_mm']:.3f} | "
                     f"{w['work_angle_deg']:g} | {w['travel_angle_deg']:g} | {_md(w['process_name'])} |")
    lines += ["", "## 道次与实际工艺参数", "",
              "| 归属 | 焊缝 | 道次 | 点号 | 横移 / 高度 mm | 工作角 / 行走角 ° | 电压 V | 电流 A | 焊速 mm/s | 起弧 / 收弧 s | 摆动 / 幅宽 mm |",
              "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for w in data["welds"]:
        for i, p in enumerate(w["passes"], 1):
            lines.append(f"| {w['arm_slot']} | {_md(w['name'])} | {i} {_md(p['pass_name'] or '单道')} | "
                         f"{p['first_point']}–{p['last_point']} | {p['lateral_offset_mm']:g} / {p['height_offset_mm']:g} | "
                         f"{p['work_angle_deg']:g} / {p['travel_angle_deg']:g} | {p['voltage_v']:g} | "
                         f"{p['current_a']:g} | {p['speed_mm_s']:g} | {p['arc_start_s']:g} / {p['arc_end_s']:g} | "
                         f"{'开' if p['weave'] else '关'} / {p['weave_width_mm']:g} |")
    return "\n".join([*lines, "", f"`{data['report-schema']}`", ""])


def _dual_csv(data):
    stream = StringIO(newline="")
    writer = csv.writer(stream, dialect="excel", lineterminator="\r\n")
    fields = ("report-schema", "project_name", "layout_mode", "arm_slot", "robot_id", "robot_name", "dof",
              "arm_status", "arm_duration_s", "segment_index", "phase", "first_point", "last_point",
              "point_count", "segment_duration_s", "sync_event", "sync_point", "sync_id", "signal_num",
              "waiting_arm", "releasing_arm", "wait_start_s", "wait_end_s", "wait_s", "reason_zh",
              "weld_id", "weld_name", "ownership", "position_code", "position_name", "group", "process_name",
              "length_mm", "work_angle_deg", "travel_angle_deg", *PASS_FIELDS, "speed_mm_s", "current_a",
              "voltage_v", "arc_start_s", "arc_end_s", "weave", "strategy", "duration_s", "single_arm_reference_s",
              "speedup_ratio", "balance_ratio", "mirror_pair_count", "sync_count", "total_wait_s", "min_clearance_mm",
              "observed_min_saddle_gap_mm", "min_saddle_gap_mm", "source_status", "sample_count", "workstation",
              "disclaimer")
    if "setup_id" in data:
        fields += SETUP_FIELDS
    writer.writerow(fields)
    cell = json.dumps(data["workstation"], ensure_ascii=False)
    for segment in data["segments"]:
        row = {**data, **segment, "workstation": cell}
        writer.writerow(_csv_value(row.get(k)) for k in fields)
    return stream.getvalue()


def export_dual_report(project, dual_solved, dual_ir=None, *, fmt="md") -> ExportResult:
    """Never let a caller-provided IR replace the safety check or relabel a different scan."""
    if dual_ir is not None and not isinstance(dual_ir, DualTrajectoryIR):
        raise WeldError("ERR_EXPORT_UNSAFE", "需要双臂联合轨迹")
    ir = build_dual_ir(project, dual_solved, **(dual_ir._options if dual_ir else {}))
    if dual_ir is not None and dual_ir != ir:
        raise WeldError("ERR_EXPORT_UNSAFE", "报表与联合轨迹不一致")
    data = _dual_data(project, dual_solved, ir)
    fmt = fmt.lower().lstrip(".")
    if fmt == "md":
        text = _dual_markdown(data)
    elif fmt == "json":
        text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+"\n"
    elif fmt == "csv":
        text = _dual_csv(data)
    else:
        raise WeldError("ERR_EXPORT_OPTION", f"未知报表格式 {fmt}")
    return ExportResult("dual_report_"+fmt, "双臂联合工艺报表", _report_name(data, "dual_report", fmt), text.encode("utf-8"),
                        text, "utf-8", True, ir.warnings, dict(point_count=data["point_count"],
                        source_status=ir.source_status, unsafe=False, sync_count=data["sync_count"],
                        duration_s=ir.duration_s, speedup_ratio=ir.speedup_ratio))
