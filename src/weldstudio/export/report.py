"""Pure, UTF-8 reports for a reviewed trajectory and its process settings."""
import csv
from dataclasses import asdict
from html import escape
from io import StringIO
from itertools import groupby
import json

from weldstudio.core.models import WeldError
from .base import ExportResult
from .ir import build_ir, require_current_source, require_exportable

DISCLAIMER = ("离散采样仿真仅覆盖已检站位，未验证连续扫掠或实体控制器。"
              "严禁直接上机。时间为仿真运动时间，不含控制器等待、起收弧及实际加减速。")


def report_data(project, solved, ir):
    require_exportable(solved, allow_unsafe=ir.unsafe)
    require_current_source(project, solved)
    if (solved.program.id != ir.program_id or len(ir.points) != len(solved.frames)
            or solved.report.status != ir.source_status or solved.report.code_counts != ir.code_counts):
        raise WeldError("ERR_EXPORT_UNSAFE", "报表与轨迹来源不一致")
    welds = []
    for summary in ir.weld_summaries:
        row = asdict(summary)
        process = row.pop("process")
        row["process_name"] = process.pop("name")
        details = {**row, **process}
        if summary.pass_index is None:
            for key in PASS_FIELDS:
                del details[key]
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
    return {**extra, "report-schema": "weldstudio/report/1", "project_name": project.name,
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
    lines = [f"# {_md(data['project_name'])} · 工艺与程序报表", ""]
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
    writer.writerow(fields)
    welds = {w["segment_index"]: w for w in data["welds"]}
    for segment in data["segments"]:
        row = {**data, **welds.get(segment["segment_index"], {}), **segment}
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
    return ExportResult("report_"+fmt, "工艺报表", "report."+fmt, text.encode("utf-8"), text,
                        "utf-8", True, ir.warnings, {"point_count": len(ir.points),
                                                  "source_status": ir.source_status, "unsafe": ir.unsafe})
