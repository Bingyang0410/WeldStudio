from datetime import datetime, timezone
import re

from weldstudio.core.models import WeldError
from ..base import ExportResult


def identifier(raw, length):
    """ASCII identifiers only. Never copy untrusted names into free-form instructions."""
    if not isinstance(raw, str):
        raise WeldError("ERR_EXPORT_OPTION", "名称必须为字符串")
    clean = re.sub("[^A-Za-z0-9_]+", "_", raw).strip("_").upper() or "WELD"
    if not clean[0].isalpha():
        clean = "W_"+clean
    return clean[:length]


def timestamp_utc(value):
    """Offline defaults are deterministic; normalize explicit offsets before formatting."""
    try:
        if value is None:
            return datetime(2000, 1, 1)
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        if isinstance(value, datetime):
            return value.astimezone(timezone.utc) if value.tzinfo else value
    except (ValueError, OverflowError):
        pass
    raise WeldError("ERR_EXPORT_OPTION", "timestamp 应为 datetime 或 ISO 日期时间")


def number(v):
    n = f"{v:.6f}".rstrip("0").rstrip(".")
    if v != 0 and float(n) == 0:
        raise WeldError("ERR_EXPORT_OPTION", "数值超出输出精度")
    return n


def process_numbers(ir):
    schedules = {}
    for summary in ir.weld_summaries:
        schedules.setdefault(summary.process, len(schedules)+1)
    return schedules


def schedule_label(k, proc):
    return (f"Schedule {k}: {number(proc.voltage_v)}V {number(proc.current_a)}A "
            f"{number(proc.speed_mm_s)}mm/s")


def pass_label(point):
    # Preserve case in comments, excluding newlines and instruction delimiters.
    index = point.pass_index+1
    name = re.sub("[^A-Za-z0-9_. -]+", "_", point.process.pass_name or "").strip("_ ")[:24]
    return f"Pass {index} {name or f'PASS_{index}'}"


def external_values(ir, point):
    return [v for key in ir.external_units for v in point.positioner_joints[key]]


def check_options(ir, mode, supported, extra):
    if extra:
        raise WeldError("ERR_EXPORT_OPTION", f"不支持的导出选项 {', '.join(sorted(extra))}")
    if not isinstance(mode, str) or mode not in supported:
        raise WeldError("ERR_EXPORT_OPTION", f"pose_mode 应为 {' 或 '.join(supported)}")
    if ir.dof != 6 or ir.joint_units != ("deg",)*6:
        raise WeldError("ERR_EXPORT_OPTION", "该后处理器要求机器人有六个旋转轴")


def result(plugin, ir, name, lines, warnings=(), **metadata):
    text = "\r\n".join(lines)+"\r\n"
    notes = list(ir.warnings)
    if name != ir.program_name:
        notes.append(f"程序名已规范化为 {name}")
    notes.extend(warnings)
    metadata.update(point_count=len(ir.points), source_status=ir.source_status, unsafe=ir.unsafe,
                    code_counts=ir.code_counts, program_name=name)
    return ExportResult(plugin.plugin_id, plugin.display_name, name+plugin.file_extension,
                        text.encode("ascii"), text, "ascii", plugin.is_complete, tuple(notes), metadata)


def dual_header(ir):
    if hasattr(ir, "arm_slot"):
        yield f"DUAL ARM {ir.arm_slot} - OFFLINE SIMULATION REVIEW ONLY"
        yield "NOT VERIFIED ON DUAL CONTROLLERS - DO NOT RUN ON REAL EQUIPMENT"
        yield "VERIFY BOTH E-STOP INTERLOCKS, RAIL HARD LIMITS AND LIGHT CURTAINS"
        yield "CHECK I/O MAPPING, WIRE FEEDER AND DRESS PACK INTERFERENCE"
        yield "VALIDATE TIMING, SIGNAL RESET AND CONTINUOUS PATHS BEFORE DEPLOYMENT"


def sync_at(ir, point):
    return getattr(ir, "sync_by_point", {}).get(point.index)


def draft_lines(ir):
    if ir.unsafe:
        yield "!!! UNSAFE DRAFT !!!"
        yield "SIMULATION ONLY - NEVER RUN"
        for key, n in sorted(ir.code_counts.items()):
            yield f"{re.sub('[^A-Z_0-9]', '_', key)}={n}"
