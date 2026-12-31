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


def setup_stem(ir):
    """Keep the full clamping suffix outside the controller's short identifier budget."""
    key = ir.setup_info["setup_id"]
    return identifier(ir.program_name[:-len(key)-1], 27)+"_"+key


def controller_name(ir, length, *, suffix=None):
    if not ir.setup_info:
        suffix = suffix or ""
        return identifier(ir.program_name, length-len(suffix))+suffix
    from hashlib import sha256
    if suffix is None:
        suffix = f"_{ir.arm_slot}" if hasattr(ir, "arm_slot") else ""
        if length == 32 and suffix:
            suffix = f"_ROB{ir.arm_slot}"
    size = length-len(suffix)
    key = ir.setup_info["setup_id"]
    code = identifier(key, 64)
    if len(code) > size or code != key.upper():
        code = "S"+sha256(key.encode()).hexdigest()[:size-1].upper()
    prefix = identifier(ir.program_name[:-len(key)-1], size)
    room = size-len(code)-1
    return (prefix[:room]+"_" if room > 0 else "")+code+suffix


def setup_header(ir):
    for key, value in ir.setup_info.items():
        # Keep user labels inside one comment even for line breaks or LS delimiters.
        clean = "".join(c if c.isprintable() else " " for c in value).replace(";", "；")
        yield f"{key} = {clean}"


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
    filename = name+plugin.file_extension
    encoding = "ascii"
    if ir.setup_info:
        encoding = "utf-8"
        metadata.update(ir.setup_info)
        if not hasattr(ir, "arm_slot"):
            filename = setup_stem(ir)+plugin.file_extension
    return ExportResult(plugin.plugin_id, plugin.display_name, filename,
                        text.encode(encoding), text, encoding, plugin.is_complete, tuple(notes), metadata)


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


def motion_notes(ir, point, brand):
    """Annotate only verified movements, in order, before the park segment."""
    if point.coordination:
        data = point.coordination
        axis = identifier(data["axis_id"], 20)
        if point.arc_event in ("start", "start_end"):
            yield (f"COORD WELD {identifier(point.weld_id, 24)}: positioner {axis} "
                   f"{number(data['start_deg'])} -> {number(data['end_deg'])} deg, ratio {number(data['ratio'])}")
        prefix = {"ABB": "extaxis_", "KUKA": "$AX_"}.get(brand, "")
        yield f"COORD_POINT {point.index} {prefix}{axis}={point.positioner_joints[data['axis_id']][0]:.6f} deg"
    if point.sense_index is None:
        return
    record = next(s for s in ir.sense_instructions if s["weld_id"] == point.weld_id)
    key = identifier(point.weld_id, 24)
    if point.sense_index == 0:
        prefix = "" if brand == "ABB" else "TOUCH "
        yield (f"{prefix}SENSE WELD {key}: {len(record['points'])} pts, "
               f"backoff {number(record['backoff_mm'])} mm / {record['mode']}")
        yield {"ABB": "SearchSense trigger", "KUKA": "$TOUCH offset - verify before use"}.get(
            brand, "USE TOUCH-SENSE OFFSET")
    yield f"SENSE_POINT {key}_{point.sense_index+1} P{point.index}"


def coordination_enabled(ir):
    return ir.coordination
