"""ASCII TP listing for offline review. No TP compilation or device protocols."""
from datetime import datetime, timezone
from math import floor

from weldstudio.core.models import WeldError
from .common import draft_lines, identifier, result


def _date(value):
    if value is None:
        value = datetime(2000, 1, 1)  # deterministic offline listing stamp
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value)
        except ValueError as exc:
            raise WeldError("ERR_EXPORT_OPTION", "timestamp 应为 ISO 日期时间") from exc
    if not isinstance(value, datetime):
        raise WeldError("ERR_EXPORT_OPTION", "timestamp 应为 datetime 或 ISO 日期时间")
    if value.tzinfo:
        value = value.astimezone(timezone.utc)
    return value.strftime("DATE %y-%m-%d  TIME %H:%M:%S")


def _number(v):
    n = f"{v:.6f}".rstrip("0").rstrip(".")
    if v != 0 and float(n) == 0:
        raise WeldError("ERR_EXPORT_OPTION", "数值超出输出精度")
    return n


def _joint_fields(values, units):
    fields = [f"J{i} = {v:.6f} {unit}" for i, (v, unit) in enumerate(zip(values, units, strict=True), 1)]
    return [", ".join(fields[i:i+3]) for i in range(0, len(fields), 3)]


def _position(ir, point, mode):
    ref = ir.frame_ref
    fields = [f"UF : {ref.uframe_num}, UT : {ref.utool_num}"]
    if mode == "cartesian":
        turns = ", ".join(str(floor((point.joints_deg[i]+180)/360)) for i in (0, 3, 5))
        fields[0] += f", CONFIG : 'N U T, {turns}'"
        fields.append(", ".join(f"{a} = {v:.6f} mm" for a, v in zip("XYZ", point.tcp_xyz_mm)))
        fields.append(", ".join(f"{a} = {v:.8f} deg" for a, v in zip("WPR", point.tcp_wpr_deg)))
    else:
        fields.extend(_joint_fields(point.joints_deg, ir.joint_units))
    lines = [f"P[{point.index}]{{", "   GP1:"]
    lines.extend("    "+s+("," if i < len(fields)-1 else "") for i, s in enumerate(fields))
    if ir.external_units:
        values = [v for key in ir.external_units for v in point.positioner_joints[key]]
        units = [u for group in ir.external_units.values() for u in group]
        fields = _joint_fields(values, units)
        lines.extend(["   GP2:", "    UF : 0, UT : 0,"])
        lines.extend("    "+s+("," if i < len(fields)-1 else "") for i, s in enumerate(fields))
    return [*lines, "};"]


def _instructions(ir, schedules):
    yield "! WeldStudio sampled simulation"
    yield "! NOT VERIFIED ON CONTROLLER"
    yield "! DO NOT RUN ON REAL EQUIPMENT"
    for warning in draft_lines(ir):
        yield "! "+warning
    yield "! Verify frames and schedules"
    yield f"UFRAME_NUM={ir.frame_ref.uframe_num}"
    yield f"UTOOL_NUM={ir.frame_ref.utool_num}"
    for pt in ir.points:
        if pt.motion_type == "joint":
            yield f"J P[{pt.index}] {pt.speed_pct}% FINE"
        else:
            yield f"L P[{pt.index}] {_number(pt.speed_mm_s)}mm/sec FINE"
        if pt.arc_event == "none":
            continue
        proc = pt.process
        schedule = schedules[proc]
        if pt.arc_event in ("start", "start_end"):
            if pt.pass_index is not None:
                yield f"! Pass {pt.pass_index+1} {identifier(proc.pass_name, 20)}"
                if proc.weave:
                    yield f"! Weave width {_number(proc.weave_width_mm)} mm"
            yield f"! Schedule {schedule}  {_number(proc.voltage_v)}V {_number(proc.current_a)}A"
            yield f"! Travel {_number(proc.speed_mm_s)} mm/sec"
            yield f"! Start {_number(proc.arc_start_s)}s End {_number(proc.arc_end_s)}s"
            yield f"Arc Start[{schedule}]"
            if proc.arc_start_s:
                yield f"WAIT {_number(proc.arc_start_s)}(sec)"
            if proc.weave:
                yield f"Weave Sine[{schedule}]"
        if pt.arc_event in ("end", "start_end"):
            if proc.weave:
                yield "Weave End"
            yield f"Arc End[{schedule}]"
            if proc.arc_end_s:
                yield f"WAIT {_number(proc.arc_end_s)}(sec)"


class FanucLS:
    plugin_id = "fanuc_ls"
    display_name = "FANUC TP ASCII (.ls)"
    file_extension = ".ls"
    is_complete = True

    def process(self, ir, project, *, pose_mode="cartesian", timestamp=None):
        if pose_mode not in ("cartesian", "joint"):
            raise WeldError("ERR_EXPORT_OPTION", "pose_mode 必须为 cartesian 或 joint")
        if ir.dof != 6 or ir.joint_units != ("deg",)*6 or sum(map(len, ir.external_units.values())) > 9:
            raise WeldError("ERR_EXPORT_OPTION", "首发 LS 支持六旋转轴和最多九个 GP2 外轴")
        name = identifier(ir.program_name, 8)
        date = _date(timestamp)
        schedules = {}
        for w in ir.weld_summaries:
            schedules.setdefault(w.process, len(schedules)+1)
        instructions = list(_instructions(ir, schedules))
        group = "1,1,*,*,*" if ir.external_units else "1,*,*,*,*"
        title = "UNSAFE DRAFT" if ir.unsafe else "WeldStudio simulation"
        lines = [
            f"/PROG  {name}", "/ATTR",
            "OWNER       = MNEDITOR;", f'COMMENT     = "{title}";',
            "PROG_SIZE   = 0;", f"CREATE      = {date};", f"MODIFIED    = {date};",
            f"FILE_NAME   = {name};", "VERSION     = 0;",
            f"LINE_COUNT  = {len(instructions)};", "MEMORY_SIZE = 0;", "PROTECT     = READ_WRITE;",
            "TCD:  STACK_SIZE = 0,", "      TASK_PRIORITY = 50,", "      TIME_SLICE = 0,",
            "      BUSY_LAMP_OFF = 0,", "      ABORT_REQUEST = 0,", "      PAUSE_REQUEST = 0;",
            f"DEFAULT_GROUP = {group};", "CONTROL_CODE = 00000000 00000000;",
            "/APPL", "  ARC Welding Equipment : 1,*,*,*,*;", "/MN",
        ]
        for n, instruction in enumerate(instructions, 1):
            pad = "" if instruction.startswith(("J ", "L ")) else "  "
            lines.append(f"{n:4d}:{pad}{instruction} ;")
        lines.append("/POS")
        for point in ir.points:
            lines.extend(_position(ir, point, pose_mode))
        lines.append("/END")
        warnings = ["离散仿真输出，未经实体控制器验证，严禁直接上机。",
                    "按工艺首次出现顺序分配焊接及摆动计划号。电压、电流为注释，需核对控制器计划表与坐标标定。"]
        if pose_mode == "cartesian":
            warnings.append("CONFIG 默认 N U T，圈数按 J1/J4/J6 估计，需按实际机型核验。")
        if ir.external_units:
            warnings.append("外轴按工程变位机与轴顺序映射为 GP2，需核验运动组配置。")
        return result(self, ir, name, lines, warnings, pose_mode=pose_mode,
                      line_count=len(instructions), default_group=group, external_units=ir.external_units,
                      schedules=[dict(number=n, process=p.name) for p, n in schedules.items()])
