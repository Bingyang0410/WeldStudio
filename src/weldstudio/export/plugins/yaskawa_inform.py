"""INFORM III review jobs. Robot pulses and station engineering units are separate."""
from math import isfinite
from numbers import Real

from weldstudio.core.models import WeldError
from .common import (check_options, draft_lines, dual_header, setup_header, sync_at, external_values, controller_name, number,
                     pass_label, process_numbers, result, schedule_label, timestamp_utc, motion_notes, coordination_enabled)


def _scales(value):
    values = value if isinstance(value, (tuple, list)) else (value,)*6
    try:
        if len(values) == 6 and all(isinstance(v, Real) and not isinstance(v, bool)
                                    and isfinite(v) and v > 0 for v in values):
            return tuple(map(float, values))
    except OverflowError:
        pass
    raise WeldError("ERR_EXPORT_OPTION", "pulses_per_deg 必须为正有限数或 6 个正有限数")


def _pulses(pt, scales):
    values = []
    for deg, ratio in zip(pt.joints_deg, scales, strict=True):
        pulses = deg*ratio
        if not isfinite(pulses) or not -(2**31) <= round(pulses) < 2**31:
            raise WeldError("ERR_EXPORT_OPTION", f"P[{pt.index}] 脉冲超出有符号 32 位范围")
        values.append(str(round(pulses)))
    return ",".join(values)


def _coordinates(values):
    return ",".join(f"{x:.6f}" for x in values)


def _positions(ir, pulse, scales):
    if pulse:
        yield "///POSTYPE PULSE"
        yield "///PULSE"
    else:
        yield "///POSTYPE BASE"
        yield "///RECTAN"
        yield "///RCONF 0,0,0,0,0,0,0,0"
    for pt in ir.points:
        values = _pulses(pt, scales) if pulse else _coordinates((*pt.tcp_xyz_mm, *pt.tcp_wpr_deg))
        yield f"C{pt.index-1:05d}={values}"
    if ir.external_units:
        # Never apply robot pulse ratios to positioners. ST1 is its own position group.
        yield "///POSTYPE BASE"
        yield "///RECTAN"
        for pt in ir.points:
            yield f"EC{pt.index-1:05d}={_coordinates(external_values(ir, pt))}"


def _positive(v):
    text = f"{v:.2f}"
    if float(text) <= 0:
        raise WeldError("ERR_EXPORT_OPTION", "速度或延时低于 INFORM 输出精度")
    return text


def _instructions(ir, schedules):
    for pt in ir.points:
        for row in motion_notes(ir, pt, "YASKAWA"):
            yield "' "+row
        idx = f"{pt.index-1:05d}"
        station = f" +MOVJ EC{idx} VJ={pt.speed_pct:.2f}" if ir.external_units else ""
        if pt.dwell_s:
            yield f"TIMER T={_positive(pt.dwell_s)}"
        elif pt.motion_type == "joint":
            yield f"MOVJ C{idx} VJ={pt.speed_pct:.2f}{station}"
        else:
            yield f"MOVL C{idx} V={_positive(pt.speed_mm_s)}{station}"
        event = sync_at(ir, pt)
        if event:
            if event.role == "signal":
                yield f"' SYNC {event.sync_id} RELEASE ARM-{event.partner_slot}"
                yield "' CONFIGURE PULSE OR ACKNOWLEDGED RESET ON SITE"
                yield f"DOUT OT#({event.signal_num}) ON"
            else:
                yield f"' SYNC {event.sync_id} WAIT ARM-{event.partner_slot} {event.wait_s:.6f}s"
                yield f"WAIT IN#({event.signal_num})=ON"
        if pt.arc_event == "none":
            continue
        proc = pt.process
        k = schedules[proc]
        if pt.arc_event in ("start", "start_end"):
            if pt.pass_index is not None:
                yield "' "+pass_label(pt)
            yield "' "+schedule_label(k, proc)
            if proc.weave:
                yield f"' WEAVE {k}: shape {proc.weave_pattern} width {number(proc.weave_width_mm)} mm freq {number(proc.weave_frequency_hz)} Hz dwell {number(proc.weave_dwell_s)} s"
                yield f"' Weave width {number(proc.weave_width_mm)} mm"
            yield f"ARCON ASF#({k})"
            if proc.arc_start_s:
                yield f"TIMER T={_positive(proc.arc_start_s)}"
            if proc.weave:
                yield f"WVON WEV#({k})"
        if pt.arc_event in ("end", "start_end"):
            if proc.weave:
                yield "WVOF"
            yield f"ARCOF AEF#({k})"
            if proc.arc_end_s:
                yield f"TIMER T={_positive(proc.arc_end_s)}"


class YaskawaInform:
    supports_sampled_weave = True
    plugin_id = "yaskawa_inform"
    display_name = "Yaskawa INFORM (.jbi)"
    file_extension = ".jbi"
    is_complete = True

    def process(self, ir, project, *, pose_mode="cartesian", pulses_per_deg=1000., timestamp=None, **extra):
        check_options(ir, pose_mode, ("cartesian", "pulse"), extra)
        scales = _scales(pulses_per_deg)
        pulse = pose_mode == "pulse"
        name = controller_name(ir, 8)
        count = len(ir.points)
        if count > 100000:
            raise WeldError("ERR_EXPORT_OPTION", "INFORM 点位索引超过 5 位，请拆分程序")
        schedules = process_numbers(ir)
        group = "RB1,ST1" if ir.external_units else "RB1"
        if ir.weave_strategy == "sampled":
            extra_header = ["' SOFTWARE WEAVE - CONTROLLER MOTION, VERIFY FEED"]
        else:
            extra_header = []
        lines = ["/JOB", f"//NAME {name}", *("' "+s for s in (*dual_header(ir), *setup_header(ir))), "//POS",
                 f"///NPOS {count},0,{count if ir.external_units else 0},0,0,0",
                 f"///TOOL {ir.frame_ref.utool_num}", *_positions(ir, pulse, scales),
                 "//INST", f"///DATE {timestamp_utc(timestamp):%Y/%m/%d %H:%M}",
                 "///ATTR SC,RW", f"///GROUP1 {group}", "NOP",
                 *extra_header, "' WeldStudio sampled simulation", "' NOT VERIFIED ON CONTROLLER",
                 "' DO NOT RUN ON REAL EQUIPMENT", *("' "+s for s in draft_lines(ir)),
                 "' Verify TOOL, ASF, AEF and WEV files"]
        if coordination_enabled(ir):
            lines.append("' SOFTWARE COORDINATION - VERIFY ON CONTROLLER")
        warnings = ["仅供离线审查，未经实体控制器验证，严禁直接上机。",
                    "请核对工具与 ASF、AEF、WEV 工艺文件。"]
        if pulse:
            lines += ["' CALIBRATE PULSE RATIOS AND ZEROS FOR ACTUAL ROBOT",
                      "' pulse/deg "+",".join(str(v) for v in scales)]
            warnings.append("脉冲比与轴零点须按实体安川减速比及编码器标定。")
        else:
            lines.append(f"' Verify IR user frame {ir.frame_ref.uframe_num} as BASE and RCONF")
            warnings.append("RECTAN 按导出用户系对应 BASE，RCONF 默认为零，需核验基坐标和构型。")
        if ir.external_units:
            units = ",".join(u for group_units in ir.external_units.values() for u in group_units)
            lines.append(f"' ST1 units in project order: {units}")
            warnings.append("外轴按工程顺序以度或毫米写入 ST1，须核验运动组及同步配置。")
        lines.extend(_instructions(ir, schedules))
        lines.append("END")
        return result(self, ir, name, lines, warnings, pose_mode=pose_mode, group=group,
                      pulses_per_deg=scales if pulse else None, external_units=ir.external_units,
                      schedules=[dict(number=k, process=p.name) for p, k in schedules.items()])
