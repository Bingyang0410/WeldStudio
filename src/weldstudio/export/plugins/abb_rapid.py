"""RAPID offline listing. World -> work object and flange -> tool use the IR convention."""
from math import floor

import numpy as np
from scipy.spatial.transform import Rotation

from weldstudio.core.models import WeldError
from .common import (check_options, draft_lines, dual_header, setup_header, sync_at, external_values, controller_name, number,
                     pass_label, process_numbers, result, schedule_label, timestamp_utc, motion_notes, coordination_enabled)


def _vector(values, digits=9):
    return "["+",".join(f"{v:.{digits}f}" for v in values)+"]"


def _pose(matrix):
    m = np.asarray(matrix).reshape(4, 4)
    q = np.roll(Rotation.from_matrix(m[:3, :3]).as_quat(), 1)
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return f"{_vector(m[:3, 3])},{_vector(q, 12)}"


def _targets(ir, mode):
    for pt in ir.points:
        axes = [f"{v:.9f}" for v in external_values(ir, pt)]
        ext = "["+",".join(axes+["9E9"]*(6-len(axes)))+"]"
        if mode == "joint" or pt.motion_type == "joint":
            yield f"CONST jointtarget j{pt.index} := [{_vector(pt.joints_deg)},{ext}];"
        if mode == "cartesian" or pt.phase == "weld":
            conf = ",".join(str(floor(pt.joints_deg[i]/90)) for i in (0, 3, 5))
            yield f"CONST robtarget p{pt.index} := [{_pose(pt.tcp_matrix)},[{conf},0],{ext}];"


def _schedules(schedules):
    # Arc equipment data varies by installed power source. Use the nine-field
    # welddata arc record with schedule selection. Never infer wire feed from A.
    off = "[0,0,0,0,0,0,0,0,0]"
    for proc, k in schedules.items():
        speed = number(proc.speed_mm_s)
        yield "! "+schedule_label(k, proc)
        yield f"LOCAL CONST speeddata v_weld{k} := [{speed}, 500, 5000, 1000];"
        yield (f"PERS seamdata seam{k} := [0,0,{off},0,0,0,0,{off},0,0,{off},"
               f"0,0,{off},0,0,{off},0];")
        yield f"PERS welddata weld{k} := [{speed},0,[{k},0,0,0,0,0,0,0,0],{off}];"
        if proc.weave:
            width = number(proc.weave_width_mm)
            yield "! weavedata: type, mode, shape, amplitude mm, radius mm, dwell s, Hz, reserved"
            shape_id = {"zigzag": 1, "sinusoid": 2, "circular": 2}.get(proc.weave_pattern, 1)
            yield f"! WEAVE {k}: shape {proc.weave_pattern} width {width} mm freq {number(proc.weave_frequency_hz)} Hz dwell {number(proc.weave_dwell_s)} s"
            # Keep the legacy human-readable marker alongside the structured
            # controller contract so old reports remain searchable.
            yield f"! Weave width {width} mm"
            yield f"PERS weavedata weave{k} := [1,1,{shape_id},{width}, {number(proc.weave_shape_mm)}, {number(proc.weave_dwell_s)}, {number(proc.weave_frequency_hz)},0,0,0,0,0,0,0,0];"


def _delay(seconds):
    text = f"{seconds:.3f}"
    if float(text) <= 0:
        raise WeldError("ERR_EXPORT_OPTION", "起收弧延时低于 RAPID 列表输出精度")
    return text


def _moves(ir, mode, schedules, speeds, tool):
    for pt in ir.points:
        for row in motion_notes(ir, pt, "ABB"):
            yield "! "+row
        if pt.phase != "weld":
            joint = pt.motion_type == "joint" or mode == "joint"
            op = "MoveAbsJ j" if joint else "MoveL p"
            key = "joint" if joint else "linear"
            speed = speeds[key][pt.speed_mm_s]
            yield f"{op}{pt.index}, {speed}, fine, {tool};"
            event = sync_at(ir, pt)
            if event:
                role = "WAIT FOR" if pt.phase == "sync_wait" else "RELEASE"
                yield f"! SYNC {event.sync_id} {role} ARM-{event.partner_slot} (planned wait {event.wait_s:.6f}s)"
                yield f"WaitSyncTask sync{event.sync_id}, sync_tasks;"
            continue
        # ArcL requires a robtarget even when approach and retract use joint targets.
        proc = pt.process
        k = schedules[proc]
        weave = f"\\Weave:=weave{k}" if proc.weave else ""
        args = f"p{pt.index}, v_weld{k}, seam{k}, weld{k}{weave}, fine, {tool};"
        if pt.arc_event in ("start", "start_end"):
            if pt.pass_index is not None:
                yield "! "+pass_label(pt)
            yield "! "+schedule_label(k, proc)
            yield "ArcLStart "+args
            if proc.arc_start_s:
                yield f"! WaitTime {_delay(proc.arc_start_s)}; verify ignition delay in seam data"
        if pt.dwell_s:
            yield f"WaitTime {_delay(pt.dwell_s)};"
        elif pt.arc_event == "none":
            yield "ArcL "+args
        if pt.arc_event in ("end", "start_end"):
            yield "ArcLEnd "+args
            if proc.arc_end_s:
                yield f"WaitTime {_delay(proc.arc_end_s)};"


class AbbRapid:
    supports_sampled_weave = True
    plugin_id = "abb_rapid"
    display_name = "ABB RAPID (.mod)"
    file_extension = ".mod"
    is_complete = True

    def process(self, ir, project, *, pose_mode="cartesian", timestamp=None, **extra):
        check_options(ir, pose_mode, ("cartesian", "joint"), extra)
        if sum(map(len, ir.external_units.values())) > 6:
            raise WeldError("ERR_EXPORT_OPTION", "RAPID extjoint 最多支持 6 个外轴")
        ref = ir.frame_ref
        if not ref.utool_num or not ref.uframe_num:
            raise WeldError("ERR_EXPORT_OPTION", "tool0 和 wobj0 为系统保留数据，请选择 1–99")
        name = controller_name(ir, 32)
        tool, obj = f"tool{ref.utool_num}", f"wobj{ref.uframe_num}"
        schedules = process_numbers(ir)
        lines = [f"MODULE {name}", *("    ! "+s for s in (*dual_header(ir), *setup_header(ir))), "    ! WeldStudio sampled simulation",
                 "    ! NOT VERIFIED ON CONTROLLER - DO NOT RUN ON REAL EQUIPMENT",
                 *("    ! "+s for s in draft_lines(ir)),
                 f"    ! {timestamp_utc(timestamp):%Y-%m-%d %H:%M:%S} UTC",
                 "    ! Estimated configuration. Nominal load 0.001 kg is NOT measured.",
                 "    ! Verify load, arc equipment records, schedules and weave pitch.",
                 f"    PERS tooldata {tool} := [TRUE,[{_pose(ref.flange_tcp)}],"
                 "[0.001,[0,0,0],[1,0,0,0],0,0,0]];",
                 f'    PERS wobjdata {obj} := [FALSE,TRUE,"",[{_pose(ref.user_frame_matrix)}],'
                 "[[0,0,0],[1,0,0,0]]];"]
        if ir.weave_strategy == "sampled":
            lines.insert(1, "    ! SOFTWARE WEAVE - CONTROLLER MOTION, VERIFY FEED")
        if coordination_enabled(ir):
            lines.append("    ! SOFTWARE COORDINATION - VERIFY ON CONTROLLER")
        events = getattr(ir, "sync_by_point", {})
        if events:
            lines.append('    PERS tasks sync_tasks{2} := [["T_ROB1"],["T_ROB2"]];')
            lines.extend(f"    VAR syncident sync{e.sync_id};" for e in events.values())
        speeds = {"joint": {}, "linear": {}}
        for pt in ir.points:
            if pt.phase == "weld":
                continue
            key = "joint" if pose_mode == "joint" else pt.motion_type
            group = speeds[key]
            if pt.speed_mm_s not in group:
                label = "v_"+key+(str(len(group)+1) if group else "")
                group[pt.speed_mm_s] = label
                lines.append(f"    LOCAL CONST speeddata {label} := [{number(pt.speed_mm_s)}, 500, 5000, 1000];")
        lines.extend("    "+line for line in _schedules(schedules))
        lines.extend("    "+line for line in _targets(ir, pose_mode))
        lines.append("    PROC main()")
        lines.extend("        "+line for line in _moves(ir, pose_mode, schedules, speeds, f"{tool}\\WObj:={obj}"))
        lines += ["    ENDPROC", "ENDMODULE"]
        warnings = ["仅供离线审查，未经实体控制器验证，严禁直接上机。",
                    "构型按 J1/J4/J6 象限估算，cfX=0，须按实际 ABB 机型核验。",
                    "工具负载为名义值。需标定负载、外轴、工件系并核对 Arc 记录、计划表、起弧延时与摆动参数。"]
        if pose_mode == "joint":
            warnings.append("非焊段使用 MoveAbsJ，弧焊段保留 ArcL 笛卡尔插补，需另行验证连续路径。")
        return result(self, ir, name, lines, warnings, pose_mode=pose_mode,
                      external_units=ir.external_units,
                      schedules=[dict(number=k, process=p.name) for p, k in schedules.items()])
