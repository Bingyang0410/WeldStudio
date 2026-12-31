"""Sampled KRL review modules. No ArcTech, field bus or controller access."""
from dataclasses import replace
from math import atan2, cos, degrees, hypot, isfinite, sin
import re

import numpy as np
from scipy.spatial.transform import Rotation

from weldstudio.core.models import WeldError
from ..base import ExportResult
from .common import (check_options, controller_name, dual_header, external_values,
                     process_numbers, setup_header, sync_at, motion_notes, coordination_enabled)


_WARNING = "KRL 仅供离线审查，未经实体控制器验证，严禁直接上机。请复核基座、工具、外轴与安全联锁。"
_RESERVED = frozenset("""
AND ANIN ANOUT AXIS BOOL BRAKE C_DIS C_ORI C_PTP C_VEL CASE CAST CHAR CIRC
CONST CONTINUE CONTINUOUS DECL DEF DEFAULT DEFDAT DEFFCT DO E6AXIS E6POS ELSE
END ENDDAT ENDFCT ENDFOR ENDIF ENDLOOP ENDSWITCH ENDWHILE ENUM EXIT EXT EXTFCT
FALSE FOR FRAME GLOBAL GOTO HALT IF IMPORT INT INTERRUPT LIN LOOP NOT OR POS PRIO
PTP PUBLIC PULSE REAL REPEAT RESUME RETURN SEC SIGNAL SPLINE STEP STRUC SWITCH
THEN TO TRIGGER TRUE UNTIL WAIT WHEN WHILE XOR CON PRN AUX NUL
""".split())


def rotation_to_kuka_abc(rotation):
    """Intrinsic Z-Y-X in degrees. At a pole fix A=0 and absorb yaw in C."""
    r = np.asarray(rotation, dtype=float)
    if (r.shape != (3, 3) or not np.isfinite(r).all() or np.linalg.det(r) <= 0
            or np.linalg.norm(r.T @ r - np.eye(3)) > 1e-10):
        raise WeldError("ERR_INVALID_MATRIX", "KRL 姿态必须为正交的 3×3 右手旋转矩阵")
    cb = hypot(r[0, 0], r[1, 0])
    a = atan2(r[1, 0], r[0, 0]) if cb > 1e-13 else 0.
    b = atan2(-r[2, 0], cb)
    # Row 2 of Rz(-A) R contains (0, cos C, -sin C) even near a pole.
    row = cos(a)*r[1] - sin(a)*r[0]
    return degrees(a), degrees(b), degrees(atan2(-row[2], row[1]))


def kuka_abc_to_rotation(a, b, c):
    if not all(map(isfinite, (a, b, c))):
        raise WeldError("ERR_INVALID_MATRIX", "KRL A/B/C 必须是有限角度")
    return Rotation.from_euler("ZYX", [a, b, c], degrees=True).as_matrix()


def _module(ir):
    slot = getattr(ir, "arm_slot", None)
    # KRL identifiers are case-insensitive. Keep the setup and arm suffixes
    # inside the 24-character budget, including after truncation.
    suffix = f"_R{slot}" if slot else ""
    name = controller_name(ir, 24, suffix=suffix)
    if name in _RESERVED or re.fullmatch(r"(?:COM|LPT)[0-9]|WS(?:BASE|TOOL|(?:P|AMP|VOLT|SPEED|START|END|WIDTH|WEAVE)\d+)", name):
        name = "W_"+name[:22]
    return name


def _comment(value):
    return "".join(ch if ch.isprintable() else " " for ch in value).replace(";", "；")


def _real(v):
    if not isfinite(v):
        raise WeldError("ERR_EXPORT_UNSAFE", "KRL 数值非有限")
    text = f"{v:.12f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def _record(keys, values):
    return "{" + ", ".join(f"{k} {_real(v)}" for k, v in zip(keys, values, strict=True)) + "}"


def _pose(matrix):
    m = np.asarray(matrix).reshape(4, 4)
    return (*m[:3, 3], *rotation_to_kuka_abc(m[:3, :3]))


def _header(ir, project):
    yield "; WeldStudio sampled simulation"
    yield "; NOT VERIFIED ON CONTROLLER"
    yield "; DO NOT RUN ON REAL EQUIPMENT"
    if coordination_enabled(ir):
        yield "; SOFTWARE COORDINATION - VERIFY ON CONTROLLER"
    if ir.weave_strategy == "sampled":
        yield "; SOFTWARE WEAVE - CONTROLLER MOTION, VERIFY FEED"
    yield "; Offline process placeholders only. No ArcTech or certified interlocks."
    yield "; XYZ mm / ABC deg Z-Y-X / A1..A6 deg / CP m/s"
    yield "; WORLD = simulation world. Verify ROBROOT, TCP and external kinematics."
    for text in (*setup_header(ir), *dual_header(ir)):
        yield "; "+text
    positions = {p.id: p for p in project.positioners}
    index = 0
    for key, units in ir.external_units.items():
        pos = positions[key]
        for j, (axis, unit) in enumerate(zip(pos.axes, units, strict=True), 1):
            index += 1
            yield "; "+_comment(f"E{index} {pos.name or key} A{j} {pos.kind} {axis.kind} [{unit}]")
    if not index:
        yield "; No external axes"
    if index > 6:
        raise WeldError("ERR_EXPORT_OPTION", "KRL 支持至多六个外轴 E1–E6")


def _schedules(data, schedules):
    for proc, n in schedules.items():
        data.append(f"; Schedule {n} {_comment(proc.name)}")
        for key, value, unit in (("AMP", proc.current_a, "A"), ("VOLT", proc.voltage_v, "V"),
                                 ("SPEED", proc.speed_mm_s, "mm/s"), ("START", proc.arc_start_s, "s"),
                                 ("END", proc.arc_end_s, "s"), ("WIDTH", proc.weave_width_mm, "mm")):
            data.append(f"DECL REAL WS{key}{n}={_real(value)} ; {unit}")
        data.append(f"DECL BOOL WSWEAVE{n}={'TRUE' if proc.weave else 'FALSE'}")
        if proc.weave:
            data.append(f"; WEAVE {n}: shape {_comment(proc.weave_pattern)} width {_real(proc.weave_width_mm)} mm freq {_real(proc.weave_frequency_hz)} Hz dwell {_real(proc.weave_dwell_s)} s")


def _arc(src, point, n):
    p = point.process
    if point.arc_event in ("start", "start_end"):
        name = _comment(p.pass_name or "Single")
        src.append(f"; Schedule {n} / Pass {(point.pass_index or 0)+1} {name}")
        src.append(f"; ARC START placeholder {_real(p.arc_start_s)} s / WSSTART{n}")
        src.append(f"; {_real(p.current_a)} A / {_real(p.voltage_v)} V / {_real(p.speed_mm_s)} mm/s"
                   f" / WEAVE {'ON' if p.weave else 'OFF'} width {_real(p.weave_width_mm)} mm")
    if point.arc_event in ("end", "start_end"):
        src.append(f"; ARC END placeholder {_real(p.arc_end_s)} s / WSEND{n}")


class KukaKRL:
    supports_sampled_weave = True
    plugin_id = "kuka_krl"
    display_name = "KUKA KRL (.src/.dat)"
    file_extension = ".src"
    is_complete = True
    supports_draft = False

    def process(self, ir, project, *, pose_mode="mixed", **extra):
        if (ir.unsafe or ir.source_status != "CLEAR" or ir.code_counts or not ir.points
                or any(p.status != "CLEAR" for p in ir.points)):
            raise WeldError("ERR_EXPORT_UNSAFE", "KRL 只接受全站通过扫描的轨迹")
        check_options(ir, pose_mode, ("mixed",), extra)
        name = _module(ir)
        head = ["&ACCESS RVP", "&REL 1"]
        comments = list(_header(ir, project))
        src = [*head, f"DEF {name}()", *comments, "$BASE = WSBASE", "$TOOL = WSTOOL", "$APO.CDIS = 0.0"]
        data = [*head, f"DEFDAT {name} PUBLIC", *comments]
        for key, m in (("BASE", ir.frame_ref.user_frame_matrix), ("TOOL", ir.frame_ref.flange_tcp)):
            data.append(f"DECL FRAME WS{key}="+_record("XYZABC", _pose(m)))
        schedules = process_numbers(ir)
        _schedules(data, schedules)
        limits = {pos.id: [a.operating_limit for a in pos.axes] for pos in project.positioners}
        percent = speed = None
        for p in ir.points:
            src.extend("; "+row for row in motion_notes(ir, p, "KUKA"))
            pt = f"WSP{p.index}"
            if p.motion_type == "joint" or p.coordination or p.sense_index is not None:
                kind, move = "E6AXIS", "PTP"
                keys = [f"A{i}" for i in range(1, 7)]
                values = p.joints_deg
                if p.speed_pct != percent:
                    percent = p.speed_pct
                    src.extend(f"$VEL_AXIS[{i}] = {percent}" for i in range(1, 7))
            else:
                kind, move = "E6POS", "LIN"
                keys = list("XYZABC")
                values = _pose(p.tcp_matrix)
                if p.speed_mm_s != speed:
                    speed = p.speed_mm_s
                    src.append(f"$VEL.CP = {_real(speed/1000.)}")
            for key, q in p.positioner_joints.items():
                if any(not lo <= v <= hi for v, (lo, hi) in zip(q, limits[key], strict=True)):
                    raise WeldError("ERR_EXPORT_UNSAFE", f"外轴超限 WSP{p.index}")
            axes = external_values(ir, p)
            keys.extend(f"E{i+1}" for i in range(len(axes)))
            data.append(f"DECL {kind} {pt}="+_record(keys, (*values, *axes)))
            src.append(f"WAIT SEC {_real(p.dwell_s)}" if p.dwell_s else f"{move} {pt} ; {p.phase}")
            if p.process and p.arc_event != "none":
                _arc(src, p, schedules[p.process])
            sync = sync_at(ir, p)
            if sync:
                src.append(f"; OFFLINE SYNC {sync.sync_id} {sync.role} partner R{sync.partner_slot}"
                           f" / planned wait {_real(sync.wait_s)} s / unverified I/O")
                # Stop advance processing at the checked release/wait station.
                src.append("WAIT SEC 0")
                if sync.role == "signal":
                    src.append(f"PULSE($OUT[{sync.signal_num}], TRUE, 0.5)")
                elif sync.role == "wait":
                    src.append(f"WAIT FOR $IN[{sync.signal_num}]")
                else:
                    raise WeldError("ERR_EXPORT_UNSAFE", "KRL 同步角色无效")
        src.append("END")
        data.append("ENDDAT")
        warnings = [*ir.warnings, _WARNING]
        if name != ir.program_name:
            warnings.append(f"程序名已规范化为 {name}")
        metadata = dict(program_name=name, point_count=len(ir.points), source_status=ir.source_status,
                        code_counts={}, unsafe=False, external_units=ir.external_units, **ir.setup_info)

        def file(ext, lines):
            text = "\r\n".join(lines)+"\r\n"
            return ExportResult(self.plugin_id, self.display_name, name+ext, text.encode(), text, "utf-8",
                                True, tuple(warnings), metadata.copy())

        return replace(file(".src", src), companions=(file(".dat", data),))
