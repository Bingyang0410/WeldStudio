from .common import draft_lines, identifier, result


class YaskawaStub:
    plugin_id = "yaskawa_inform"
    display_name = "Yaskawa INFORM (.jbi)"
    file_extension = ".jbi"
    is_complete = False

    def process(self, ir, project, **options):
        name = identifier(ir.program_name, 8)
        lines = ["/JOB", f"//NAME {name}", "//POS", f"///NPOS {len(ir.points)},0,0,0,0,0",
                 "///TOOL 1", "///POSTYPE PULSE", "///PULSE"]
        lines.extend(f"C{pt.index-1:05d}=0,0,0,0,0,0" for pt in ir.points)
        lines.extend(["//INST", "///ATTR SC,RW", "///GROUP1 RB1", "NOP",
                      "' SKELETON / NOT FOR PRODUCTION", "' ZERO PULSES ARE PLACEHOLDERS"])
        lines.extend("' "+warning for warning in draft_lines(ir))
        for pt in ir.points:
            target = f"C{pt.index-1:05d}"
            lines.append(f"MOVJ {target} VJ={pt.speed_pct:.2f}" if pt.motion_type == "joint"
                         else f"MOVL {target} V={pt.speed_mm_s:.2f}")
            if pt.arc_event in ("start", "start_end"):
                lines.append("ARCON ASF#(1)")
            if pt.arc_event in ("end", "start_end"):
                lines.append("ARCOF AEF#(1)")
        lines.append("END")
        return result(self, ir, name, lines, ["SKELETON / NOT FOR PRODUCTION：INFORM 骨架，脉冲为零占位。"])
