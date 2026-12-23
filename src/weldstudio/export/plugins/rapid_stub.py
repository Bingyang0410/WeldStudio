from .common import draft_lines, identifier, result


class RapidStub:
    plugin_id = "abb_rapid"
    display_name = "ABB RAPID (.mod)"
    file_extension = ".mod"
    is_complete = False

    def process(self, ir, project, **options):
        name = identifier(ir.program_name, 32)
        lines = [f"MODULE {name}", "    ! SKELETON / NOT FOR PRODUCTION"]
        lines.extend("    ! "+w for w in draft_lines(ir))
        lines += ["    ! Populate robtarget and jointtarget before review.",
                  "    ! Define tool, work object, speeds, seam and weld data."]
        for pt in ir.points:
            lines += [f"    VAR robtarget p{pt.index};", f"    VAR jointtarget j{pt.index};"]
        lines.append("    PROC main()")
        for pt in ir.points:
            prefix = f"p{pt.index},v100"
            if pt.arc_event in ("start", "start_end"):
                lines.append(f"        ArcLStart {prefix},seam1,weld1,fine,tool1;")
            if pt.arc_event in ("end", "start_end"):
                lines.append(f"        ArcLEnd {prefix},seam1,weld1,fine,tool1;")
            elif pt.arc_event == "none":
                op = "MoveJ" if pt.motion_type == "joint" else "MoveL"
                lines.append(f"        {op} {prefix},fine,tool1;")
        lines.extend(["    ENDPROC", "ENDMODULE"])
        return result(self, ir, name, lines, ["SKELETON / NOT FOR PRODUCTION：RAPID 骨架，位姿、速度和焊接数据待配置。"])
