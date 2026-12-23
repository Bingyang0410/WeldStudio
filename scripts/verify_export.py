"""Solve the original demo from its archive and render six offline review artifacts."""
from pathlib import Path

from weldstudio import EXAMPLES
from weldstudio.core.project_io import load_project
from weldstudio.export import build_ir, export_program
from weldstudio.export.report import export_report
from weldstudio.robot.urdf_loader import load_urdf
from weldstudio.trajectory.plan import plan_program


OUT = Path(__file__).resolve().parents[1]/"outputs"/"mvp3_verification"


def main():
    source = EXAMPLES/"demo_mvp2_cell.weldproj"
    project = load_project(source)
    robot = project.robots[0]
    kin = load_urdf(robot, project.assets)
    solved = plan_program(project, robot, kin, project.welds, program=project.programs[0])
    ir = build_ir(project, solved, program_name="WELD6")
    if len(ir.points) != 42 or ir.source_status != "CLEAR":
        raise RuntimeError("Expected 42 CLEAR samples")
    outputs = {}
    for key, suffix in (("fanuc_ls", "fanuc.ls"), ("abb_rapid", "rapid_stub.mod"),
                        ("yaskawa_inform", "yaskawa_stub.jbi")):
        outputs[suffix] = export_program(key, project, solved, program_name=ir.program_name,
                                         timestamp="2026-12-23T00:00:00")
    for fmt in ("md", "json", "csv"):
        outputs["report."+fmt] = export_report(project, solved, ir, fmt=fmt)
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix, result in outputs.items():
        path = OUT/(source.stem+"_"+suffix)
        path.write_bytes(result.content)
        if path.read_bytes().decode(result.encoding) != result.text:
            raise RuntimeError(path)
        print(path, len(result.content), "bytes", result.metadata)
        for warning in result.warnings:
            print("  ", warning)


if __name__ == "__main__":
    main()
