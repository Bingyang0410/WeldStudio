"""Build the standalone six-axis demo from a read-only copy of the original T joint."""
from weldstudio import EXAMPLES
from weldstudio.core.models import Fixture, Positioner, PositionerAxis
from weldstudio.core.project_io import load_project, save_project
from weldstudio.robot.examples import demo_assets
from weldstudio.trajectory.program import make_program


def translation(x, y, z):
    return (1., 0., 0., x, 0., 1., 0., y, 0., 0., 1., z, 0., 0., 0., 1.)


def build():
    project = load_project(EXAMPLES/"demo_project.weldproj")
    project.name = "六轴工作站 · T 型接头"
    project.welds = project.welds[:1]
    project.welds[0].work_angle_deg = 68.
    robot, assets = demo_assets()
    robot.id = "weld6"
    robot.base_matrix = (0., -1., 0., 0., 1., 0., 0., -520., 0., 0., 1., 0., 0., 0., 0., 1.)
    robot.joint_zeros = (0., -78., 96., 0., 35., -75.)
    project.robots.append(robot)
    project.assets.update(assets)
    project.cell.tcp_matrix = (1., 0., 0., -13.32, 0., -1., 0., 0.,
                               0., 0., -1., 164., 0., 0., 0., 1.)
    project.positioners.append(Positioner("turntable", translation(0., 0., -40.),
                                          axes=[PositionerAxis("revolute")], id="A1"))
    project.fixtures.extend([
        Fixture("回转托座", (project.parts[0].id,), dict(kind="box", size_mm=[125., 90., 28.]),
                translation(0., 0., -26.), id="support"),
        Fixture("固定限位柱", (), dict(kind="cylinder", radius_mm=16., height_mm=240.),
                translation(-10., -212., 80.), id="post"),
    ])
    program = make_program(project, robot, project.welds)
    program.id = "demo"
    for i, seg in enumerate(program.segments):
        seg.id = f"step-{i}"
    project.programs.append(program)
    return project


if __name__ == "__main__":
    dest = EXAMPLES/"demo_mvp2_cell.weldproj"
    cell = build()
    save_project(cell, dest)
    assert load_project(dest) == cell
    print(dest)
