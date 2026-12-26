import argparse
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from .app.main_window import MainWindow


def _self_test():
    from . import EXAMPLES
    from .cad.importer import import_part
    from .core.project_io import load_project
    from .robot.examples import demo_chain
    from .robot.urdf_loader import load_urdf
    from .trajectory.plan import plan_program
    from .welds.detector import detect_fillets
    from .welds.process_library import load_builtin_process_library

    part, geo = import_part(EXAMPLES / "t_joint_assembly.step")
    seams = detect_fillets(geo, part)
    kin = demo_chain()
    lib = load_builtin_process_library()
    if len(seams) != 2 or kin.dof != 6 or len(lib.entries) < 24:
        raise RuntimeError("内置 CAD、机器人或工艺库自检失败")
    project = load_project(EXAMPLES / "demo_mvp2_cell.weldproj")
    model = project.robots[0]
    plan = plan_program(project, model, load_urdf(model, project.assets), project.welds,
                        program=project.programs[0])
    if not plan.frames or plan.cancelled or plan.status != "CLEAR":
        raise RuntimeError(f"内置工作站整机规划自检失败 · {plan.status}")

    app = QApplication(sys.argv[:1])
    window = MainWindow()
    window.setAttribute(Qt.WA_DontShowOnScreen, True)
    window.show()
    app.processEvents()
    window.close()
    return 0


def main():
    parser = argparse.ArgumentParser(description="WeldStudio")
    demos = parser.add_mutually_exclusive_group()
    demos.add_argument("--demo", action="store_true", help="加载内置 T 型接头")
    demos.add_argument("--demo-robot", action="store_true", help="加载六轴机器人工作站")
    demos.add_argument("--self-test", action="store_true", help="运行打包后自检并退出")
    args = parser.parse_args()
    if args.self_test:
        return _self_test()
    app = QApplication(sys.argv[:1])
    window = MainWindow()
    window.show()
    if args.demo_robot:
        window.demo_robot()
    elif args.demo:
        window.demo()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
