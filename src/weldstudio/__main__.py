import argparse
import sys

from PySide6.QtWidgets import QApplication
from .app.main_window import MainWindow


def main():
    parser = argparse.ArgumentParser(description="WeldStudio")
    parser.add_argument("--demo", action="store_true", help="加载内置 T 型接头")
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    window = MainWindow()
    window.show()
    if args.demo:
        window.demo()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
