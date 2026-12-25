"""Original line icons and workspace theme."""
from PySide6.QtGui import QIcon, QPixmap

ARM_COLORS = ("#1763b8", "#0b8272")
UNREACHABLE_COLOR = "#d6760c"


def assignment_badge(result, weld):
    if not weld.enabled:
        return "禁用", "#a7afb7"
    rid = result.assignments.get(weld.id)
    if rid is None:
        return "不可达", UNREACHABLE_COLOR
    slot = result.robot_ids.index(rid)
    manual = "·手动" if weld.robot_id else ""
    return f"A{slot+1}{manual}", ARM_COLORS[slot]


PATHS = {
    "robot": "M3 21H16M5 21V17L12 9 8 6 6 9 11 13M9 5L17 5 20 10 17 13 14 10 16 8 12 8M7 18H14V21",
    "path": "M3 16L8 6 16 18 21 9M2 16H5V19H2ZM7 3H10V6H7ZM15 17H18V20H15Z",
    "stop": "M5 5H19V19H5Z",
    "brand": "M3 4L7 19L12 10L17 19L21 4 M9 4L12 7L15 4",
    "new": "M5 2H14L19 7V22H5Z M14 2V7H19 M8 14H16 M12 10V18",
    "open": "M2 18V5H9L11 7H20V10 M2 19L5 10H22L19 19Z",
    "save": "M4 3H17L21 7V21H3V3Z M8 3V9H16V3 M8 21V14H16V21",
    "cube": "M12 2L22 7V17L12 22L2 17V7Z M2 7L12 12L22 7 M12 12V22",
    "auto": "M3 9V3H9 M15 3H21V9 M21 15V21H15 M9 21H3V15 M6 15L11 10L14 13L18 9",
    "seam": "M3 17H7V21H3Z M17 3H21V7H17Z M7 17L17 7 M8 8H12V12",
    "check": "M12 2L21 6V12Q20 18 12 22Q4 18 3 12V6Z M8 12L11 15L17 9",
    "settings": "M3 6H7 M11 6H21 M3 12H13 M17 12H21 M3 18H6 M10 18H21 M8 4H11V8H8Z M13 10H16V14H13Z M7 16H10V20H7Z",
    "torch": "M16 2L22 8L15 15L9 9Z M11 11L6 16L8 18L13 13 M4 20L2 22 M11 21L13 22 M2 13L3 15",
    "view": "M2 12Q12 -3 22 12Q12 27 2 12Z M9 12A3 3 0 1 0 15 12A3 3 0 1 0 9 12",
    "csv": "M3 4H21V20H3Z M3 10H21 M3 15H21 M10 4V20",
    "play": "M6 3L21 12L6 21Z",
    "flip": "M3 7H21L16 2 M21 17H3L8 22",
    "trash": "M3 6H21 M8 6V3H16V6 M6 6L7 21H17L18 6 M10 10V17 M14 10V17",
    "fit": "M3 9V3H9 M15 3H21V9 M21 15V21H15 M9 21H3V15 M8 8H16V16H8Z",
    "library": "M4 6C4 4.3 7.6 3 12 3S20 4.3 20 6 16.4 9 12 9 4 7.7 4 6ZM4 6V18C4 19.7 7.6 21 12 21S20 19.7 20 18V6 M4 12C4 13.7 7.6 15 12 15S20 13.7 20 12",
}


def icon(key, color="#295986"):
    svg = (f'<svg width="32" height="32" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">'
           f'<path d="{PATHS[key]}" fill="none" stroke="{color}" stroke-width="1.8" '
           'stroke-linejoin="round" stroke-linecap="round"/></svg>')
    pix = QPixmap()
    pix.loadFromData(svg.encode(), "SVG")
    return QIcon(pix)


STYLE = """
QWidget {font: 13px "Microsoft YaHei UI"; color: #243951;}
QMainWindow, QMainWindow::separator { background: #d9e2ed; }
QMainWindow::separator {width: 1px; height: 1px;}
QMenuBar, QMenu { background: #fff; }
QMenuBar::item {padding: 5px 14px;}
QMenuBar::item:selected, QMenu::item:selected {background: #e5efff;}
QToolBar {background: #102641; padding: 7px; spacing: 4px; border: none;}
QToolBar::separator {background: #39506b; width:1px; margin:5px 7px;}
QToolBar QToolButton {font-weight:500; padding:7px; color:white; border-radius:5px;}
QToolBar QToolButton:hover {background: #325473;}
QToolBar QToolButton#run { background:#1169d8; font-weight:600; padding:8px 12px; }
QToolBar QToolButton#run:hover {background:#3284ef;}
#brand {font: bold 20px "Segoe UI"; color:white; padding-right:12px;}
#panel, QTreeWidget, QScrollArea, QTableWidget, QPlainTextEdit {background:white; border:none;}
#section {background:#f4f7fb; padding:10px 14px; font-weight:600; color:#314e6e; border-bottom:1px solid #e0e7ef;}
#hint {color:#55708f; font-size:12px;}
#title {font-size:17px; font-weight:600; color:#183958;}
#label {color:#1b62ae; font-weight:600; padding:6px 0px 2px;}
QTreeView::item {height:32px; border-radius:4px;}
QTreeView::item:selected {background:#dfedff; color:#1156a8;}
QTreeView::item:hover {background:#edf4fc;}
QPushButton {background:#fff; border:1px solid #d3dfeb; border-radius:5px; padding:6px 10px; color:#24446b;}
QPushButton:hover,QPushButton:checked {background:#edf5ff; color:#165eba; border-color:#74a7ec;}
QPushButton#primary {background:#1865cc; color:white; font-weight:600; border:none; padding:8px 12px;}
QPushButton#primary:hover {background:#2779e6;}
QPushButton#danger {color:#bd3148;}
QPushButton:disabled {color:#9caec2; background:#f5f7fa;}
QComboBox, QLineEdit, QDoubleSpinBox {background:#f9fbfd; border:1px solid #d5dfea; border-radius:4px; padding:5px; min-height:18px;}
QComboBox:focus, QLineEdit:focus, QDoubleSpinBox:focus {border-color:#3a80d1;}
QHeaderView::section {background:#f4f7fb; color:#49637e; border:none; padding:5px; text-align:left;}
QTableWidget {gridline-color:#e6ecf4; selection-background-color:#deebfa; selection-color:#15314a; alternate-background-color:#f8fafd;}
QTabWidget::pane {border:none;}
QTabBar::tab {background:#fff; padding:7px 20px; border-bottom:2px solid #edf2f7;}
QTabBar::tab:selected {color:#1365c7; border-color:#1365c7; font-weight:bold;}
QStatusBar {background:#edf3fa; color:#45617f;}
QScrollBar:vertical {width:9px; background: #f7f9fc;}
QScrollBar::handle:vertical {background:#c6d4e3; min-height:20px;}
QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
"""


def badge(text, color, bg):
    from PySide6.QtWidgets import QLabel
    label = QLabel(text)
    label.setStyleSheet(f"color:{color}; background:{bg}; border-radius:4px; padding:4px 8px; font-weight:600;")
    return label
