"""Collect arc lengths or joining tolerances before replacing seams."""
from PySide6.QtWidgets import QComboBox, QDialog, QDialogButtonBox, QFormLayout

from .properties import label, number


def edit_weld(win, key):
    weld = win.active()
    dlg = QDialog(win)
    dlg.setWindowTitle(win.actions_by_key[key].text())
    form = QFormLayout(dlg)
    form.addRow(label(f"{weld.name}   /   {weld.length:.3f} mm", "title"))

    def field(title, value, maximum=1e9, suffix=" mm"):
        box = number(value, 0, maximum, suffix, 5)
        form.addRow(title, box)
        return box

    if key == "split":
        split = field("距起点弧长", weld.length/2, weld.length)
    elif key == "trim":
        start, end = field("起点缩短", 0., weld.length), field("终点缩短", 0., weld.length)
    else:
        other = QComboBox()
        for s in win.project.welds:
            if s is not weld:
                other.addItem(f"{s.name}   /   {s.length:.3f} mm", s.id)
        form.addRow("合并对象", other)
        gap, angle = field("最大间距", 5.), field("最大夹角", 35., 180., " °")
        form.addRow(label("自动选向，间隙以直线连接。沿用所选焊缝的工艺。"))
    actions = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    actions.accepted.connect(dlg.accept)
    actions.rejected.connect(dlg.reject)
    form.addRow(actions)
    if dlg.exec():
        if key == "split":
            win.split_selected_weld(split.value())
        elif key == "trim":
            win.trim_selected_weld(start.value(), end.value())
        else:
            win.join_selected_welds(other.currentData(), max_gap_mm=gap.value(), max_angle_deg=angle.value())
