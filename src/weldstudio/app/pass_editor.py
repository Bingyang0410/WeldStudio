"""Process pass table. Commit complete, validated tuples only."""
from dataclasses import fields, replace

from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QHBoxLayout, QHeaderView,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from weldstudio.core.models import PassSpec
from .properties import button, label

EXAMPLE = (PassSpec("Root", speed_mm_s=12.),
           PassSpec("Fill", 1.5, 2., 1., 1., 10., 23., 175., True, 2.5),
           PassSpec("Cap", -1., 4., -1., -1., 8., 24., 180., False))
COLUMNS = ("名称", "横移\nmm", "高度\nmm", "焊工作角\n°", "焊行走角\n°", "焊速\nmm/s",
           "电压\nV", "电流\nA", "摆动", "摆幅\nmm", "摆焊形状", "频率\nHz", "停留\ns", "圆摆半径\nmm")
KEYS = tuple(f.name for f in fields(PassSpec))


class PassEditor(QWidget):
    def __init__(self, window, setting):
        super().__init__()
        self.window, self.setting = window, setting
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(label("多道焊道次配置  /  PassSpec", "label"))
        self.table = table = QTableWidget(0, len(COLUMNS))
        table.setAlternatingRowColors(True)
        table.setHorizontalHeaderLabels(COLUMNS)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.horizontalHeader().setMinimumSectionSize(62)
        table.horizontalHeader().setFixedHeight(48)
        for j, width in ((0, 76), (3, 77), (4, 77), (8, 83)):
            table.horizontalHeader().setSectionResizeMode(j, QHeaderView.Interactive)
            table.setColumnWidth(j, width)
        table.verticalHeader().setDefaultSectionSize(36)
        table.setMinimumHeight(188)
        col.addWidget(table)
        self.message = label("")
        self.message.setWordWrap(True)
        col.addWidget(self.message)
        row = QHBoxLayout()
        for attr, text, fn in (("add", "＋ 新增道次", self.append), ("delete", "删除道次", self.remove),
                               ("up", "上移", lambda: self.move(-1)), ("down", "下移", lambda: self.move(1))):
            b = button(text, fn)
            setattr(self, attr, b)
            row.addWidget(b)
        col.addLayout(row)
        self.example = button("填充 3 道示例   Root / Fill / Cap", lambda: self.commit(EXAMPLE, 0), "primary")
        col.addWidget(self.example)
        table.itemChanged.connect(self.edit)
        table.currentCellChanged.connect(self.update_buttons)
        self.refresh(0)

    def refresh(self, row):
        table = self.table
        with QSignalBlocker(table):
            table.setRowCount(0)
            for i, spec in enumerate(self.setting.passes):
                table.insertRow(i)
                for j, key in enumerate(KEYS):
                    value = getattr(spec, key)
                    if key == "weave":
                        combo = QComboBox()
                        combo.addItems(["继承", "开", "关"])
                        combo.setCurrentIndex((None, True, False).index(value))
                        combo.currentIndexChanged.connect(lambda index, r=i: self.weave(r, index))
                        table.setCellWidget(i, j, combo)
                    elif key == "weave_pattern":
                        combo = QComboBox()
                        combo.addItems(["zigzag", "sinusoid", "circular", "straight"])
                        combo.setCurrentText(str(value or "zigzag"))
                        combo.currentTextChanged.connect(lambda text, r=i: self.pattern(r, text))
                        table.setCellWidget(i, j, combo)
                    else:
                        # Pattern fields are textual while the legacy table
                        # formats numeric values compactly.
                        text = "" if value is None else str(value) if (j == 0 or isinstance(value, str)) else f"{value:.12g}"
                        item = QTableWidgetItem(text)
                        item.setTextAlignment(Qt.AlignCenter)
                        table.setItem(i, j, item)
            if table.rowCount():
                table.setCurrentCell(min(row, table.rowCount()-1), 0)
        self.message.setStyleSheet("")
        self.message.setText("留空焊速、电压或电流可沿用基准值。无道次时采用单道焊。")
        self.update_buttons()

    def update_buttons(self):
        i = self.table.currentRow()
        self.delete.setEnabled(i >= 0)
        self.up.setEnabled(i > 0)
        self.down.setEnabled(0 <= i < self.table.rowCount()-1)

    def commit(self, passes, row):
        try:
            self.window.set_process_passes(self.setting, passes)
        except ValueError as exc:
            self.error(row, exc)
            return
        if self.table.rowCount():
            self.table.setCurrentCell(min(row, self.table.rowCount()-1), 0)

    def error(self, row, exc):
        self.refresh(row)
        self.message.setStyleSheet("color:#bc2439")
        self.message.setText(f"已保留原参数   {exc}")

    def edit(self, item):
        i, j = item.row(), item.column()
        text = item.text().strip()
        try:
            value = text if not j else (None if not text and j in (5, 6, 7) else float(text))
        except ValueError:
            self.error(i, "请输入数值")
            return
        self.change(i, **{KEYS[j]: value})

    def weave(self, row, index):
        if index == 2:
            self.change(row, weave=False, weave_width_mm=0., weave_frequency_hz=1.5,
                        weave_pattern="zigzag", weave_dwell_s=.2, weave_shape_mm=0.)
        elif index == 1:
            self.change(row, weave=True, weave_width_mm=self.setting.passes[row].weave_width_mm or 2.)
        else:
            self.change(row, weave=None)

    def pattern(self, row, value):
        self.change(row, weave_pattern=value)

    def change(self, row, **values):
        specs = list(self.setting.passes)
        specs[row] = replace(specs[row], **values)
        self.commit(specs, row)

    def append(self):
        specs = self.setting.passes
        self.commit((*specs, PassSpec(f"Pass {len(specs)+1}")), len(specs))

    def remove(self):
        i = self.table.currentRow()
        specs = self.setting.passes
        if i >= 0:
            self.commit(specs[:i]+specs[i+1:], i)

    def move(self, delta):
        i = self.table.currentRow()
        j = i+delta
        specs = list(self.setting.passes)
        if i >= 0 and 0 <= j < len(specs):
            specs[i], specs[j] = specs[j], specs[i]
            self.commit(specs, j)
