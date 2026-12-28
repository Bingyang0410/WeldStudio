"""Interactive gate editor. Decisions contain only IDs and validated numeric fields."""
from copy import deepcopy

from PySide6.QtCore import Qt, QSignalBlocker, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QGridLayout, QHeaderView, QHBoxLayout, QLabel, QLineEdit, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from weldstudio.agents.review import ANGLES, LIMITS, validate
from weldstudio.agents.command_edits import similar


class ReviewPanel(QWidget):
    selected = Signal(str)
    changed = Signal(object)
    approved = Signal(object)
    stopped = Signal()
    scope_changed = Signal(object)
    requested = Signal(str)
    closing = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.setAttribute(Qt.WA_StyledBackground)
        self.gate = self.card = None
        self.revision = 0
        col = QVBoxLayout(self)
        col.setContentsMargins(16, 16, 16, 16)
        col.setSpacing(8)
        self.heading = QLabel()
        self.heading.setStyleSheet("font-size:19px;font-weight:bold;color:#143e68")
        col.addWidget(self.heading)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setStyleSheet("color:#526d85;")
        col.addWidget(self.hint)
        self.actions = QWidget()
        grid = QGridLayout(self.actions)
        grid.setContentsMargins(0, 0, 0, 0)

        def action(title, row, column, slot, span=1):
            b = QPushButton(title)
            grid.addWidget(b, row, column, 1, span)
            b.clicked.connect(slot)
            return b

        self.remove_wraps = action("一键剔除端面包角（禁用）", 0, 0, lambda: self.mark(False, lambda r: r["end_wrap"]), 2)
        self.remove_similar = action("一键取消同尺寸同类", 0, 2, self.similar, 2)
        self.select_all = action("全选", 1, 0, lambda: self.mark(True))
        self.select_none = action("全不选", 1, 1, lambda: self.mark(False))
        self.flip = action("翻转所选方向", 1, 2, self.flip_selected, 2)
        self.delete_selected = action("删除所选焊缝", 2, 0, self.delete_selection, 2)
        self.delete_wraps = action("彻底删除全部端面包角", 2, 2, self.delete_end_wraps, 2)
        for button in (self.delete_selected, self.delete_wraps):
            button.setStyleSheet("color:#b33142;background:#fff4f4;border:1px solid #eec6ca;font-weight:600")
        col.addWidget(self.actions)
        self.table = t = QTableWidget()
        t.setAlternatingRowColors(True)
        t.setSelectionBehavior(QAbstractItemView.SelectRows)
        t.setSelectionMode(QAbstractItemView.ExtendedSelection)
        t.verticalHeader().hide()
        t.verticalHeader().setDefaultSectionSize(40)
        t.horizontalHeader().setMinimumSectionSize(32)
        t.setStyleSheet("""
            QTableWidget {border:1px solid #dce6f1; gridline-color:#e1ebf3; font-size:13px;
                alternate-background-color:#f6f9fd; selection-background-color:#cce5ff; selection-color:#09477e;}
            QHeaderView::section {background:#edf3fa; color:#365774; padding:6px 2px; border:0; font-size:12px;}
        """)
        t.itemChanged.connect(self.check)
        t.currentCellChanged.connect(self.row_changed)
        col.addWidget(t, 1)
        self.message = QLabel()
        self.message.setWordWrap(True)
        info = QHBoxLayout()
        self.undo = QPushButton("撤销上一步")
        self.undo.clicked.connect(self.undo_last)
        info.addWidget(self.message, 1)
        info.addWidget(self.undo)
        col.addLayout(info)
        row = QHBoxLayout()
        self.command = QLineEdit()
        self.command.setMaxLength(2000)
        self.parse = QPushButton("发送 / 解析")
        self.parse.clicked.connect(lambda: self.requested.emit(self.command.text().strip()))
        self.command.returnPressed.connect(self.parse.click)
        self.command.textChanged.connect(self.discard_card)
        row.addWidget(self.command, 1)
        row.addWidget(self.parse)
        col.addLayout(row)
        self.preview_box = QVBoxLayout()
        col.addLayout(self.preview_box)
        self.confirm = QPushButton()
        self.confirm.setObjectName("primary")
        self.confirm.setMinimumHeight(44)
        self.confirm.clicked.connect(self.submit)
        col.addWidget(self.confirm)
        self.abort = QPushButton("终止工单")
        self.abort.clicked.connect(self.stopped)
        col.addWidget(self.abort)

    def closeEvent(self, event):
        self.closing.emit()
        super().closeEvent(event)

    def present(self, gate, data):
        self.gate, self.data = gate, data
        self.revision += 1
        self.discard_card()
        self.command.clear()
        self.welding = gate == "weld_review"
        self.command.setPlaceholderText(
            "输入焊缝指令（如：取消12mm焊缝）或直接向智能体提问…" if self.welding
            else "输入工艺调整指令，或直接向智能体提问…")
        self.initial = {r["weld_id"]: r for r in data["welds"]}
        self.history = []
        self.rows = deepcopy(data["welds"])
        self._display()

    def discard_card(self):
        if self.card:
            self.card.hide()
            self.card.deleteLater()
            self.card = None

    def show_plan(self, card):
        self.discard_card()
        self.card = card
        self.preview_box.addWidget(card)

    def delete_selection(self):
        chosen = {it.row() for it in self.table.selectionModel().selectedRows()}
        self.delete_rows(chosen)

    def delete_end_wraps(self):
        self.delete_rows({i for i, row in enumerate(self.rows) if row["end_wrap"] and row["selectable"]})

    def delete_rows(self, indices):
        if not indices or len(indices) == len(self.rows) or any(not self.rows[i]["selectable"] for i in indices):
            self.message.setText("请选择当前工步中的焊缝，并至少保留一条。")
            return
        self.set_rows([row for i, row in enumerate(self.rows) if i not in indices])

    def set_rows(self, rows, *, record=True):
        if self.rows == rows:
            return
        if record:
            self.history.append(self.rows)
            self.history = self.history[-50:]
        self.rows = deepcopy(rows)
        self.revision += 1
        if self.welding:
            self.scope_changed.emit(self.rows)
        self._display()

    def undo_last(self):
        if self.history and self.gate:
            self.set_rows(self.history.pop(), record=False)

    def _display(self):
        weld = self.welding
        self.flipped = {r["weld_id"] for r in self.rows if r.get("flipped")}
        self.actions.setVisible(weld)
        self.setEnabled(True)
        if weld:
            self.heading.setText("焊缝人工确认")
            self.hint.setText("单击焊缝或表格行联动定位，按 Ctrl 可多选翻转。\n同类按焊位、包角属性与长度差不超过 5%（最少 2 mm）匹配。")
            self.confirm.setText("确认焊缝并继续后续工单 ▶")
            labels = ["启用", "焊缝", "焊位", "包角", "长度 mm", "坡口 °", "方向"]
        else:
            self.heading.setText("工艺参数人工确认")
            self.hint.setText("双击修改数值。改动字段对本焊缝各道生效，未改字段保留各道原值。\n"
                              "20–600 A  ·  10–60 V  ·  0.1–50 mm/s。须复核现场 WPS。")
            self.confirm.setText("确认工艺并继续 ▶")
            labels = ["焊缝", "电流 A", "电压 V", "焊速 mm/s"]
        t = self.table
        with QSignalBlocker(t):
            t.clear()
            t.setColumnCount(len(labels))
            t.setRowCount(len(self.rows))
            t.setHorizontalHeaderLabels(labels)
            for i, r in enumerate(self.rows):
                if weld:
                    angle = r["groove_angle_deg"]
                    fields = ["", r["name"], r["position"], "端面包角" if r["end_wrap"] else "—",
                              f"{r['length_mm']:.2f}", "—" if angle is None else f"{angle:.1f}", "原向"]
                else:
                    fields = [r["name"], *(str(r[k]) for k in LIMITS)]
                for j, text in enumerate(fields):
                    item = QTableWidgetItem(text)
                    item.setTextAlignment(Qt.AlignCenter)
                    item.setToolTip(text or r["name"])
                    if weld or j == 0:
                        item.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
                    if weld and j == 0:
                        if r["selectable"]:
                            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                        else:
                            item.setToolTip("不在当前装夹范围或需要重新计算")
                        item.setCheckState(Qt.Checked if r["enabled"] and r["selectable"] else Qt.Unchecked)
                    if weld and j == 3 and r["end_wrap"]:
                        item.setBackground(QColor("#fff1d5"))
                        item.setForeground(QColor("#975700"))
                    t.setItem(i, j, item)
            header = t.horizontalHeader()
            header.setSectionResizeMode(QHeaderView.ResizeToContents)
            header.setSectionResizeMode(1 if weld else 0, QHeaderView.Stretch)
            if self.rows:
                t.setCurrentCell(0, 1)
        self._rendering = True
        try:
            self.check()
        finally:
            self._rendering = False
        self.row_changed(t.currentRow())

    def row_changed(self, i, *_):
        if self.gate and 0 <= i < len(self.rows):
            self.selected.emit(self.rows[i]["weld_id"])

    def pick(self, key):
        for i, r in enumerate(self.rows):
            if r["weld_id"] == key:
                self.table.setCurrentCell(i, 1)
                self.table.scrollToItem(self.table.item(i, 1))
                break

    def mark(self, enabled, predicate=lambda r: True):
        with QSignalBlocker(self.table):
            for i, r in enumerate(self.rows):
                if r["selectable"] and predicate(r):
                    self.table.item(i, 0).setCheckState(Qt.Checked if enabled else Qt.Unchecked)
        self.check()

    def similar(self):
        i = self.table.currentRow()
        if i >= 0:
            ref = self.rows[i]
            self.mark(False, lambda r: similar(r, ref))

    def flip_selected(self):
        for index in self.table.selectionModel().selectedRows():
            if self.table.item(index.row(), 0).checkState() == Qt.Checked:
                self.flipped.symmetric_difference_update({self.rows[index.row()]["weld_id"]})
        self.check()

    def read(self):
        if self.welding:
            ids = [r["weld_id"] for i, r in enumerate(self.rows) if self.table.item(i, 0).checkState() == Qt.Checked]
            self.flipped.intersection_update(ids)
            for i, r in enumerate(self.rows):
                item = self.table.item(i, 6)
                item.setText("翻转" if r["weld_id"] in self.flipped else "原向")
                item.setToolTip(item.text())
            self.changed.emit(set(ids))
            live = {r["weld_id"] for r in self.rows}
            angles = {}
            for r in self.rows:
                key = r["weld_id"]
                change = {k: r[k] for k in ANGLES if r.get(k) != self.initial[key].get(k)}
                if change and key in ids:
                    angles[key] = change
            return dict(enabled_weld_ids=ids, flipped_weld_ids=sorted(self.flipped),
                        deleted_weld_ids=[key for key in self.initial if key not in live], angle_updates=angles)
        updates = {}
        for i, r in enumerate(self.rows):
            for j, key in enumerate(LIMITS, 1):
                try:
                    v = float(self.table.item(i, j).text())
                except ValueError:
                    raise ValueError(r["name"]+" 的工艺参数必须是数值") from None
                if v != self.initial[r["weld_id"]][key]:
                    updates.setdefault(r["weld_id"], {})[key] = v
        return dict(updates=updates)

    def check(self, *_):
        if not self.gate:
            return
        if not self._rendering:
            self.revision += 1
        try:
            with QSignalBlocker(self.table):
                raw = self.read()
            if self.welding:
                enabled = set(raw["enabled_weld_ids"])
                current = [dict(r, enabled=r["weld_id"] in enabled, flipped=r["weld_id"] in self.flipped)
                           for r in self.rows]
            else:
                current = [dict(self.initial[r["weld_id"]], **raw["updates"].get(r["weld_id"], {}))
                           for r in self.rows]
                validate(self.gate, self.data, raw)
            if current != self.rows:
                if not self._rendering:
                    self.history.append(self.rows)
                    self.history = self.history[-50:]
                self.rows = current
            self.undo.setEnabled(bool(self.history))
            self.decision = validate(self.gate, self.data, raw)
            if self.welding:
                n = len(self.decision["enabled_weld_ids"])
                deleted = len(self.initial)-len(self.rows)
                text = f"保留 {n} 条  ·  禁用 {len(self.rows)-n} 条  ·  删除 {deleted} 条  ·  翻转 {len(self.flipped)} 条"
            else:
                text = f"已检查 {len(self.rows)} 条    ·    调整 {len(self.decision['updates'])} 条"
            self.message.setText(text)
            self.message.setStyleSheet("color:#145fbd; font-weight:600")
            self.confirm.setEnabled(True)
        except ValueError as exc:
            self.message.setStyleSheet("color:#b7334a; font-weight:600")
            self.message.setText(str(exc))
            self.confirm.setEnabled(False)

    def submit(self):
        self.check()
        if self.confirm.isEnabled():
            self.approved.emit(dict(gate=self.gate, **self.decision))
