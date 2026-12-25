"""Browse local process references and bind a reviewed subset of the current seams."""
from pathlib import Path

from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
                               QTableWidget, QTableWidgetItem, QVBoxLayout)

from weldstudio.core.models import WeldError
from weldstudio.welds.process_library import (
    ESTIMATED, NOTICE, POSITIONS, apply_process_matches, export_process_library,
    load_builtin_process_library, load_process_library, measure_project_stock, preview_process_matches,
)
from .properties import button, number


def _caption(text, color="#173859", size=15):
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setStyleSheet(f"font-size:{size}px; font-weight:600; color:{color}")
    return widget


def _line(root, *items):
    row = QHBoxLayout()
    row.setSpacing(10)
    for item in items:
        if item is None:
            row.addStretch()
        else:
            row.addWidget(item)
    root.addLayout(row)


def _table(headers, widths, stretch):
    table = QTableWidget(0, len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setAlternatingRowColors(True)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(38)
    table.horizontalHeader().setFixedHeight(40)
    for col, width in enumerate(widths):
        table.setColumnWidth(col, width)
    table.horizontalHeader().setSectionResizeMode(stretch, QHeaderView.Stretch)
    table.horizontalHeader().setMinimumSectionSize(58)
    table.setStyleSheet("QTableWidget { border:1px solid #cedce9; font-size:14px }"
                        "QHeaderView::section { background:#e9f1fa; color:#224665; font-weight:600 }")
    return table


def _fill(table, index, values):
    for col, value in enumerate(values):
        item = QTableWidgetItem(value)
        item.setTextAlignment(Qt.AlignCenter)
        item.setToolTip(value)
        table.setItem(index, col, item)


def _band(e):
    return f"{e.thickness_min_mm:g} – {e.thickness_max_mm:g} mm"


def _params(e):
    return f"{e.current_a:g} A   ·   {e.voltage_v:g} V   ·   {e.travel_speed_mm_s:g} mm/s"


def _weave(e):
    return f"{e.weave_width_mm:g} mm / {e.weave_frequency_hz:g} Hz" if e.weave_enabled else "关闭"


def _passes(e):
    return f"{len(e.passes)} 道" + ("   ·   "+" / ".join(p.name for p in e.passes) if len(e.passes) <= 3 else "")


class ProcessLibraryDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.win = window
        self.setWindowTitle("船舶工艺库与自动匹配")
        self.resize(1450, 935)
        self.setMinimumSize(970, 670)
        self.setStyleSheet("QDialog {background:#f6f9fd} QDialog QLabel {font-size:14px}")
        self.stock = measure_project_stock(window.project, window.geometry)
        self.omitted = set()
        self.matches = []
        self.applied = None
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 20)
        root.setSpacing(12)
        self.source = _caption("", "#1865ac")
        _line(root, _caption("船舶工艺库与自动匹配", size=23), self.source, None,
              button("导入自定义工艺库…", self.import_file), button("导出工艺库…", self.export_file),
              button("恢复内置工艺库", lambda: self.use_library(load_builtin_process_library(), "内置工艺库")))
        self.position = QComboBox()
        self.position.addItems(["全部", *POSITIONS])
        self.band = QComboBox()
        self.band.setMinimumWidth(150)
        self.keyword = QLineEdit()
        self.keyword.setMinimumWidth(196)
        self.keyword.setPlaceholderText("工艺名、材料、编号")
        self.count = _caption("", "#1865ac")
        _line(root, QLabel("焊位"), self.position, QLabel("板厚"), self.band, self.keyword, self.count, None,
              _caption(NOTICE, "#975200", 14))
        self.library_table = _table(
            ["工艺名称", "板厚分档", "焊位", "焊脚", "焊丝直径", "电流 · 电压 · 焊速", "摆幅 / 频率", "道次模板"],
            [225, 142, 100, 90, 100, 246, 164, 232], 0)
        root.addWidget(self.library_table, 5)
        self.detail = QLabel()
        self.detail.setTextFormat(Qt.PlainText)
        self.detail.setWordWrap(True)
        root.addWidget(self.detail)
        self.only_enabled = QCheckBox("仅显示启用焊缝")
        self.only_enabled.setChecked(True)
        self.default_thickness = number(10., .01, 200., digits=2)
        self.default_thickness.setMinimumWidth(110)
        _line(root, _caption("焊缝匹配预览", size=19), QLabel("未检出板厚默认回退 (mm)"),
              self.default_thickness, self.only_enabled, None, button("全选", lambda: self.select_all(True)),
              button("取消全选", lambda: self.select_all(False)))
        self.preview_table = _table(
            ["应用", "焊缝名", "焊位", "板厚来源与数值", "推荐工艺", "电流 · 电压 · 焊速", "摆动", "道次数", "预计焊时 (s)"],
            [68, 116, 98, 202, 210, 246, 154, 85, 126], 4)
        self.preview_table.verticalHeader().setDefaultSectionSize(39)
        root.addWidget(self.preview_table, 6)
        self.summary = _caption("", "#13568a", 15)
        self.apply_button = button("一键应用匹配", self.apply_checked, "primary")
        _line(root, self.summary, None, button("取消", self.reject), self.apply_button)
        hint = QLabel("两侧母板取较薄值，分档交界取高档。焊位采用当前装夹与已保存的变位机目标角。"
                      "预计焊时包含各道起收弧，不含转场、进退枪与等待。")
        hint.setWordWrap(True)
        root.addWidget(hint)
        self.library_table.currentCellChanged.connect(self.show_detail)
        self.position.currentIndexChanged.connect(self.filter_entries)
        self.band.currentIndexChanged.connect(self.filter_entries)
        self.keyword.textChanged.connect(self.filter_entries)
        self.default_thickness.valueChanged.connect(self.refresh_preview)
        self.only_enabled.toggled.connect(self.refresh_preview)
        self.preview_table.itemChanged.connect(self._check)
        self.use_library(getattr(window, "process_library", None) or load_builtin_process_library(),
                         getattr(window, "process_library_name", "内置工艺库"))

    def use_library(self, library, source):
        self.library = self.win.process_library = library
        self.win.process_library_name = source
        self.source.setText(source if len(source) <= 28 else source[:25]+"…")
        self.source.setToolTip(source)
        with QSignalBlocker(self.band), QSignalBlocker(self.position), QSignalBlocker(self.keyword):
            self.band.clear()
            self.band.addItem("全部")
            self.band.addItems(list(dict.fromkeys(_band(e) for e in library.entries)))
            self.position.setCurrentIndex(0)
            self.keyword.clear()
        self.filter_entries()
        self.refresh_preview()

    def import_file(self, path=None):
        path = path or QFileDialog.getOpenFileName(self, "导入自定义工艺库", "", "JSON (*.json)")[0]
        if path:
            try:
                self.use_library(load_process_library(path), Path(path).name)
            except WeldError as exc:
                QMessageBox.warning(self, "导入失败，已保留原工艺库", str(exc))

    def export_file(self, path=None):
        path = path or QFileDialog.getSaveFileName(self, "导出工艺库", "shipbuilding_wps.json", "JSON (*.json)")[0]
        if path:
            try:
                export_process_library(self.library, path)
                self.win.log(f"已导出工艺库    ·    {path}")
            except WeldError as exc:
                QMessageBox.warning(self, "导出失败", str(exc))

    def filter_entries(self):
        query = self.keyword.text().strip().casefold()
        self.entries = [e for e in self.library.entries
                        if (not self.position.currentIndex() or e.position == self.position.currentText())
                        and (not self.band.currentIndex() or _band(e) == self.band.currentText())
                        and query in " ".join((e.id, e.name, e.material, e.process_type)).casefold()]
        self.count.setText(f"{len(self.entries)} / {len(self.library.entries)} 条")
        table = self.library_table
        with QSignalBlocker(table):
            table.setRowCount(len(self.entries))
            for i, e in enumerate(self.entries):
                _fill(table, i, [e.name, _band(e), e.position, f"{e.leg_size_mm:g} mm",
                                 f"{e.wire_diameter_mm:g} mm", _params(e), _weave(e), _passes(e)])
                table.item(i, 7).setToolTip(" / ".join(p.name for p in e.passes))
            if self.entries:
                table.setCurrentCell(0, 0)
        self.show_detail()

    def show_detail(self):
        i = self.library_table.currentRow()
        if i < 0:
            self.detail.setText("无符合筛选条件的条目。筛选只影响浏览，匹配使用当前完整工艺库。")
            return
        e = self.entries[i]
        self.detail.setText(f"{e.id}    ·    {e.material}    ·    起弧 {e.arc_start_s:g} s    /    "
                            f"收弧 {e.arc_end_s:g} s    ·    {' / '.join(p.name for p in e.passes)}    ·    {e.note}")

    def refresh_preview(self):
        self.matches = preview_process_matches(
            self.win.project, self.win.geometry, self.library, default_thickness_mm=self.default_thickness.value(),
            only_enabled=self.only_enabled.isChecked(), measurements=self.stock)
        table = self.preview_table
        with QSignalBlocker(table):
            table.setRowCount(len(self.matches))
            for i, row in enumerate(self.matches):
                e = row.entry
                values = [e.name, _params(e), _weave(e), str(row.pass_count), f"{row.estimated_time_s:.2f}"] if e else [
                    row.reason, "—", "—", "—", "—"]
                _fill(table, i, ["", row.weld_name, row.position,
                                 f"{row.thickness_source}    {row.thickness_mm:g} mm", *values])
                stock = table.item(i, 3)
                stock.setToolTip(row.estimate.reason)
                stock.setForeground(QColor("#00735e" if row.thickness_source == ESTIMATED else "#a45200"))
                if e:
                    check = table.item(i, 0)
                    check.setCheckState(Qt.Unchecked if row.weld_id in self.omitted else Qt.Checked)
                    table.item(i, 7).setToolTip(" / ".join(p.name for p in e.passes))
        self.update_summary()

    def _check(self, item):
        if item.column() == 0:
            key = self.matches[item.row()].weld_id
            (self.omitted.discard if item.checkState() == Qt.Checked else self.omitted.add)(key)
            self.update_summary()

    def select_all(self, checked):
        for row in self.matches:
            if row.entry:
                (self.omitted.discard if checked else self.omitted.add)(row.weld_id)
        self.refresh_preview()

    def selected_rows(self):
        return [r for r in self.matches if r.entry and r.weld_id not in self.omitted]

    def update_summary(self):
        rows = self.selected_rows()
        measured = sum(r.thickness_source == ESTIMATED for r in rows)
        duration = sum(r.estimated_time_s for r in rows)
        self.summary.setText(f"已选 {len(rows)} / {len(self.matches)} 条    ·    估算板厚 {measured}    /    "
                             f"默认回退 {len(rows)-measured}    ·    预计焊时 {duration:,.2f} s")
        self.apply_button.setEnabled(bool(rows))

    def apply_checked(self):
        rows = self.selected_rows()
        if not rows:
            return
        win = self.win
        try:
            result = apply_process_matches(win.project, self.matches, selected_weld_ids=[r.weld_id for r in rows])
        except WeldError as exc:
            QMessageBox.warning(self, "匹配未应用", str(exc))
            return
        self.applied = result
        win.modified()
        win.station.last_optimization = None
        win.invalidate(refresh_tree=False)
        name = result.bindings[rows[0].weld_id]
        win.select("setting", next(s for s in win.project.settings if s.kind == "weld_process" and s.name == name))
        fallback = sum(r.thickness_source != ESTIMATED for r in rows)
        win.log(f"船舶工艺匹配    ·    已应用 {len(rows)} 条 / {result.total_passes} 道    ·    "
                f"新建 {len(result.created_processes)} 项工艺    ·    默认回退 {fallback} 条    ·    "
                f"预计焊时 {result.estimated_time_s:.2f} s    ·    请按 F8 重新规划")
        win.log(NOTICE)
        self.accept()
