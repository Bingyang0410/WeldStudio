"""Error summary & targeted remediation guide dialog for F8 trajectory planning."""
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from weldstudio.core.models import DUAL_PE_CODES, PE_COLLISION, PE_NOT_CHECKED
from weldstudio.trajectory.diagnostics import ERROR_CATALOG, ERROR_CATALOG_MAP, summarize_plan_errors


class ErrorGuideDialog(QDialog):
    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.w = window
        self.setWindowTitle("规划报错汇总与定向修正指南")
        self.resize(1060, 620)
        self.groups = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        self.header = QLabel()
        self.header.setWordWrap(True)
        self.header.setStyleSheet("font-size:14px;font-weight:600;color:#143250;")
        layout.addWidget(self.header)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)

        # ── Tab 1: Current plan grouped errors ──
        tab_cur = QWidget()
        cur_col = QVBoxLayout(tab_cur)
        cur_col.setContentsMargins(8, 8, 8, 8)
        cur_col.setSpacing(8)
        tip = QLabel("按「报错类型 × 焊缝」自动归类，双击任意一行（或点下方按钮）即可在 3D 视口定格高亮问题帧并选中对应焊缝。")
        tip.setStyleSheet("color:#445c75;")
        cur_col.addWidget(tip)

        self.cur_table = QTableWidget(0, 6)
        self.cur_table.setHorizontalHeaderLabels(["报错类型", "关联焊缝", "异常记录", "级别", "具体现象", "定向修正建议"])
        self.cur_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.cur_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.cur_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.cur_table.verticalHeader().setVisible(False)
        self.cur_table.setWordWrap(True)
        h1 = self.cur_table.horizontalHeader()
        for col, width in ((0, 170), (1, 100), (2, 76), (3, 120), (4, 240)):
            h1.setSectionResizeMode(col, QHeaderView.Interactive)
            self.cur_table.setColumnWidth(col, width)
        h1.setSectionResizeMode(5, QHeaderView.Stretch)
        self.cur_table.cellDoubleClicked.connect(lambda row, _col: self.locate_group(row))
        cur_col.addWidget(self.cur_table, 1)

        cur_bar = QHBoxLayout()
        self.btn_locate = QPushButton("定位到 3D 问题帧")
        self.btn_locate.setObjectName("primary")
        self.btn_locate.clicked.connect(lambda: self.locate_group(self.cur_table.currentRow()))
        cur_bar.addWidget(self.btn_locate)
        cur_bar.addStretch()
        cur_col.addLayout(cur_bar)
        self.tabs.addTab(tab_cur, "本次规划异常汇总")

        # ── Tab 2: All 12 PE_* error codes reference manual ──
        tab_ref = QWidget()
        ref_col = QVBoxLayout(tab_ref)
        ref_col.setContentsMargins(8, 8, 8, 8)
        ref_col.setSpacing(8)
        ref_tip = QLabel("以下列出 WeldStudio 全部 12 类规划/运动学错误码的物理含义与针对性修正方法：")
        ref_tip.setStyleSheet("color:#445c75;")
        ref_col.addWidget(ref_tip)

        self.ref_table = QTableWidget(len(ERROR_CATALOG), 5)
        self.ref_table.setHorizontalHeaderLabels(["错误码", "中文名称", "级别", "产生原因", "针对性修正步骤"])
        self.ref_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.ref_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.ref_table.verticalHeader().setVisible(False)
        self.ref_table.setWordWrap(True)
        h2 = self.ref_table.horizontalHeader()
        for col, width in ((0, 175), (1, 130), (2, 120), (3, 240)):
            h2.setSectionResizeMode(col, QHeaderView.Interactive)
            self.ref_table.setColumnWidth(col, width)
        h2.setSectionResizeMode(4, QHeaderView.Stretch)
        for row, entry in enumerate(ERROR_CATALOG):
            for col, text in enumerate((entry.code, entry.name_zh, entry.severity_zh, entry.cause_zh, entry.fix_zh)):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                if col == 0:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                    item.setForeground(QColor("#b83035" if "严重" in entry.severity_zh else "#995015"))
                self.ref_table.setItem(row, col, item)
        self.ref_table.resizeRowsToContents()
        ref_col.addWidget(self.ref_table, 1)
        self.tabs.addTab(tab_ref, f"全部错误码速查手册（{len(ERROR_CATALOG)} 类）")

        footer = QHBoxLayout()
        footer.addStretch()
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        layout.addLayout(footer)

        self.refresh()

    def refresh(self):
        station = self.w.station
        self.groups = []
        if station.dual_solved is not None:
            ds = station.dual_solved
            buckets = {}
            order = []
            names = {w.id: w.name for w in self.w.project.welds}
            for row_idx, (t, event, target, issue, detail) in enumerate(station.rows):
                if event is None and target != "未分配":
                    continue
                code = event.code if event is not None else PE_NOT_CHECKED
                ids = (issue.weld_id,) if issue else tuple(getattr(event, "weld_ids", {}).values())
                label = " / ".join(names[wid] for wid in ids if wid in names)
                key = (code, target, ids, row_idx if event is None else None)
                if label:
                    target += " · "+label
                entry = ERROR_CATALOG_MAP.get(code)
                if key not in buckets:
                    name_zh = entry.name_zh if entry else code
                    sev = entry.severity_zh if entry else "严重"
                    sample = issue.headline_zh if issue else detail
                    fix = issue.advice_zh if issue else (entry.fix_zh if entry else "调整双臂分配或同步顺序后重算。")
                    buckets[key] = [code, name_zh, sev, target, 1, row_idx, sample, fix]
                    order.append(key)
                else:
                    buckets[key][4] += 1
            self.groups = [tuple(buckets[k]) for k in order]
            self.cur_table.setRowCount(len(self.groups))
            for r, (code, name_zh, sev, target, cnt, _row_idx, sample, fix) in enumerate(self.groups):
                self._fill_row(r, f"{name_zh}\n({code})", target, f"{cnt} 处", sev, sample, fix, code)
            if self.groups:
                self.header.setText(f"双臂规划状态：{ds.status} · 共归类出 {len(self.groups)} 组异常（涉及 {sum(g[4] for g in self.groups)} 条记录）")
            else:
                self.header.setText("双臂规划状态：CLEAR · 当前无任何异常。" if ds.status == "CLEAR"
                                    else f"双臂规划状态：{ds.status} · 未通过完整校验，请复核分配与操作日志。")
                self.tabs.setCurrentIndex(1)
        elif station.solved is not None:
            grouped = summarize_plan_errors(self.w.project, station.solved, station.diagnosis)
            self.groups = [(g.code, g.name_zh, g.severity_zh, g.weld_name, g.count, g.first_row, g.sample_detail_zh, g.fix_zh)
                           for g in grouped]
            self.cur_table.setRowCount(len(self.groups))
            for r, (code, name_zh, sev, wname, cnt, _row_idx, sample, fix) in enumerate(self.groups):
                self._fill_row(r, f"{name_zh}\n({code})", wname, f"{cnt} 条", sev, sample, fix, code)
            if self.groups:
                total = sum(g.count for g in grouped)
                types = len({g.code for g in grouped})
                self.header.setText(
                    f"当前规划状态：{station.solved.status} · 共发现 {types} 类报错 / {len(self.groups)} 组异常（累计 {total} 条记录）"
                )
            else:
                state = station.diagnosis.status if station.diagnosis else station.solved.status
                if station.solved.cancelled:
                    state = "NOT_CHECKED"
                self.header.setText("当前规划状态：CLEAR · 全部站位通过，无异常。" if state == "CLEAR"
                                    else f"当前规划状态：{state} · 未完成校验，请重新规划。")
                self.tabs.setCurrentIndex(1)
        else:
            self.cur_table.setRowCount(0)
            self.header.setText("尚未执行 F8 整机规划 · 可先在右侧标签页查阅全部 12 类报错说明与修正方法。")
            self.tabs.setCurrentIndex(1)

        self.cur_table.resizeRowsToContents()
        if self.groups:
            self.tabs.setCurrentIndex(0)
        self.btn_locate.setEnabled(bool(self.groups))
        if self.groups:
            self.cur_table.selectRow(0)

    def _fill_row(self, row, kind_text, target_text, count_text, sev_text, sample_text, fix_text, code):
        for col, text in enumerate((kind_text, target_text, count_text, sev_text, sample_text, fix_text)):
            item = QTableWidgetItem(text)
            item.setToolTip(text)
            if col == 0:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                item.setForeground(QColor("#cb2442" if code in (PE_COLLISION, *DUAL_PE_CODES) or "严重" in sev_text else "#995015"))
            self.cur_table.setItem(row, col, item)

    def locate_group(self, row):
        if not 0 <= row < len(self.groups):
            return
        table_row = self.groups[row][5]
        self.w.tabs.setCurrentIndex(1)
        if 0 <= table_row < self.w.table.rowCount():
            self.w.table.selectRow(table_row)
            self.w.table.scrollToItem(self.w.table.item(table_row, 0), QAbstractItemView.PositionAtCenter)
        self.w.station.locate(table_row)
        self.accept()
