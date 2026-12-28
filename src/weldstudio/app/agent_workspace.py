"""Embedded workflow console. Keep one VTK widget throughout both modes."""
from copy import deepcopy
from dataclasses import replace
from html import escape
import json

from PySide6.QtCore import Qt, QRect, Signal, Slot, QSignalBlocker
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractButton, QButtonGroup, QDialog,
    QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QScrollArea,
    QSizePolicy, QTextBrowser, QVBoxLayout, QWidget, QProgressBar,
)

from weldstudio.agents import (
    AgentStepResult, FULL_SPECS, SPECS, StepStatus, SubStep, WorkflowOptions, WorkflowPlan, WorkflowRun,
    list_runs, load_run, plan_workflow,
)
from weldstudio.trajectory.dual_plan import DualSolvedTrajectory
from weldstudio.trajectory.program import home_axes
from .agent_charts import AgentCharts, BLUE, INK, RED, SHORT, FULL_SHORT, SOFT, STATUS, TIME, elapsed, font
from weldstudio.agents.store import run_title
from .agent_preview import Preview
from .agent_review import ReviewPanel
from .agent_run_dialog import BRANDS, RunDialog
from .agent_worker import AgentWorker
from .style import icon


ROLES = {"decision": "决策", "control": "控制", "atomic": "原子"}
KINDS = {"dual_gantry_inverted": "双臂倒挂龙门", "dual_floor_opposed": "双臂对置", "fixed": "单臂固定台",
         "positioner": "单臂变位机", "zhongke_v1_large": "中科 1.0 大型地轨", "zhongke_v1": "中科 1.0",
         "linear_track": "单臂地轨", "gantry_inverted": "单臂倒挂龙门"}
RUNS = {"awaiting_review": "待人工确认", "running": "执行中", "completed": "已完成", "cancelled": "已取消", "failed": "异常 · 阻断"}
MODE_STYLE = """
QWidget#switches {background:#e7eef6; border-radius:6px;}
QPushButton {border:none; background:transparent; padding:6px 15px; color:#4d647e; font-weight:600;}
QPushButton:hover {background:#d7e5fa;}
QPushButton:checked {background:#145fbd; color:white;}
"""
HEADER_STYLE = """
QWidget#consoleBar {background:#102944;}
QLabel {color:#d3e6fb; font-size:14px;}
QPushButton {background:#213f60;color:white;border:1px solid #42617e; padding:7px 14px; font-weight:600;}
QPushButton:hover {background:#2f587e;}
QPushButton#primary {background:#156bd6;border-color:#4391ef;}
QPushButton#primary:hover {background:#267eeb;}
QPushButton:disabled {color:#8ea3b9;background:#1a3451;border-color:#324e6c;}
QProgressBar {background:#435e79;border:none;border-radius:3px;}
QProgressBar::chunk {background:#49dcc2;border-radius:3px;}
"""


def switches(titles, callback):
    box = QWidget()
    box.setObjectName("switches")
    box.setStyleSheet(MODE_STYLE)
    row = QHBoxLayout(box)
    row.setContentsMargins(3, 3, 3, 3)
    row.setSpacing(1)
    group = QButtonGroup(box)
    for i, title in enumerate(titles):
        b = QPushButton(title)
        b.setCheckable(True)
        b.setCursor(Qt.PointingHandCursor)
        group.addButton(b, i)
        row.addWidget(b)
    group.button(0).setChecked(True)
    group.idClicked.connect(callback)
    return box, group


class NodeCard(QAbstractButton):
    def __init__(self, spec, parent, full):
        super().__init__(parent)
        self.spec = spec
        self.state, self.ms = "pending", None
        self.setCheckable(True)
        self.short = (FULL_SHORT if full else SHORT)[int(spec.code)]
        self.badge = ({"02": "离线仿真", "05": "离线仿真", "09": "离线经验估算"}.get(spec.code) if full else None)
        self.setText(spec.code+" "+self.short+(" "+self.badge if self.badge else ""))
        self.setAccessibleName(self.text())
        self.setToolTip(spec.name+"\n"+spec.description)
        self.setCursor(Qt.PointingHandCursor)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        hot = self.isChecked()
        w, h = self.width(), self.height()
        p.setBrush(QColor("#eaf3ff" if hot else "#f6fbff" if self.underMouse() else "#ffffff"))
        p.setPen(QPen(QColor(BLUE if hot else "#cbd9e7"), 2 if hot else 1))
        p.drawRoundedRect(QRect(2, 2, w-4, h-4), 8, 8)
        spec = self.spec
        label, color = STATUS[self.state]
        ink = "#6552b6" if spec.role_type == "decision" else BLUE if spec.role_type == "control" else "#08796f"

        def draw(rect, value, size, col, align=Qt.AlignCenter):
            p.setPen(QColor(col))
            p.setFont(font(size, True))
            p.drawText(rect, Qt.AlignVCenter | align, value)

        top = 9 if h < 80 or self.badge else 14
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(ink))
        p.drawRoundedRect(QRect(11, top, 26, 23), 5, 5)
        draw(QRect(11, top, 26, 23), spec.code, 13, "#ffffff")
        draw(QRect(41, top, w-84, 23), self.short, 13 if w < 158 else 14, INK, Qt.AlignLeft)
        if self.badge:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#eee9ff"))
            p.drawRoundedRect(QRect(11, 38, w-22, 21), 4, 4)
            draw(QRect(11, 38, w-22, 21), self.badge, 12, "#6542a0")
        draw(QRect(w-43, top, 34, 23), ROLES[spec.role_type], 12, ink)
        line = h-32 if h < 80 or self.badge else h-40
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(color))
        p.drawEllipse(QRect(13, line+8, 8, 8))
        draw(QRect(26, line, 48, 23), label, 12, color, Qt.AlignLeft)
        draw(QRect(69, line, w-81, 23), elapsed(self.ms) if self.ms is not None else "—", 12, SOFT, Qt.AlignRight)
        p.end()


class Topology(QWidget):
    selected = Signal(str)

    def __init__(self):
        super().__init__()
        self.specs = ()
        self.setFixedHeight(158)
        self.cards = {}
        self.buttons = QButtonGroup(self)
        self.buttons.idClicked.connect(lambda i: self.selected.emit(f"{i:02}"))
        self.set_specs(FULL_SPECS)

    def set_specs(self, specs):
        if self.specs == specs:
            return
        for card in self.cards.values():
            self.buttons.removeButton(card)
            card.hide()
            card.deleteLater()
        self.cards.clear()
        self.specs = specs
        self.full = len(specs) == 12
        self.setMinimumWidth(1848 if self.full else 1540)
        for spec in specs:
            card = NodeCard(spec, self, self.full)
            card.show()
            self.buttons.addButton(card, int(spec.code))
            self.cards[spec.code] = card
        self.arrange()
        self.update()

    def resizeEvent(self, event):
        self.arrange()

    def arrange(self):
        if not self.cards:
            return
        gap, columns, split = (22, 11, 7) if self.full else (36, 8, 5)
        width = (self.width()-32-gap*(columns-1))//columns
        for i, b in enumerate(self.cards.values()):
            col = i if i <= split else i-1
            x = 16+col*(width+gap)
            if i in (split, split+1):
                b.setGeometry(x, 5 if i == split else 83, width, 70)
            else:
                b.setGeometry(x, 29, width, 100)

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#edf3fa"))
        p.setRenderHint(QPainter.Antialiasing)
        boxes = [card.geometry() for card in self.cards.values()]
        p.setPen(QPen(QColor("#819fbd"), 2))
        for i, j in [(int(d), int(s.code)) for s in self.specs for d in s.deps]:
            a, b = boxes[i], boxes[j]
            x, y = a.right(), a.center().y()
            end, ty = b.left()-3, b.center().y()
            mid = (x+end)//2
            if self.full and i == 7 and j == 10:
                # Bypass the thermal card: only the process branch feeds 09.
                level = 14
                p.drawLine(x, y, x+9, y)
                p.drawLine(x+9, y, x+9, level)
                p.drawLine(x+9, level, b.center().x(), level)
                p.drawLine(b.center().x(), level, b.center().x(), b.top())
                for dx in (-4, 4):
                    p.drawLine(b.center().x()+dx, b.top()-5, b.center().x(), b.top())
                continue
            p.drawLine(x, y, mid, y)
            p.drawLine(mid, y, mid, ty)
            p.drawLine(mid, ty, end, ty)
            for dy in (-4, 4):
                p.drawLine(end-5, ty+dy, end, ty)
        p.setPen(QColor(BLUE))
        p.setFont(font(12, True))
        label = boxes[6 if self.full else 4]
        p.drawText(QRect(label.left(), 3, label.width(), 23), Qt.AlignCenter,
                   "并发分支   07 ∥ 08   →" if self.full else "并发分支   05 ∥ 06   →")
        p.end()


def html(value):
    return escape(str(value)).replace("\n", "<br>")


def inspector(step, spec, reviews=()):
    chunks = []

    def heading(text):
        chunks.append(f'<p style="margin:10px 0 4px;color:{BLUE};font-size:14px"><b>{text}</b></p>')

    def line(text, color=INK):
        chunks.append(f'<p style="margin:2px 0;color:{color}">{html(text)}</p>')

    if spec.description.startswith("离线"):
        heading(spec.description)
    if step.substeps:
        heading("子步骤追踪")
        for sub in step.substeps:
            mark, color = {"completed": ("✓", "#007859"), "running": ("⟳", BLUE)}.get(sub.status, ("✗", RED))
            duration = "执行中" if sub.status == "running" else f"{sub.duration_ms:.2f} ms"
            chunks.append(f'<p style="margin:4px 0;color:{color}" title="{html(sub.detail)}">'
                          f'<b>{mark}  {html(sub.title)}</b>　{duration}<br>'
                          f'<span style="color:{SOFT};font-size:12px">{html(sub.tool_name)}</span></p>')
    if step.status == "awaiting_review":
        line("⟳  待人工确认", "#975700")
    if reviews:
        heading("人工审批记录")
        for record in reviews:
            line(record["summary"])
    heading("决策依据与过程")
    for s in step.reasoning_trace or [step.summary or spec.description]:
        if not spec.description.startswith("离线") or s != spec.description:
            line(s)
    for warning in step.warnings:
        line(warning, "#975700")
    if step.error:
        line(step.error, RED)
    heading("引擎调用")
    if not step.tool_calls:
        line("未调用", SOFT)
    for call in step.tool_calls:
        params = "  ".join(f"{k}={v}" for k, v in call["params"].items())
        value = call.get("error", call.get("result", "运行中"))
        result = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        tooltip = html(params+"\n"+result)
        t = elapsed(call["elapsed_ms"]) if "elapsed_ms" in call else "…"
        chunks.append(f'<p style="margin:3px 0" title="{tooltip}"><b>{html(call["function"])}</b>'
                      f'  <span style="color:{SOFT}">{t}</span></p>')
        if params:
            line(params, SOFT)
        if not spec.name.startswith("控制程序") or "error" in call:
            line(result, RED if "error" in call else SOFT)
    heading("输入 → 产出   /   SHA-256")
    line("输入   "+("  ·  ".join(step.inputs) or "—"), SOFT)
    for a in step.outputs:
        name = a.path.split("/")[-1]
        chunks.append(f'<p title="{html(a.path)}<br>{a.sha256}" style="margin:3px 0">{html(name)}'
                      f'   <span style="color:{SOFT}">{a.size_bytes:,} B    {a.sha256[:10]}…</span></p>')
    if not step.outputs:
        line("暂无产出", SOFT)
    heading("耗时构成")
    line("   ·   ".join(name+" "+elapsed(getattr(step.timing, k)) for k, name, _ in TIME), SOFT)
    return "".join(chunks)


class Inspector(QWidget):
    selected = Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("panel")
        self.setAttribute(Qt.WA_StyledBackground)
        column = QVBoxLayout(self)
        column.setContentsMargins(10, 10, 10, 5)
        self.filters, self.group = switches(["全部", "异常与调控", "并发"], self.filter_steps)
        column.addWidget(self.filters)
        self.steps = QListWidget()
        self.steps.setStyleSheet("""
            QListWidget {border:0;outline:0;}
            QListWidget::item {padding:1px 6px; border-radius:4px;height:28px;}
            QListWidget::item:selected {background:#e5f0ff;}
            QListWidget::item:hover {background:#f1f7ff;}
        """)
        self.steps.setMaximumHeight(276)
        self.steps.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.specs = ()
        self.set_specs(FULL_SPECS)
        self.steps.currentRowChanged.connect(lambda n: self.selected.emit(f"{n:02}") if n >= 0 else None)
        column.addWidget(self.steps, 1)
        self.heading = QLabel()
        self.heading.setObjectName("section")
        column.addWidget(self.heading)
        self.detail = QTextBrowser()
        self.detail.setOpenExternalLinks(False)
        self.detail.setOpenLinks(False)
        self.detail.setStyleSheet("border:0; background:white; font-size:13px;")
        column.addWidget(self.detail, 2)
        self.run = None

    def set_specs(self, specs):
        if specs == self.specs:
            return
        self.specs = specs
        self.group.button(0).setChecked(True)
        with QSignalBlocker(self.steps):
            self.steps.clear()
        self.rows = []
        for spec in specs:
            item = QListWidgetItem(self.steps)
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(3, 0, 3, 0)
            short = spec.name.removesuffix("智能体").removesuffix("及管控")
            if len(specs) == 12 and spec.description.startswith("离线"):
                short = FULL_SHORT[int(spec.code)]+("  ·  经验估算" if spec.code == "09" else "  ·  离线仿真")
            name = QLabel(spec.code+"    "+short)
            status = QLabel()
            duration = QLabel()
            duration.setFixedWidth(69)
            duration.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            duration.setStyleSheet(f"color:{SOFT};font-size:12px;")
            layout.addWidget(name, 1)
            layout.addWidget(status)
            layout.addWidget(duration)
            self.rows.append((item, status, duration))
            self.steps.setItemWidget(item, row)

    def filter_steps(self, index):
        visible = 0
        for spec, (item, _, _) in zip(self.specs, self.rows):
            status = self.run.steps[spec.id].status if self.run else "pending"
            show = (index == 0 or (index == 2 and bool(spec.parallel_group)) or
                    (index == 1 and (spec.role_type == "control" or
                                     status in ("failed", "blocked", "warning", "cancelled"))))
            item.setHidden(not show)
            visible += show
        self.steps.setMaximumHeight(visible*30+4)
        if self.steps.currentItem() and self.steps.currentItem().isHidden():
            self.steps.setCurrentRow(next(i for i, r in enumerate(self.rows) if not r[0].isHidden()))

    def update_run(self, run):
        self.run = run
        for spec, (_, status, duration) in zip(self.specs, self.rows):
            step = run.steps[spec.id] if run else None
            label, color = STATUS[step.status if step else "pending"]
            status.setText(label)
            status.setStyleSheet(f"color:{color};font-weight:600;font-size:12px;")
            duration.setText(elapsed(step.timing.total_ms) if step and step.finished_at else "—")
        self.filter_steps(self.group.checkedId())

    def select(self, step):
        index = int(step.code)
        if self.rows[index][0].isHidden():
            with QSignalBlocker(self.steps):
                self.group.button(0).setChecked(True)
                self.filter_steps(0)
        with QSignalBlocker(self.steps):
            self.steps.setCurrentRow(index)
        self.heading.setText(step.code+"    /    "+step.name.removesuffix("智能体"))
        reviews = self.run.reviews if self.run and index == len(self.specs)-1 else ()
        self.detail.setHtml(inspector(step, self.specs[index], reviews))


class AgentWorkspace(QWidget):
    event_received = Signal(object)
    run_finished = Signal(object)

    def __init__(self, window, scene):
        super().__init__(window)
        self.win, self.scene = window, scene
        self.active = self.history = self.paused = self.linked = False
        self.profile = "full_12"
        self.linked_trajectory = None
        self.pending_scope = (0, 0)
        self.worker = self.base_dir = self.run = None
        self.code = "00"
        self.modes, self.mode_group = switches(["专业工程工作台", "智能体协同管控"], window.set_agent_mode)
        window.menuBar().setCornerWidget(self.modes)
        self.grid = grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(2, 1)
        self.header = self.build_header()
        grid.addWidget(self.header, 0, 0, 1, 3)
        self.topology = Topology()
        self.flow = QScrollArea()
        self.flow.setWidgetResizable(True)
        self.flow.setWidget(self.topology)
        self.flow.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.flow.setFixedHeight(158)
        grid.addWidget(self.flow, 1, 0, 1, 3)
        self.topology.selected.connect(self.user_select)
        self.left = Inspector()
        self.left.selected.connect(self.user_select)
        grid.addWidget(self.left, 2, 0)
        grid.addWidget(scene, 2, 1)
        self.charts = AgentCharts()
        self.charts.canvas.weld_selected.connect(self.highlight)
        grid.addWidget(self.charts, 2, 2)
        self.preview = None
        self.review = ReviewPanel()
        self.review.hide()
        self.review.selected.connect(self.select_preview)
        self.review.changed.connect(self.preview_selection)
        self.review.scope_changed.connect(lambda rows: self.preview.review_scope(rows))
        self.review.approved.connect(self.submit_review)
        self.review.stopped.connect(self.cancel)
        grid.addWidget(self.review, 2, 2)
        self.banner = QLabel()
        self.banner.setAlignment(Qt.AlignCenter)
        self.banner.setWordWrap(True)
        self.banner.setStyleSheet("background:#fff0d6;color:#8e4700;padding:10px;font-size:15px;font-weight:bold;")
        scene.layout().insertWidget(0, self.banner)
        self.banner.hide()
        self.badge = QLabel()
        self.badge.setStyleSheet("font-weight:600;color:#1e578c;padding:3px;")
        self.badge.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        window.scene_head.layout().insertWidget(2, self.badge, 1)
        self.console = (self.header, self.flow, self.left, self.charts, self.badge)
        for panel in self.console:
            panel.hide()
        self.diagnostics = window.bottom.widget().layout()
        self.history_return = self.constraints = self.original = None

    def build_header(self):
        header = QWidget()
        header.setObjectName("consoleBar")
        header.setStyleSheet(HEADER_STYLE)
        row = QHBoxLayout(header)
        row.setContentsMargins(15, 11, 15, 11)
        row.setSpacing(10)
        logo = QLabel()
        logo.setPixmap(icon("brand", "#54dfd4").pixmap(32, 32))
        row.addWidget(logo)
        brand = QLabel("WeldStudio")
        brand.setObjectName("brand")
        row.addWidget(brand)
        self.caption = QLabel()
        self.caption.setTextFormat(Qt.PlainText)
        self.caption.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.caption, 1)
        self.progress_label = QLabel()
        row.addWidget(self.progress_label)
        self.progress = QProgressBar()
        self.progress.setFixedSize(100, 7)
        self.progress.setTextVisible(False)
        self.progress.setRange(0, len(SPECS))
        row.addWidget(self.progress)
        row.addSpacing(10)

        def action(title, callback):
            b = QPushButton(title)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda: self.win.guard(callback))
            row.addWidget(b)
            return b

        self.full_new = action("+ 新建工单运行", self.new_run)
        self.full_new.setObjectName("primary")
        self.new = action("核心工单", lambda: self.new_run("core_8"))
        self.next_step = action("执行下一步 ▶", lambda: self.advance(False))
        self.next_step.setObjectName("primary")
        self.continuous = action("切为连续运行", lambda: self.advance(True))
        self.next_step.hide()
        self.continuous.hide()
        self.pause = action("暂停", self.toggle_pause)
        self.stop = action("停止", self.cancel)
        self.records = action("运行记录", self.open_history)
        self.brief = action("任务书", self.open_plan)
        self.pause.setEnabled(False)
        self.stop.setEnabled(False)
        return header

    def resizeEvent(self, event):
        if self.active:
            self.adjust_columns()

    def adjust_columns(self):
        self.left.setFixedWidth(min(405, max(335, int(self.width()*.22))))
        self.review.setFixedWidth(min(550, max(460, int(self.width()*.29))))
        self.charts.setFixedWidth(min(456, max(360, int(self.width()*.244))))
        self.flow.setFixedHeight(158 if self.width() >= self.topology.minimumWidth() else 180)

    def set_active(self, enabled):
        if self.worker and not enabled:
            self.mode_group.button(1).setChecked(True)
            return
        enabled = bool(enabled)
        self.mode_group.button(int(enabled)).setChecked(True)
        if self.active == enabled:
            return
        self.active = enabled
        w = self.win
        w.engineering_tools.setVisible(not enabled)
        for dock in (w.left, w.right, w.bottom):
            dock.setVisible(not enabled)
        for panel in self.console:
            panel.setVisible(enabled)
        w.mouse_hint.setVisible(not enabled)
        w.operation_note.setVisible(not enabled)
        if enabled:
            self.adjust_columns()
            if self.linked and w.station.timeline.solved is not self.linked_trajectory:
                self.project_changed()
            self.scene.layout().addWidget(w.timeline_panel)
            self.grid.setHorizontalSpacing(2)
            self.refresh()
        else:
            self.return_current()
            self.diagnostics.insertWidget(1, w.timeline_panel)
            self.grid.setHorizontalSpacing(0)
        w.timeline_panel.set_compact(enabled)
        w.timeline_panel.setVisible(bool(w.station.kin or w.hecz_preview.part))

    def project_changed(self):
        if self.worker:
            return
        self.history_return, self.history = None, False
        self.run, self.linked, self.code = None, False, "00"
        self.linked_trajectory = None
        if self.active:
            self.refresh()

    def refresh(self):
        run = self.run
        plan = run.plan if run else plan_workflow(self.win.project, profile=self.profile)
        self.topology.set_specs(plan.steps)
        self.left.set_specs(plan.steps)
        self.progress.setMaximum(len(plan.steps))
        self.adjust_columns()
        kind = KINDS.get(plan.workstation_kind, plan.workstation_kind)
        completed = 0
        for key, card in self.topology.cards.items():
            step = run.steps[key] if run else None
            card.state = step.status if step else "pending"
            card.ms = step.timing.total_ms if step and step.finished_at else None
            completed += int(card.ms is not None)
            card.update()
        self.progress.setValue(completed)
        self.progress_label.setText(f"进度  {completed}/{len(plan.steps)}")
        status = ("已暂停" if self.paused else RUNS.get(run.status, "待执行")) if run else "待执行"
        title = ("历史记录   /   " if self.history else "")+((run.title or run.run_id) if run else self.win.project.name)
        if run and run.profile == "full_12":
            parts = run.node("analyze").metrics.get("parts", [])
            if parts:
                title += "    ·    "+parts[0]["name"]+(" 等" if len(parts) > 1 else "")
            info = run.node("identify").metrics
            if "enabled" in info:
                total = info["weld_count"] - info.get("review", {}).get("deleted_count", 0)
                active = info["enabled"]
                if self.review.gate == "weld_review":
                    active, total = self.pending_scope
                title += f"    ·    当前启用 {active}/{total} 条"
        self.caption.setText(f"{title}    ·    {kind}    ·    {status}")
        self.caption.setToolTip(self.caption.text())
        brand = BRANDS.get(plan.target_brand, plan.target_brand)
        stats = run.summary if run else {}
        if self.history or (run and not self.worker and not self.linked):
            tag = "当前工程视口    ·    归档仅供查阅"
        elif run and stats:
            tag = f"{kind}    /    {stats['plan_status']}    ·    {brand}    ·    程序 {stats['program_count']} 份"
        else:
            tag = f"{kind}    /    {brand}    ·    {status}"
        self.badge.setText(tag)
        self.badge.setToolTip(tag)
        self.left.update_run(run)
        self.select_step(self.code)

    def user_select(self, code):
        self.follow = False
        self.select_step(code)

    def select_step(self, code):
        self.code = code
        card = self.topology.cards[code]
        card.setChecked(True)
        self.flow.ensureWidgetVisible(card, 10, 0)
        s = card.spec
        self.left.select(self.run.steps[code] if self.run else AgentStepResult(s.id, s.code, s.name, s.role_type))
        self.charts.present(self.run, code, self.topology.full)

    def highlight(self, wid):
        if not self.history and self.linked:
            self.win._weld_picked(wid)
            self.seek_weld(wid)

    def seek_weld(self, wid):
        timeline = self.win.station.timeline
        solved = timeline.solved
        arms = solved.arm_trajectories.values() if isinstance(solved, DualSolvedTrajectory) else [solved]
        frames = [f for arm in arms if arm for f in arm.frames if f.weld_id == wid and f.phase == "weld"]
        if frames:
            timeline.pause()
            timeline.seek(frames[len(frames)//2].t_s)


    def new_run(self, profile="full_12"):
        dialog = RunDialog(self.win, profile)
        if dialog.exec():
            self.start_run(dialog.submitted, prepared=dialog.prepared)

    def _source(self):
        w, st = self.win, self.win.station
        return w.project, st.axes, st.limits, st.dual_strategy, w.correction, w.correction_weld_ids

    def start_run(self, options=None, *, prepared=None):
        w, st = self.win, self.win.station
        if self.worker or st.busy or st.timer.isActive():
            raise ValueError("请先结束当前规划或工单")
        if w.correction is not None:
            raise ValueError("请先确认并清除临时传感纠偏，避免按错误的工件位置规划。")
        if prepared and not w.confirm():
            return
        if w.hecz_preview.part:
            w.select("cell", None)
        self.preview = Preview(w)
        try:
            if prepared:
                self.preview.install(prepared)
                options = replace(options, dual_strategy=st.dual_strategy)
            return self._start(options)
        except Exception:
            self.preview.restore()
            self.preview = None
            raise

    def _start(self, options):
        w, st = self.win, self.win.station
        if not st.kin:
            raise ValueError("请先选择带机器人的工作站，再运行工单")
        if isinstance(options, dict):
            options = WorkflowOptions(**options)
        options = options or WorkflowOptions(dual_strategy=st.dual_strategy)
        home = home_axes(w.project)
        axes = {k: v for k, v in st.axes.items() if v != home[k]}
        options = replace(options, joint_limits=st.limits or None, positioner_joints=axes or None)
        plan_workflow(w.project, options)
        self.profile = options.profile
        st.timeline.pause()
        self.original = w.project
        self.constraints = deepcopy(self._source()[1:])
        self.worker = worker = AgentWorker(w.project, options=options, base_dir=self.base_dir, parent=self)
        self.paused = self.history = self.linked = False
        self.history_return = self.run = self.linked_trajectory = None
        self.code = "00"
        self.follow = True
        self.left.group.button(0).setChecked(True)
        self.busy(True)
        self.refresh()
        worker.event.connect(self.on_event, Qt.QueuedConnection)
        worker.finished.connect(self.finish, Qt.QueuedConnection)
        worker.start()
        return worker

    def busy(self, state):
        self.new.setEnabled(not state)
        self.full_new.setEnabled(not state)
        self.records.setEnabled(not state)
        self.pause.setEnabled(state)
        self.stop.setEnabled(state)
        self.pause.setText("暂停")
        self.win.menuBar().setEnabled(not state)
        self.win.scene_head.setEnabled(not state)
        self.win.engineering_tools.setEnabled(not state)
        for dock in (self.win.left, self.win.right, self.win.bottom):
            dock.setEnabled(not state)

    def toggle_pause(self):
        if self.worker:
            self.paused = not self.paused
            self.pause.setText("继续" if self.paused else "暂停")
            if self.paused:
                self.worker.pause()
            else:
                self.worker.resume()

    def cancel(self):
        if self.worker:
            self.worker.cancel()
            self.review.setEnabled(False)
            self.next_step.setEnabled(False)
            self.continuous.setEnabled(False)
            self.banner.hide()
            self.stop.setEnabled(False)
            self.pause.setEnabled(False)
            self.win.statusBar().showMessage("正在安全停止，等待当前检查点…")

    def select_preview(self, wid):
        st = self.win.station
        if self.worker and self.preview.visible and st.view:
            st.view.set_active_weld(wid)
            if self.review.gate == "weld_review":
                self.preview.mark()
            else:
                st.view.update_home(st.axes)

    def pick_preview(self, wid):
        if self.review.gate and self.review.isEnabled():
            self.review.pick(wid)

    def preview_selection(self, ids):
        st = self.win.station
        if self.worker and self.preview.visible and st.view:
            self.preview.mark(ids)
            self.pending_scope = len(ids), len(self.review.rows)
            self.refresh()

    def submit_review(self, decision):
        if self.worker:
            try:
                self.worker.submit_review(decision)
                self.review.setEnabled(False)
                return True
            except ValueError as exc:
                self.review.message.setText(str(exc))

    def advance(self, continuous):
        if self.worker:
            self.next_step.setEnabled(False)
            self.continuous.setEnabled(False)
            if continuous:
                self.worker.switch_to_auto()
            else:
                self.worker.step_next()

    def wait_ui(self, event):
        gate = event.get("gate")
        self.pause.setEnabled(False)
        self.paused = False
        self.pause.setText("暂停")
        self.worker.resume()
        self.code = event["agent_id"]
        self.follow = True
        self.run.status = StepStatus.AWAITING_REVIEW
        if not gate:
            for button in (self.next_step, self.continuous):
                button.setEnabled(True)
                button.show()
            text = "单步演示  ·  "+" ∥ ".join(event["wave"])+" 已结束，请检查结果后执行下一步"
        else:
            self.run.steps[self.code] = AgentStepResult.from_dict(event["step_detail"])
            self.charts.hide()
            self.review.show()
            self.review.present(gate, event["payload"])
            text = ("待人工确认：请核对识别焊缝后点击「确认焊缝并继续后续工单」"
                    if gate == "weld_review" else "待人工确认：核对电流、电压与焊速，修改后点击「确认工艺并继续」")
        self.win.statusBar().showMessage(text)
        self.banner.setText(text)
        self.banner.show()

    def clear_wait(self):
        self.review.gate = None
        self.review.discard_card()
        self.review.hide()
        self.charts.setVisible(self.active)
        self.banner.hide()
        self.next_step.hide()
        self.continuous.hide()
        self.pause.setEnabled(bool(self.worker and not self.worker.control.cancelled))

    @Slot(object)
    def on_event(self, event):
        if not self.worker or self.sender() != self.worker:
            return
        kind, key = event["type"], event["agent_id"]
        if kind == "run_started":
            p = WorkflowPlan.from_dict(event["plan"])
            steps = {s.id: AgentStepResult(s.id, s.code, s.name, s.role_type) for s in p.steps}
            self.run = WorkflowRun(p, p.workstation_kind, p.target_brand, p.step_order, steps,
                                   run_id=event["run_id"], status=StepStatus.RUNNING,
                                   title=event["title"], execution_mode=event["execution_mode"])
        elif not self.run or self.run.run_id != event["run_id"]:
            return
        elif kind == "stage_preview":
            if not self.worker.control.cancelled:
                try:
                    self.preview.display(event)
                except Exception as exc:
                    self.win.log(f"预览异常，已停止工单 · {exc}")
                    self.cancel()
        elif kind in ("review_required", "step_waiting"):
            if not self.worker.control.cancelled:
                try:
                    self.wait_ui(event)
                    self.refresh()
                except Exception as exc:
                    self.win.log(f"无法进入人工确认，已停止工单 · {exc}")
                    self.cancel()
        elif kind in ("review_applied", "step_resumed"):
            self.clear_wait()
            self.run.status = StepStatus.RUNNING
            if "review" in event:
                self.run.reviews.append(event["review"])
                self.run.steps[key].status = StepStatus.RUNNING
            self.refresh()
        elif kind == "step_subprogress":
            step = self.run.steps[key]
            sub = SubStep.from_dict(event["substep"])
            index = event["index"]
            step.substeps[index:index+1] = [sub]
            if key == self.code:
                self.left.select(step)
        elif kind == "step_started":
            self.run.steps[key].status = StepStatus.RUNNING
            if self.follow and self.left.group.checkedId() == 0:
                self.code = key
        elif kind in ("step_progress", "step_finished"):
            if event.get("step"):
                self.run.steps[key] = AgentStepResult.from_dict(event["step"])
            if kind == "step_progress":
                self.win.statusBar().showMessage(
                    f"{key}   {self.topology.cards[key].short}     {event['current']} / {event['total']}    {event['message']}")
        if kind in ("run_started", "step_started", "step_finished", "run_paused", "run_resumed"):
            self.refresh()
        elif event.get("step") and self.code == key:
            self.left.select(self.run.steps[key])
        self.event_received.emit(event)

    def apply_result(self, worker):
        w, st = self.win, self.win.station
        snapshot, solved = worker.workspace
        if (self.original is not w.project or self._source() != (worker.source, *self.constraints)
                or st.busy or st.timer.isActive()):
            raise ValueError("运行期间工程或工作站条件改变，保留当前工程，仅供查阅归档")
        dual = isinstance(solved, DualSolvedTrajectory)
        if (solved.cancelled or dual != st.is_dual or not (
                solved.matches_source(snapshot) if dual else solved.matches_source(snapshot, snapshot.robots[0]))):
            raise ValueError("规划快照已失效，禁止回写")
        if solved.status == "CLEAR" and worker.result.status != "completed":
            raise ValueError("导出门禁未通过，不回写可执行轨迹")
        camera, scale = w.viewport.camera_position, w.viewport.camera.parallel_scale
        p = w.project
        # Nodes never replace robot models, axis definitions, assets or cell configuration.
        # Keep the station's live kinematic chains and the project object's identity.
        previous = vars(p).copy()
        old_dirty = w.dirty
        fields = ("parts", "fixtures", "welds", "settings", "programs", "setups", "active_setup_id")
        try:
            w.clear_pick()
            w.invalidate(refresh_tree=False)
            for key in fields:
                setattr(p, key, getattr(snapshot, key))
            if p != snapshot:
                raise ValueError("机器人或工作站模型不一致，拒绝覆盖")
            st.rebuild()
            selected = next((a for a in p.welds if a.enabled), None)
            w.select("weld", selected) if selected else w.select("cell", None)
            st.show_result(solved)
            if solved.status != "CLEAR" and st.rows:
                st.locate(0)
            elif selected:
                self.seek_weld(selected.id)
            w.modified()
            self.linked = True
            self.linked_trajectory = solved
        except Exception:
            vars(p).update(previous)
            w.invalidate(refresh_tree=False)
            st.rebuild()
            w.select("cell", None)
            w.modified(old_dirty)
            raise
        finally:
            w.viewport.camera_position = camera
            w.viewport.camera.parallel_scale = scale
            w.viewport.renderer.ResetCameraClippingRange()
            w.viewport.render()

    @Slot()
    def finish(self):
        worker = self.worker
        if not worker or self.sender() != worker:
            return
        worker.wait()
        self.run = worker.result
        self.clear_wait()
        self.win.viewport.show_paths = self.preview.paths
        self.paused = False
        try:
            if worker.error:
                self.win.log("工单执行失败   "+worker.error)
            elif self.run:
                if worker.workspace:
                    self.apply_result(worker)
                self.win.log(f"{self.run.run_id}    {RUNS[self.run.status]}   /   "
                             f"{BRANDS[self.run.target_brand]}   ·   程序 {self.run.summary['program_count']} 份")
        except Exception as exc:
            self.win.log(f"工单未回写   ·   {exc}")
        finally:
            if not self.linked and self.win.project is self.original:
                try:
                    self.preview.restore()
                except Exception as exc:
                    self.win.log("恢复视口失败 · "+str(exc))
            self.preview = None
            self.worker = self.original = self.constraints = None
            worker.deleteLater()
            self.busy(False)
            self.code = self.run.step_order[-1] if self.run and self.run.status != "cancelled" else "00"
            self.refresh()
            self.run_finished.emit(self.run)

    def shutdown(self):
        worker, self.worker = self.worker, None
        if worker:
            worker.shutdown()
            worker.deleteLater()

    def show_history(self, path):
        if self.worker:
            raise ValueError("运行中不能切换历史工单")
        saved = load_run(path, self.base_dir)
        if not self.history:
            self.history_return = self.run, self.linked, deepcopy(self._source())
        self.run, self.history, self.linked, self.code = saved, True, False, saved.step_order[-1]
        self.refresh()

    def return_current(self):
        if self.history:
            run, linked, source = self.history_return
            self.history = False
            self.history_return = None
            valid = source == self._source() and (not linked or self.win.station.timeline.solved is self.linked_trajectory)
            self.run, self.linked = (run, linked) if valid else (None, False)
            self.code = self.run.step_order[-1] if self.run else "00"
            self.refresh()

    def open_history(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("运行记录")
        dialog.resize(520, 470)
        col = QVBoxLayout(dialog)
        col.addWidget(QLabel("归档只读浏览，视口始终显示当前工程。"))
        runs = QListWidget()
        runs.addItem("返回当前工程")
        paths = list_runs(self.base_dir)
        for path in paths:
            try:
                title = run_title(path, self.base_dir)
            except (OSError, ValueError):
                title = "归档不可读"
            runs.addItem(f"{title} · {path.name}" if title else path.name)
        runs.setCurrentRow(1 if paths and not self.history else 0)
        runs.itemDoubleClicked.connect(dialog.accept)
        col.addWidget(runs)
        ok = QPushButton("打开记录")
        ok.setObjectName("primary")
        ok.clicked.connect(dialog.accept)
        col.addWidget(ok)
        if dialog.exec():
            row = runs.currentRow()
            self.show_history(paths[row-1]) if row > 0 else self.return_current()

    def open_plan(self):
        plan = self.run.plan if self.run else plan_workflow(self.win.project, profile=self.profile)
        dialog = QDialog(self)
        dialog.setWindowTitle("任务书")
        dialog.resize(660, 570)
        col = QVBoxLayout(dialog)
        info = QTextBrowser()
        lines = [f"<h2>{html(KINDS.get(plan.workstation_kind, plan.workstation_kind))}  /  "
                 f"{html(BRANDS.get(plan.target_brand, plan.target_brand))}</h2>"]
        for s in plan.steps:
            link = "  ∥  并发" if s.parallel_group else ""
            lines.append(f"<p><b>{html(s.code)}   {html(s.name)}  ·  {ROLES[s.role_type]}{link}</b><br>"
                         f"前置  {html(' + '.join(s.deps) or '无')}　{html(s.description)}</p>")
        lines.append("<b>安全红线</b><p>须通过整机碰撞、限位、跳变、奇异点和源快照复验。"
                     "未全检或非 CLEAR 禁止导出。仅限离线采样，现场须复核 WPS 与安全联锁，严禁直接上机。</p>")
        info.setHtml("".join(lines))
        col.addWidget(info)
        dialog.exec()
