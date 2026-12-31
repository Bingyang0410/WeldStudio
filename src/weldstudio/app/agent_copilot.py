"""Copilot drawer. Tool proposals are inert until explicitly confirmed on the GUI thread."""
from dataclasses import replace
import os

from PySide6.QtCore import Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QStatusBar, QVBoxLayout, QWidget,
)

from weldstudio.agents.llm import (
    ACTIONS, LLMConfig, OfflineDeterministicDriver, OpenAICompatibleDriver, build_context, context_summary,
    load_llm_config, save_llm_config,
)
from .agent_actions import ActionCard, CommandSession
from .style import icon


LABELS = {
    "open_agent_workspace": "进入拓扑运转视图 ↗", "open_engineering_view": "切回 3D 工程视图 ↗",
    "open_error_guide": "打开报错修正指南 ↗", "open_lineage_matrix": "打开质检放行矩阵 ↗",
    "start_agent_run": "启动智能体工单 ↗", "switch_standard_scene": "切换标准工作站 ↗",
    "open_llm_settings": "配置 Strata 连接 ↗",
}
QUICK = [
    ("查看当前运行状态", "path", "status"), ("一键启动智能体工单", "play", "start_agent_run"),
    ("排查当前报错与干涉", "check", "diagnose"), ("切换标准工作站", "robot", "switch_standard_scene"),
    ("配置 Strata Qwen 连接", "settings", "open_llm_settings"),
]


def _label(text, style="", *, wrap=True):
    label = QLabel()
    label.setTextFormat(Qt.PlainText)
    label.setText(text)
    label.setWordWrap(wrap)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    if style:
        label.setStyleSheet(style)
    return label


class RequestWorker(QThread):
    """A single cancellable request. Neither the parent window nor its project is read in run()."""

    def __init__(self, config, parent, messages=None, context=None):
        super().__init__(parent)
        self.driver = (OfflineDeterministicDriver() if config.mode == "offline" else OpenAICompatibleDriver(config))
        self.messages, self.context = messages, context
        self.result = None
        self.cancelled = False

    def run(self):
        if self.isInterruptionRequested():
            return
        try:
            if self.messages is None:
                self.result = self.driver.test_connection()
            else:
                self.result = self.driver.chat(self.messages, self.context)
        except Exception:
            # Never publish exception text, service bodies or request headers in the GUI/log.
            self.result = None

    def cancel(self):
        self.cancelled = True
        self.requestInterruption()
        if isinstance(self.driver, OpenAICompatibleDriver):
            self.driver.cancel()

    def shutdown(self):
        self.cancel()
        self.quit()
        self.wait()


class LLMSettingsDialog(QDialog):
    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.worker = self.connection = None
        self.setWindowTitle("WeldStudio AI 助手 · 连接设置")
        self.setMinimumWidth(540)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.setModal(True)
        form = QFormLayout(self)
        form.setContentsMargins(22, 18, 22, 18)
        form.setSpacing(13)
        cfg = panel.config
        self.mode = QComboBox()
        self.mode.addItem("离线确定性引擎", "offline")
        self.mode.addItem("OpenAI 兼容 · Strata Qwen", "openai_compatible")
        self.mode.setCurrentIndex(self.mode.findData(cfg.mode))
        form.addRow("问答模式", self.mode)
        self.base = QLineEdit(cfg.base_url)
        form.addRow("Base URL", self.base)
        self.model = QComboBox()
        self.model.setEditable(True)
        self.model.lineEdit().setPlaceholderText("留空自动优选 Qwen")
        self.model.setEditText(cfg.model)
        form.addRow("模型", self.model)
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.Password)
        self.key.setPlaceholderText("可选，仅保存在本机用户配置")
        self.key.setText(cfg.api_key)
        self.base.textChanged.connect(self.endpoint_changed)
        form.addRow("API Key", self.key)
        self.timeout = QDoubleSpinBox()
        self.timeout.setRange(.05, 300.)
        self.timeout.setValue(cfg.timeout_s)
        self.timeout.setSuffix(" s")
        form.addRow("请求超时", self.timeout)
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0., 2.)
        self.temperature.setSingleStep(.1)
        self.temperature.setValue(cfg.temperature)
        form.addRow("Temperature", self.temperature)
        self.test = QPushButton("测试连接并发现模型")
        self.test.clicked.connect(self.discover)
        form.addRow(self.test)
        self.notice = _label("在线模式会向指定地址发送提问与工程统计。远程服务请使用 HTTPS。", "color:#466587;")
        form.addRow(self.notice)
        self.env_hint = _label("环境变量优先于本地配置。环境中的密钥不会写入本地文件。", "color:#815515;")
        self.env_hint.setVisible(any(k.startswith("WELDSTUDIO_LLM_") for k in os.environ))
        form.addRow(self.env_hint)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.save = buttons.button(QDialogButtonBox.Save)
        self.save.setText("保存设置")
        self.save.setObjectName("primary")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.commit)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def endpoint_changed(self):
        self.key.clear()
        self.connection = None
        self.model.clear()
        self.notice.setText("地址已更改，请重新确认模型及访问凭据。")

    def settings(self):
        return LLMConfig(mode=self.mode.currentData(), base_url=self.base.text().strip(),
                         model=self.model.currentText().strip(), api_key=self.key.text(),
                         timeout_s=self.timeout.value(), temperature=self.temperature.value())

    def commit(self):
        try:
            cfg = self.settings()
            if os.getenv("WELDSTUDIO_LLM_API_KEY") and cfg.base_url != self.panel.config.base_url:
                raise ValueError("请先在环境变量中同步修改服务地址和访问凭据")
            save_llm_config(cfg, self.panel.config_path)
            loaded = load_llm_config(self.panel.config_path)
        except (OSError, ValueError):
            self.notice.setText("保存失败。请检查地址、环境变量和本机配置目录权限。")
            return
        self.panel.configure(loaded, self.connection if loaded == cfg else None)
        self.accept()

    def busy(self, enabled):
        for w in (self.mode, self.model, self.base, self.key, self.save, self.timeout, self.temperature, self.test):
            w.setEnabled(not enabled)

    def discover(self):
        if self.worker:
            return
        try:
            cfg = replace(self.settings(), mode="openai_compatible")
        except ValueError:
            self.notice.setText("请填写有效的 HTTP 或 HTTPS 地址及连接参数。")
            return
        self.busy(True)
        self.notice.setText("正在查询可用模型…")
        self.worker = RequestWorker(cfg, self)
        self.worker.finished.connect(self.discovered, Qt.QueuedConnection)
        self.worker.start()

    @Slot()
    def discovered(self):
        worker = self.worker
        if not worker or self.sender() != worker:
            return
        worker.wait()
        self.connection = result = worker.result
        self.worker = None
        worker.deleteLater()
        self.busy(False)
        if result and result.ok:
            self.model.clear()
            self.model.addItems(result.models)
            self.model.setCurrentText(result.model)
            idx = self.mode.findData("openai_compatible")
            if idx >= 0:
                self.mode.setCurrentIndex(idx)
            self.notice.setText(f"已发现模型列表（{len(result.models)} 个，{result.latency_ms:.1f} ms）。"
                                "仅验证模型查询，实际对话尚未验证。点击「保存设置」后才生效。")
        else:
            self.notice.setText((result.error if result else "连接失败")+"。问答将自动回退到离线引擎。")

    def shutdown(self):
        worker, self.worker = self.worker, None
        if worker:
            worker.shutdown()
            worker.deleteLater()

    def done(self, code):
        self.shutdown()
        super().done(code)


class ReplyCard(QWidget):
    def __init__(self, panel, question, reply):
        super().__init__()
        self.reply = reply
        self.buttons = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 6)
        layout.setSpacing(7)
        layout.addWidget(_label("你    "+question, "color:#1959a5;background:#eaf3ff;padding:9px;border-radius:6px;"
                                "font-weight:600;"))
        title = "安全门禁  /  已拦截" if reply.blocked else (
            "Strata Qwen" if reply.model else "离线确定性引擎")
        color = "#b52b43" if reply.blocked else "#007866"
        layout.addWidget(_label("●   "+title, f"color:{color};font-weight:600;"))
        self.content = _label(reply.content, "font-size:14px;color:#243d58;")
        layout.addWidget(self.content)
        self.toggle = QPushButton("▸  思考过程   /   分析依据")
        self.toggle.setStyleSheet("text-align:left;padding:5px 8px;background:#f4f7fb;color:#42648b;")
        self.toggle.setCheckable(True)
        self.analysis = _label(reply.reasoning_content, "background:#f4f7fb;padding:7px;color:#49647d;")
        self.analysis.hide()
        self.toggle.setVisible(bool(reply.reasoning_content))
        self.toggle.toggled.connect(self.expand)
        layout.addWidget(self.toggle)
        layout.addWidget(self.analysis)
        self.action_card = None
        if reply.plan and not reply.blocked:
            self.action_card = ActionCard(panel.session, reply.plan)
            layout.addWidget(self.action_card)
        if reply.actions:
            grid = QGridLayout()
            grid.setSpacing(5)
            for key in reply.actions:
                if key not in ACTIONS or key in self.buttons:
                    continue
                button = QPushButton(LABELS[key])
                button.setStyleSheet("color:#1755a3;font-weight:600;padding:6px 3px;")
                button.clicked.connect(lambda checked=False, k=key: panel.dispatch(k))
                i = len(self.buttons)
                grid.addWidget(button, i//2, i % 2)
                self.buttons[key] = button
            layout.addLayout(grid)

    def expand(self, checked):
        self.analysis.setVisible(checked)
        self.toggle.setText(("▾" if checked else "▸")+"  思考过程   /   分析依据")


class AssistantStatusBar(QStatusBar):
    """QStatusBar paints transient messages over normal widgets, even with a left margin."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setMinimumHeight(35)
        self.units = _label("WeldStudio   /   MVP-3      mm   ·   deg     ", wrap=False)
        self.addPermanentWidget(self.units)

    def paintEvent(self, event):
        if not self.currentMessage():
            return super().paintEvent(event)
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#edf3fa"))
        width = max(0, self.units.x()-124)
        p.setPen(QColor("#45617f"))
        message = p.fontMetrics().elidedText(self.currentMessage(), Qt.ElideRight, width)
        p.drawText(116, 0, width, self.height(), Qt.AlignLeft | Qt.AlignVCenter, message)
        p.end()


class CopilotPanel(QWidget):
    replied = Signal(object)
    operation = Signal(str)

    def __init__(self, window, config_path=None):
        super().__init__(window.agent_workspace)
        self.win, self.config_path = window, config_path
        self.worker = self.dialog = self.last = None
        self.config = LLMConfig()
        self.session = CommandSession(window)
        self.initialized = False
        self.viewport_minimum = None
        self.cards = []
        self.turns = []
        self.session_project = self.session_scope = None
        self.setObjectName("copilot")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setStyleSheet("#copilot{background:white;border-right:1px solid #cedded;}")
        self.setFixedWidth(456)
        self.hide()
        window.agent_workspace.grid.addWidget(self, 2, 0)
        status = window.statusBar()
        self.entry = QPushButton("AI 助手", status)
        self.entry.setGeometry(5, 2, 103, 30)
        self.entry.setCheckable(True)
        self.entry.setIcon(icon("auto", "#a6f2e3"))
        self.entry.setStyleSheet("QPushButton{background:#143b68;color:white;font-weight:bold;border:none;}"
                                 "QPushButton:hover,QPushButton:checked{background:#1466c7;}")
        self.entry.clicked.connect(self.set_open)
        self.entry.show()
        column = QVBoxLayout(self)
        column.setContentsMargins(15, 12, 15, 12)
        column.setSpacing(9)
        row = QHBoxLayout()
        row.addWidget(_label("WeldStudio AI 助手", "font-weight:bold;font-size:18px;color:#143962;"), 1)
        self.settings = QPushButton("连接设置")
        self.settings.setIcon(icon("settings"))
        self.settings.clicked.connect(self.open_settings)
        row.addWidget(self.settings)
        close = QPushButton("×")
        close.setFixedWidth(30)
        close.setAccessibleName("收起助手")
        close.clicked.connect(lambda: self.set_open(False))
        row.addWidget(close)
        column.addLayout(row)
        self.badge = _label("", "font-weight:600;color:#007466;")
        column.addWidget(self.badge)
        self.summary = _label("", "background:#13395d;color:white;padding:11px;font-size:14px;border-radius:7px;")
        column.addWidget(self.summary)
        self.quick = {}
        grid = QGridLayout()
        grid.setSpacing(6)
        for i, (title, glyph, key) in enumerate(QUICK):
            b = QPushButton(title)
            b.setIcon(icon(glyph, "#1b67b9"))
            b.setStyleSheet("text-align:left;padding:8px 7px;")
            b.clicked.connect(lambda checked=False, k=key: self.quick_action(k))
            grid.addWidget(b, i//2, i % 2, 1, 2 if i == 4 else 1)
            self.quick[key] = b
        column.addLayout(grid)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        feed = QWidget()
        feed.setObjectName("panel")
        self.feed = QVBoxLayout(feed)
        self.feed.setContentsMargins(0, 0, 7, 0)
        self.feed.setSpacing(10)
        self.welcome = _label("从上方选择检查项，或询问当前工单、焊缝和 PE 报错。"
                              "也可输入工程指令，核对影响预览后点击确认执行。", "color:#55708f;font-size:14px;padding:12px;")
        self.feed.addWidget(self.welcome)
        self.feed.addStretch()
        self.scroll.setWidget(feed)
        column.addWidget(self.scroll, 1)
        self.hint = _label("离线采样仅供复核，严禁直接上机。", "color:#586f87;font-size:12px;")
        column.addWidget(self.hint)
        compose = QHBoxLayout()
        self.input = QLineEdit()
        self.input.setPlaceholderText("询问工程问题，或输入焊缝与工单指令…")
        self.input.setMaxLength(2000)
        self.input.setClearButtonEnabled(True)
        self.input.returnPressed.connect(self.send)
        compose.addWidget(self.input, 1)
        self.submit = QPushButton("发送")
        self.submit.setObjectName("primary")
        self.submit.clicked.connect(self.send)
        compose.addWidget(self.submit)
        column.addLayout(compose)
        self.timer = QTimer(self)
        self.timer.setInterval(450)
        self.timer.timeout.connect(self.refresh)
        window.agent_workspace.run_finished.connect(self.refresh)

    def set_open(self, opened, *, previous_size=None):
        self.entry.setChecked(opened)
        ws = self.win.agent_workspace
        size = previous_size or self.win.size()
        if not opened:
            self.hide()
            if self.viewport_minimum is not None:
                self.win.viewport.setMinimumHeight(self.viewport_minimum)
                self.viewport_minimum = None
        ws.left.setVisible(ws.active and not opened)
        self.win.left.setVisible(not ws.active and not opened)
        if opened:
            self.setFixedWidth(max(360, min(456, int(size.width()*.28))))
            # Keep the compact timeline and the composer usable on a laptop display.
            if self.viewport_minimum is None:
                self.viewport_minimum = self.win.viewport.minimumHeight()
            compact = size.height() < 820
            self.layout().setSpacing(5 if compact else 9)
            minimum = self.viewport_minimum
            self.win.viewport.setMinimumHeight(min(245, minimum) if compact and ws.active else minimum)
            self.show()
            self.ensure_configured()
            self.refresh()
            self.timer.start()
            self.input.setFocus()
        else:
            self.timer.stop()
        # Dock changes can transiently reserve space for both sidebars. Settle the
        # grid before restoring the normal window size, keeping the same viewport.
        if not self.win.isMaximized() and not self.win.isFullScreen():
            ws.layout().activate()
            self.win.layout().activate()
            self.win.resize(size)

    def ensure_configured(self):
        if not self.initialized:
            try:
                self.configure(load_llm_config(self.config_path))
            except (ValueError, OSError):
                self.configure(LLMConfig())
                self.hint.setText("连接配置无效，已切换到离线模式。")
        return self.config

    def context(self):
        ws, station = self.win.agent_workspace, self.win.station
        run = ws.run
        if ws.linked and station.timeline.solved is not ws.linked_trajectory:
            run = None
        history = ws.history or bool(run and not ws.worker and not ws.linked)
        if history:
            return build_context(None, run, history=True)
        current = station.view.project if ws.worker and ws.preview.visible and station.view else self.win.project
        ctx = build_context(current, run, None if ws.worker else station.dual_solved or station.solved,
                            paused=ws.paused)
        if not ws.worker and not station.is_dual and station.kin:
            from weldstudio.agents.sim_tools import pendant_state, coord_preview
            ctx["pendant_state"] = pendant_state(self.win.teach_pendant.pendant_state())
            if station.solved:
                ctx["coord_preview"] = coord_preview(station.solved)
        panel = ws.review
        if panel.gate:
            ctx.update(review_gate=panel.gate, revision=panel.revision)
            if panel.gate == "weld_review":
                ctx.set_welds(dict(name=r["name"], length_mm=float(r["length_mm"]),
                                   position=r.get("position"), end_wrap=bool(r.get("end_wrap")),
                                   enabled=bool(r.get("enabled", True)), flipped=bool(r.get("flipped")),
                                   work_angle_deg=r.get("work_angle_deg"), travel_angle_deg=r.get("travel_angle_deg"))
                              for r in panel.rows)
                ctx["enabled_count"] = sum(w["enabled"] for w in ctx.local_welds)
            elif panel.gate == "process_review":
                by_name = {r["name"]: r for r in panel.rows}
                for weld in ctx.local_welds:
                    row = by_name.get(weld["name"])
                    if row:
                        weld.update(current_a=row.get("current_a"), voltage_v=row.get("voltage_v"),
                                    speed_mm_s=row.get("travel_speed_mm_s"))
                ctx["process_rows"] = [dict(name=r["name"], current_a=r.get("current_a"), voltage_v=r.get("voltage_v"),
                                            speed_mm_s=r.get("travel_speed_mm_s")) for r in panel.rows[:30]]
        return ctx

    def refresh(self):
        if self.isHidden():
            return
        current = self.context()
        self.summary.setText(context_summary(current))
        ws = self.win.agent_workspace
        busy = bool(ws.worker or self.win.station.busy)
        for key in ("start_agent_run", "switch_standard_scene"):
            self.quick[key].setEnabled(not busy)

    def configure(self, config, connection=None):
        self.config = config
        self.initialized = True
        self.turns.clear()
        if config.mode == "offline":
            self.badge.setText("●   离线确定性引擎    ·    本地就绪")
        else:
            state = ("列表已连接 · 对话待验证" if connection.ok else "未连接") if connection else "待连接"
            self.badge.setText(f"●   Strata Qwen  ·  {config.model or '自动发现'}  ·  {state}")

    def open_settings(self):
        if self.worker:
            self.hint.setText("请先停止本次问答再修改连接设置。")
            return
        if self.dialog is None:
            self.dialog = LLMSettingsDialog(self)
            self.dialog.finished.connect(self._dismiss)
            self.dialog.open()

    def _dismiss(self):
        self.dialog = None

    def quick_action(self, key):
        if key in ("status", "diagnose"):
            self.ask("查看当前运行状态" if key == "status" else "排查当前报错与干涉")
        else:
            self.dispatch(key)

    def dispatch(self, key):
        if not isinstance(key, str) or key not in ACTIONS:
            self.hint.setText("已拦截未授权动作。")
            return
        w, ui = self.win, self.win.agent_workspace
        if (ui.worker or w.station.busy) and key not in ("open_llm_settings", "open_agent_workspace"):
            self.hint.setText("正在规划，请先等待工单完成或安全停止。")
            return
        self.operation.emit(key)
        if key in ("open_agent_workspace", "open_engineering_view", "open_lineage_matrix", "start_agent_run"):
            w.set_agent_mode(key != "open_engineering_view")
            if key == "open_lineage_matrix":
                ui.user_select(ui.run.plan.code("publish") if ui.run else ui.topology.specs[-1].code)
            elif key == "start_agent_run":
                w.guard(ui.new_run)
        elif key == "open_error_guide":
            w.diagnostic_bar.open_error_guide()
        elif key == "switch_standard_scene":
            button = self.quick[key]
            w.std_scene_menu.popup(button.mapToGlobal(button.rect().bottomLeft()))
        elif key == "open_llm_settings":
            self.open_settings()

    def send(self):
        if self.worker:
            self.worker.cancel()
            self.submit.setEnabled(False)
        else:
            self.ask(self.input.text().strip())

    def _conversation_scope(self):
        ws = self.win.agent_workspace
        return (ws.run.run_id if ws.run else None, ws.history, ws.linked, ws.review.gate, ws.review.revision)

    def ask(self, question):
        if not question or self.worker:
            return
        self.session.pending = None
        self.input.clear()
        scope = self._conversation_scope()
        if self.session_project is not self.win.project or self.session_scope != scope:
            self.turns.clear()
            self.session_project, self.session_scope = self.win.project, scope
        if self.config.api_key and self.config.api_key in question:
            self.hint.setText("请勿在对话中粘贴访问凭据。")
            return
        self.refresh()
        self.question = question
        self.asked_context = self.context()
        self.request_project = self.win.project
        self.worker = worker = RequestWorker(self.config, self,
                                             [*self.turns, {"role": "user", "content": question}],
                                             self.asked_context)
        self.input.setEnabled(False)
        self.settings.setEnabled(False)
        self.submit.setText("停止")
        self.hint.setText("正在分析当前工程快照…")
        worker.finished.connect(self.finish, Qt.QueuedConnection)
        worker.start()

    @Slot()
    def finish(self):
        worker = self.worker
        if not worker or self.sender() != worker:
            return
        worker.wait()
        self.worker = None
        self.settings.setEnabled(True)
        self.submit.setEnabled(True)
        self.submit.setText("发送")
        self.input.setEnabled(True)
        answer = worker.result
        worker.deleteLater()
        if worker.cancelled or not answer:
            self.hint.setText("请求已停止或未获得有效回复。")
            self.replied.emit(None)
            return
        if (self.request_project is not self.win.project or self.asked_context != self.context()
                or self.session_scope != self._conversation_scope()):
            self.hint.setText("工程状态已变化，已丢弃旧回复。请重新提问。")
            self.replied.emit(None)
            return
        if answer.fallback_used:
            self.badge.setText("●   离线确定性引擎    ·    已回退")
        elif answer.model:
            self.badge.setText("●   Strata Qwen  ·  "+answer.model+"  ·  已连接")
        self.hint.setText("离线采样仅供复核，严禁直接上机。")
        self.welcome.hide()
        if not answer.blocked and not answer.fallback_used and not answer.plan:
            self.turns = (self.turns+[{"role": "user", "content": self.question},
                                     {"role": "assistant", "content": answer.content}])[-6:]
        self.last = ReplyCard(self, self.question, answer)
        self.cards.append(self.last)
        self.feed.insertWidget(self.feed.count()-1, self.last)
        self.last.show()
        if len(self.cards) > 12:
            self.cards.pop(0).deleteLater()
        QTimer.singleShot(0, self, self.scroll_latest)
        self.replied.emit(answer)

    def scroll_latest(self):
        scroll = self.scroll.verticalScrollBar()
        scroll.setValue(scroll.maximum())

    def shutdown(self):
        self.timer.stop()
        self.session.shutdown()
        if self.dialog:
            self.dialog.shutdown()
        worker, self.worker = self.worker, None
        if worker:
            worker.shutdown()
            worker.deleteLater()
