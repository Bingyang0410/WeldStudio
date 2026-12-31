"""Main-thread bridge. A proposal has no authority until its own confirm button is clicked."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from weldstudio.agents import WorkflowOptions, plan_workflow
from weldstudio.agents.commands import ActionResult, OfflineCommandParser, blocked, check_instruction
from weldstudio.agents.command_edits import edited_project, project_rows, resolve
from weldstudio.agents.llm import OfflineDeterministicDriver, OpenAICompatibleDriver
from .agent_run_dialog import BRANDS, kr70_available, prepare_scene, presets


class InlineQueryWorker(QThread):
    def __init__(self, config, parent, messages, context):
        super().__init__(parent)
        self.driver = OpenAICompatibleDriver(config)
        self.messages, self.context = messages, context
        self.result = None
        self.cancelled = False

    def run(self):
        if self.isInterruptionRequested():
            return
        try:
            self.result = self.driver.chat(self.messages, self.context)
        except Exception:
            self.result = None

    def cancel(self):
        self.cancelled = True
        self.requestInterruption()
        self.driver.cancel()

    def shutdown(self):
        self.cancel()
        self.quit()
        self.wait()


class InlineReplyCard(QWidget):
    """Compact Q&A reply card shown directly inside the ReviewPanel."""

    def __init__(self, question, reply, *, on_open_copilot=None, on_close=None):
        super().__init__()
        self.reply = reply
        self.setObjectName("inlineReplyCard")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setStyleSheet("#inlineReplyCard{border:1px solid #bdd5ed;background:#f4f9ff;border-radius:7px}")
        col = QVBoxLayout(self)
        col.setContentsMargins(10, 8, 10, 8)
        col.setSpacing(6)
        top = QHBoxLayout()
        top.addWidget(QLabel("智能体回复"), 1)
        if reply.blocked:
            tag, color, bg = ("已拦截", "#ac2940", "#ffdfe5")
        elif reply.model:
            tag, color, bg = ("Strata Qwen", "#04705c", "#d7f6e9")
        else:
            tag, color, bg = ("离线引擎", "#164c77", "#dceafa")
        badge = QLabel(tag)
        badge.setStyleSheet(f"color:{color};background:{bg};border-radius:5px;padding:3px 10px;font-weight:bold")
        top.addWidget(badge)
        col.addLayout(top)
        body_label = QLabel()
        body_label.setTextFormat(Qt.PlainText)
        body_label.setWordWrap(True)
        body_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        body_label.setStyleSheet("font-size:13px;color:#1b3652")
        body_label.setText(reply.content)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea{background:transparent;border:none;}")
        scroll.setWidget(body_label)
        scroll.setFixedHeight(min(156, max(48, body_label.heightForWidth(380)+12)))
        col.addWidget(scroll)
        if reply.reasoning_content:
            toggle = QPushButton("▸  查看思考过程 / 分析依据")
            toggle.setCheckable(True)
            toggle.setStyleSheet("text-align:left;padding:4px 6px;background:#eaf2fb;color:#3d5e80;font-size:12px")
            detail = QLabel()
            detail.setTextFormat(Qt.PlainText)
            detail.setWordWrap(True)
            detail.setStyleSheet("font-size:12px;color:#4a6580;background:#eef4fb;padding:6px;border-radius:4px")
            detail.setText(reply.reasoning_content)
            detail.hide()
            toggle.toggled.connect(lambda checked: (detail.setVisible(checked),
                                                    toggle.setText(("▾" if checked else "▸")+"  查看思考过程 / 分析依据")))
            col.addWidget(toggle)
            col.addWidget(detail)
        buttons = QHBoxLayout()
        if on_open_copilot:
            btn = QPushButton("打开 AI 助手")
            btn.clicked.connect(on_open_copilot)
            buttons.addWidget(btn)
        close_btn = QPushButton("收起")
        close_btn.clicked.connect(on_close if on_close else self.hide)
        buttons.addWidget(close_btn)
        col.addLayout(buttons)


class CommandSession(QObject):
    """Bind the latest proposal to a precise engineering and review state, including its wave."""

    optimization_finished = Signal(str, object)

    def __init__(self, window):
        super().__init__(window)
        self.win, self.ui = window, window.agent_workspace
        self.pending = self.rollback = self.optimizing = None
        self.inline_worker = None
        self._request_seq = 0
        self._retired_workers = set()
        self.ui.review.closing.connect(self.shutdown)
        self.ui.review.requested.connect(self.parse_inline)
        self.ui.review.command.textChanged.connect(self.cancel_inline)
        window.station.jobs.finished.connect(self.optimized)

    def _inline_context(self):
        ui = self.ui
        return (id(self.win.project), ui.run.run_id if ui.run else None, ui.review.gate,
                ui.review.revision, ui.history, ui.review.isEnabled())

    def cancel_inline(self):
        # Never dispose of a running QThread, even if connect() ignores cancellation.
        self._request_seq += 1
        worker, self.inline_worker = self.inline_worker, None
        if worker:
            self._retired_workers.add(worker)
            worker.cancel()
        self.ui.review.parse.setText("发送 / 解析")
        self.ui.review.parse.setEnabled(True)

    def shutdown(self):
        self.cancel_inline()
        for worker in tuple(self._retired_workers):
            worker.shutdown()
            self._retired_workers.remove(worker)
            worker.deleteLater()

    def _open_copilot(self):
        copilot = getattr(self.win, "copilot", None)
        if copilot and not copilot.entry.isChecked():
            copilot.set_open(True)

    def _show_inline_waiting(self, text):
        box = QWidget()
        box.setObjectName("actionCard")
        box.setAttribute(Qt.WA_StyledBackground)
        box.setStyleSheet("#actionCard{border:1px solid #bdd5ed;background:#f4f9ff;border-radius:7px}")
        row = QHBoxLayout(box)
        row.setContentsMargins(10, 8, 10, 8)
        msg = QLabel("正在连接 Strata Qwen 解析 / 回答…")
        msg.setStyleSheet("color:#164c77;font-size:13px")
        stop = QPushButton("取消")
        stop.clicked.connect(lambda: (self.cancel_inline(), self.ui.review.discard_card()))
        row.addWidget(msg, 1)
        row.addWidget(stop)
        self.ui.review.show_plan(box)

    def parse_inline(self, text):
        panel = self.ui.review
        if self.inline_worker:
            self.cancel_inline()
            panel.discard_card()
            return
        if not text:
            return
        plan = OfflineCommandParser().parse(text)
        if plan and not plan.blocked_reasons:
            panel.show_plan(ActionCard(self, plan, compact=True))
            return
        if plan and plan.blocked_reasons:
            try:
                check_instruction(text)
            except ValueError:
                panel.show_plan(ActionCard(self, plan, compact=True))
                return
        copilot = getattr(self.win, "copilot", None)
        cfg = copilot.ensure_configured() if copilot else None
        ctx = copilot.context() if copilot else {}
        if cfg and cfg.mode == "openai_compatible":
            self._request_seq += 1
            self.inline_worker = worker = InlineQueryWorker(
                cfg, self, [{"role": "user", "content": text}], ctx)
            worker.request_seq = self._request_seq
            worker.snapshot = self._inline_context()
            worker.question = text
            panel.parse.setText("停止")
            self._show_inline_waiting(text)
            worker.waiting_card = panel.card
            worker.finished.connect(self._inline_finished, Qt.QueuedConnection)
            worker.start()
            return
        if plan and plan.blocked_reasons:
            panel.show_plan(ActionCard(self, plan, compact=True))
            return
        reply = OfflineDeterministicDriver().chat(text, ctx)
        panel.show_plan(InlineReplyCard(text, reply, on_open_copilot=self._open_copilot,
                                        on_close=panel.discard_card))

    @Slot()
    def _inline_finished(self):
        worker = self.sender()
        if not worker:
            return
        if worker in self._retired_workers:
            worker.wait()
            self._retired_workers.remove(worker)
            worker.deleteLater()
            return
        if worker != self.inline_worker:
            return
        worker.wait()
        self.inline_worker = None
        panel = self.ui.review
        panel.parse.setText("发送 / 解析")
        panel.parse.setEnabled(True)
        answer = worker.result
        worker.deleteLater()
        if (worker.cancelled or not answer or worker.request_seq != self._request_seq
                or worker.snapshot != self._inline_context()):
            if panel.card is worker.waiting_card:
                panel.discard_card()
            return
        if answer.plan and not answer.blocked:
            panel.show_plan(ActionCard(self, answer.plan, compact=True))
        else:
            panel.show_plan(InlineReplyCard(worker.question, answer,
                                            on_open_copilot=self._open_copilot, on_close=panel.discard_card))

    def stamp(self):
        ui = self.ui
        return (self.win.teach_pendant.revision, self._inline_context(), ui.progress.value(), self.win.path, self.win.dirty, id(self.win.station.timeline.solved),
                deepcopy(ui._source()))

    def _check(self, plan):
        w, ui = self.win, self.ui
        if ui.history:
            raise ValueError("历史归档只读，请返回当前工程")
        if w.station.busy or w.station.timer.isActive() or w.correction is not None or w.teach_pendant.busy:
            raise ValueError("请先结束规划或清除临时传感纠偏")
        if not plan.actions or plan.blocked_reasons:
            raise ValueError("拒绝空计划或被拦截的操作")
        tool = plan.actions[0].tool
        gate = ui.review.gate
        if tool == "cancel_run":
            if not ui.worker or ui.worker.control.cancelled:
                raise ValueError("当前无可停止工单")
        elif tool in ("step_next", "switch_to_continuous"):
            if not ui.worker or ui.next_step.isHidden() or not ui.next_step.isEnabled():
                raise ValueError("当前没有单步等待的工单")
        elif ui.worker:
            if not gate or not ui.review.isEnabled() or tool in ("create_and_start_run", "optimize_weld_angles"):
                raise ValueError("请等待对应人工关卡或工单结束")
            if not ui.review.welding and not ui.review.confirm.isEnabled():
                raise ValueError("请先修正工艺表中无效的数值")
        if tool in ("sense", "coord", "weave") and ui.worker:
            raise ValueError("请先结束当前工单")
        if tool in ("jog", "record"):
            st = w.station
            params = plan.actions[0].params
            if (len(plan.actions) != 1 or ui.worker or st.is_dual or not st.kin or w.teach_pendant.busy
                    or params.get("robot", "robot") not in ("robot", st.kin.model.id, st.kin.model.name)):
                raise ValueError("需要指定空闲的当前单臂机器人")
            if tool == "jog" and params["frame"] == "joint" and int(params["axis"][1:]) > st.kin.dof:
                raise ValueError("机器人轴号超出范围")
        if tool == "optimize_weld_angles" and (not w.station.kin or w.station.is_dual):
            raise ValueError("F9 仅支持单臂工作站")
        run_control = tool in ("create_and_start_run", "step_next", "switch_to_continuous", "cancel_run")
        rows = [] if run_control else ui.review.rows if gate else project_rows(w.project, w.geometry)
        preview, result = resolve(plan, rows, gate)
        if tool in ("weave", "coord", "sense") and not gate:
            from weldstudio.core.project_io import validate_project
            validate_project(edited_project(w.project, rows, result))
            if tool == "sense" and plan.actions[0].params["action"] == "import":
                file = Path(plan.actions[0].params["path"])
                if not file.is_file() or file.resolve() != file.absolute() or file.stat().st_size > 100_000_000:
                    raise ValueError("请指定可读取的本机测量文件，禁止重定向或超大文件")
            if tool == "sense" and plan.actions[0].params["action"] == "apply":
                dialog = getattr(self, "measurement_dialog", None)
                if (not dialog or not dialog.isVisible() or not dialog.sense_result
                        or dialog.seam.currentText() != plan.actions[0].params["names"][0]
                        or dialog.sense_source != w.project):
                    raise ValueError("请先对当前焊缝导入测量并核对结果")
                preview = replace(preview, preview_lines=preview.preview_lines+[dialog.sense_info.text()])
        if tool == "create_and_start_run":
            params = plan.actions[0].params
            preset = params.get("workstation", "current")
            labels = {key: name for name, key in presets()}
            labels["current"] = "沿用当前工作站"
            if preset not in labels:
                raise ValueError("本机工作站缓存不完整")
            if preset == "current" and not w.project.robots:
                raise ValueError("尚未装配机器人，请指定可用的工作站")
            path = params.get("cad_path")
            if not path and not w.project.parts and not w.project.welds and preset != "dual_gantry_inverted":
                raise ValueError("当前工程没有工件，请指定本机 CAD 路径或先导入工件")
            if path:
                file = Path(path)
                if not file.is_file() or file.resolve() != file.absolute():
                    raise ValueError("找不到本机工件或路径含重定向，请输入真实 CAD 绝对路径")
            brand = params.get("target_brand", plan_workflow(w.project).target_brand if preset == "current"
                               else ("kuka_krl" if kr70_available() else "fanuc_ls")
                               if preset == "dual_gantry_inverted" else "kuka_krl")
            mode = params.get("execution_mode", "gates")
            profile = params.get("profile", "full_12")
            title = params.get("title") or ((Path(path).stem if path else w.project.name)+" · 智能体工单")[:100]
            lines = [title+" · "+labels[preset], ("更换工件并重新识别 · "+str(file.absolute()) if path else "沿用当前工件"),
                     ("12 节点" if profile == "full_12" else "核心 8 节点")+" · "+BRANDS[brand]+" · "+
                     {"auto": "全自动", "step": "单步确认", "gates": "识缝后确认"}[mode],
                     "工艺推荐后也暂停" if params.get("review_process") else "仅全检 CLEAR 可生成程序"]
            preview = replace(preview, preview_lines=lines)
        elif tool in ("jog", "record"):
            preview = replace(preview, preview_lines=[plan.actions[0].summary, str(params),
                              "沿途逐点检查，失败保留原位姿。TCP 沿所选坐标系 Z 轴移动。"])
        elif not gate and not run_control and tool != "optimize_weld_angles":
            preview = replace(preview, preview_lines=preview.preview_lines+["原求解将失效，须重新规划与全检。"])
        return preview, rows, result

    def prepare(self, plan):
        self.pending = None
        if plan.blocked_reasons:
            return plan
        try:
            preview, _, _ = self._check(plan)
            self.pending = (deepcopy(preview), self.stamp())
            return preview
        except Exception as exc:
            return blocked(plan.raw_instruction, str(exc), plan.source)

    def launch(self, plan):
        p = plan.actions[0].params
        preset = p.get("workstation", "current")
        path = p.get("cad_path", "")
        prepared = prepare_scene(self.win, "" if preset == "current" else preset, path)
        project = prepared[0] if prepared else self.win.project
        title = p.get("title") or ((Path(path).stem if path else self.win.project.name)+" · 智能体工单")[:100]
        opts = WorkflowOptions(title=title,
                               profile=p.get("profile", "full_12"), execution_mode=p.get("execution_mode", "gates"),
                               review_process=p.get("review_process", False), target_brand=p.get("target_brand"),
                               auto_lay_flat=bool(path), redetect=bool(path),
                               dual_strategy=self.win.station.dual_strategy)
        plan_workflow(project, opts)
        self.win.set_agent_mode(True)
        if self.ui.start_run(opts, prepared=prepared) is None:
            raise ValueError("已取消创建工单")

    def install(self, candidate, dirty, active, solved=None):
        w, st = self.win, self.win.station
        w.clear_pick()
        w.selected = ("cell", None)
        for name in ("welds", "settings", "setups", "programs", "active_setup_id"):
            setattr(w.project, name, getattr(candidate, name))
        w.invalidate()
        if st.kin:
            st.rebuild()
        weld = next((a for a in w.project.welds if a.id == active), None)
        w.select("weld", weld) if weld else w.first_weld()
        if solved:
            st.show_result(solved)
        w.modified(dirty)

    def execute(self, plan):
        try:
            if not self.pending or self.pending[0] != plan or self.pending[1] != self.stamp():
                raise ValueError("计划已过期，请按当前工程和关卡重新解析")
            self.pending = None
            checked, rows, result = self._check(plan)
            if checked != plan:
                raise ValueError("目标或参数已变化，请重新解析")
            w, ui = self.win, self.ui
            action = plan.actions[0]
            token, receipt = None, []
            if action.tool == "create_and_start_run":
                self.launch(plan)
                receipt.append("已启动工单，可在顶部安全停止。")
            elif action.tool == "cancel_run":
                ui.cancel()
                receipt.append("已请求安全停止，等待工作线程退出。")
            elif action.tool in ("step_next", "switch_to_continuous"):
                ui.advance(action.tool == "switch_to_continuous")
                receipt.append("已请求"+action.summary)
            elif action.tool in ("jog", "record"):
                pendant, p = w.teach_pendant, action.params
                if action.tool == "jog":
                    started = (pendant.jog_joint(int(p["axis"][1:])-1, p["delta"]) if p["frame"] == "joint"
                               else pendant.jog_cartesian(2, p["delta"], p["frame"]))
                else:
                    started = pendant.record_home() if p["kind"] == "home" else pendant.record_point(p["name"])
                if not started:
                    raise ValueError("点动或示教记录被拒绝")
                receipt.append("已提交虚拟示教检查，结果请查看诊断栏。")
            elif action.tool == "sense" and action.params["action"] in ("import", "apply"):
                from .correction_dialog import CorrectionDialog
                name = action.params["names"][0]
                if action.params["action"] == "import":
                    dialog = CorrectionDialog(w)
                    dialog.tabs.setCurrentIndex(1)
                    dialog.seam.setCurrentIndex(dialog.seam.findText(name))
                    dialog.plan_sensing()
                    dialog.solve_sensing(action.params["path"])
                    self.measurement_dialog = dialog
                    dialog.show()
                    receipt.append("正在拟合测量数据，请核对命中率与残差。")
                else:
                    dialog = getattr(self, "measurement_dialog", None)
                    if not dialog or dialog.seam.currentText() != name or not dialog.isVisible():
                        raise ValueError("请先为当前焊缝导入测量并保持复核页面打开")
                    dialog.apply_sensing()
                    receipt.append("已应用偏移并启动 F8，须等待整机复验。")
            elif ui.review.gate:
                panel = ui.review
                if rows != result:
                    panel.set_rows(result)
                    receipt.append("确认表与 3D 已更新，尚未提交关卡。")
                    token = self.save_undo("gate", None)
                if plan.actions[-1].tool == "confirm_gate":
                    if not panel.confirm.isEnabled() or not ui.submit_review(dict(gate=panel.gate, **panel.decision)):
                        if token:
                            panel.undo_last()
                        raise ValueError("未通过关卡校验，未提交")
                    token = self.rollback = None
                    receipt = ["关卡已提交，后续工序仍须通过整机安全复验。"]
            else:
                active = w.active().id if w.active() else None
                old = (deepcopy(w.project), w.dirty, active, w.station.timeline.solved)
                if action.tool == "optimize_weld_angles":
                    target = action.params["names"][0].casefold()
                    seam = next(a for a in w.project.welds if a.name.casefold() == target)
                    w.select("weld", seam)
                    version = w.optimize_selected_weld_angles()
                    token = uuid4().hex
                    self.optimizing = version, token, old, seam.id, id(w.project), action
                    receipt.append("已启动 F9，待全程复验。通过后可撤销，未通过保留原角度。")
                elif rows != result:
                    candidate = edited_project(w.project, rows, result)
                    try:
                        self.install(candidate, True, active)
                    except Exception:
                        self.install(*old)
                        raise
                    token = self.save_undo("project", old)
                    receipt.append("已更新工程与 3D，旧求解已清除。")
                    if action.tool in ("weave", "sense", "coord"):
                        w.diagnostic_bar.message("待复验", action.summary, "请执行 F8 全程扫描后再导出。")
            if not receipt:
                receipt.append("当前状态已符合要求，无需更改。")
            w.log("智能体 · "+"  ".join(receipt))
            return ActionResult(True, plan.actions, receipt, bool(token) and not self.optimizing, token)
        except Exception as exc:
            return ActionResult(False, error="已拒绝执行 · "+str(exc))

    def save_undo(self, kind, old, token=None):
        token = token or uuid4().hex
        self.rollback = token, self.stamp(), kind, old
        return token

    def optimized(self, version, result):
        if self.optimizing and self.optimizing[0] == version:
            _, token, old, key, identity, action = self.optimizing
            self.optimizing = None
            w = self.win
            if (id(w.project) == identity and getattr(result, "solved", None) is w.station.solved
                    and w.station.solved and w.station.solved.status == "CLEAR" and result.weld_id == key):
                self.save_undo("project", old, token)
                receipt = ActionResult(True, [action], ["F9 全程复验 CLEAR，已应用寻优结果。"], True, token)
            else:
                receipt = ActionResult(False, [action], error="F9 未通过复验、已过期或已取消，未应用寻优角度。")
            self.optimization_finished.emit(token, receipt)

    def undo(self, token):
        if self.win.station.busy or self.win.station.timer.isActive() or self.win.teach_pendant.busy:
            return ActionResult(False, error="请先结束扫描或回放")
        if not self.rollback or self.rollback[:2] != (token, self.stamp()):
            return ActionResult(False, error="没有可撤销的对应版本，未覆盖当前状态")
        _, _, kind, old = self.rollback
        self.pending = self.rollback = None
        if kind == "gate":
            if not self.ui.review.isEnabled() or not self.ui.review.history:
                return ActionResult(False, error="当前关卡已提交")
            self.ui.review.undo_last()
        else:
            self.install(*old)
        return ActionResult(True, receipt_lines=["已撤销本次操作，恢复上一步状态。"])


class ActionCard(QWidget):
    def __init__(self, session, plan, *, compact=False):
        super().__init__()
        self.session = session
        self.request_seq = session._request_seq if compact else None
        self.plan = p = session.prepare(plan)
        self.result = None
        self.setObjectName("actionCard")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setStyleSheet("#actionCard{border:1px solid #bdd5ed;background:#f4f9ff;border-radius:7px}")
        col = QVBoxLayout(self)
        col.setContentsMargins(10, 8, 10, 8)
        col.setSpacing(6)
        title = QHBoxLayout()
        title.addWidget(QLabel("执行计划预览" if compact else "拟执行指令计划预览"), 1)
        risk, color, bg = {"safe": ("安全", "#04705c", "#d7f6e9"), "modify": ("修改", "#915504", "#ffebc3"),
                           "destructive": ("破坏性", "#ac2940", "#ffdfe5")}[p.risk_level]
        self.badge = QLabel("已拦截" if p.blocked_reasons else risk)
        self.badge.setStyleSheet(f"color:{color};background:{bg};border-radius:5px;padding:3px 10px;font-weight:bold")
        title.addWidget(self.badge)
        col.addLayout(title)
        self.details = QLabel()
        self.details.setTextFormat(Qt.PlainText)
        self.details.setWordWrap(True)
        self.details.setStyleSheet("font-size:13px;color:#164c77")
        lines = p.blocked_reasons or ["  →  ".join(a.tool for a in p.actions), *p.preview_lines]
        self.details.setText("\n".join(lines))
        self.details.setToolTip(self.details.text())
        body = QScrollArea()
        body.setWidgetResizable(True)
        body.setStyleSheet("QScrollArea{background:transparent;border:none;}")
        body.setWidget(self.details)
        body.setFixedHeight(min(118 if compact else 172, max(42, self.details.heightForWidth(390 if compact else 325)+8)))
        col.addWidget(body)
        buttons = QHBoxLayout()
        self.confirm = QPushButton("确认执行")
        self.confirm.setObjectName("primary")
        self.confirm.setEnabled(not p.blocked_reasons)
        self.cancel = QPushButton("取消")
        self.undo = QPushButton("撤销本次操作")
        self.confirm.clicked.connect(self.execute)
        self.cancel.clicked.connect(self.reject)
        self.undo.clicked.connect(self.revert)
        for b in (self.confirm, self.cancel, self.undo):
            buttons.addWidget(b)
        self.undo.hide()
        col.addLayout(buttons)
        self.receipt = QLabel()
        self.receipt.setTextFormat(Qt.PlainText)
        self.receipt.setWordWrap(True)
        self.receipt.hide()
        col.addWidget(self.receipt)

    def show_result(self, result):
        self.receipt.setText("回执 · "+(" ".join(result.receipt_lines) if result.ok else result.error))
        self.receipt.setStyleSheet("color:#006b57" if result.ok else "color:#b33142")
        self.receipt.show()

    def execute(self):
        self.confirm.setEnabled(False)
        if self.request_seq is not None and self.request_seq != self.session._request_seq:
            self.result = ActionResult(False, error="指令已过期，请重新解析")
        else:
            self.result = self.session.execute(self.plan)
        self.confirm.hide()
        self.cancel.hide()
        if self.session.optimizing and self.result.undo_token:
            self.session.optimization_finished.connect(self.optimized)
        self.undo.setVisible(self.result.undo_available)
        self.show_result(self.result)

    def optimized(self, token, result):
        if self.result.undo_token == token:
            self.session.optimization_finished.disconnect(self.optimized)
            self.result = result
            self.undo.setVisible(result.undo_available)
            self.show_result(result)

    def revert(self):
        result = self.session.undo(self.result.undo_token)
        self.undo.setEnabled(not result.ok)
        self.show_result(result)

    def reject(self):
        if self.session.pending and self.session.pending[0] == self.plan:
            self.session.pending = None
        self.confirm.hide()
        self.cancel.hide()
        self.show_result(ActionResult(True, receipt_lines=["已取消，未修改工程。"]))
