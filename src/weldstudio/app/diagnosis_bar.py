"""Compact station explanation and manual repair controls."""
from functools import partial

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout

from weldstudio.core.models import DUAL_PE_CODES
from weldstudio.trajectory.diagnostics import dual_explanation, planning_summary
from weldstudio.robot.platforms import ENV_TABLE, ENV_RISERS, is_platform
from .properties import button

ACTIONS = (
    ("auto_heal", "一键自动自愈", "仅在工程副本上试算，整机复验 CLEAR 后应用"),
    ("optimize_angles", "F9 姿态寻优", "对目标焊缝搜索工作角和行进角"),
    ("recompute_station", "重算推荐站位", "根据当前焊缝重设机器人基座和底座"),
    ("add_risers", "加装 60mm 垫块", "在工作台和工件之间增加支撑，保持焊缝世界坐标"),
    ("rotate_part_z90", "绕 Z 旋 90°", "将关联工件绕世界 Z 轴旋转后重新贴台"),
    ("flip_weld", "翻转焊缝", "反向行走，重新规划进退枪与转场"),
)
COLORS = {"clear": ("#e7f7ef", "#067556"), "error": ("#fff0ed", "#b83035"),
          "warning": ("#fff6df", "#995015"), "info": ("#edf5ff", "#175ba5")}


class DiagnosisBar(QFrame):
    def __init__(self, window):
        super().__init__()
        self.w = window
        self.setObjectName("diagnosisBar")
        column = QVBoxLayout(self)
        column.setContentsMargins(14, 9, 14, 9)
        column.setSpacing(7)
        line = QHBoxLayout()
        self.badge = QLabel()
        self.title = QLabel()
        self.title.setTextFormat(Qt.PlainText)
        self.title.setWordWrap(True)
        self.title.setStyleSheet("font-size:15px;font-weight:600;color:#132f4c;")
        self.details = QLabel()
        self.details.setTextFormat(Qt.PlainText)
        self.details.setStyleSheet("font-weight:600;color:#385472;")
        line.addWidget(self.badge)
        line.addWidget(self.title, 1)
        line.addWidget(self.details)
        column.addLayout(line)
        self.trace = QLabel()
        self.trace.setTextFormat(Qt.PlainText)
        self.trace.setWordWrap(True)
        self.trace.setStyleSheet("font-size:13px;color:#244462;font-weight:600")
        column.addWidget(self.trace)
        row = QHBoxLayout()
        self.advice = QLabel()
        self.advice.setTextFormat(Qt.PlainText)
        self.advice.setWordWrap(True)
        self.advice.setStyleSheet("color:#385472;")
        row.addWidget(self.advice, 1)
        self.buttons = {}
        for key, title, hint in ACTIONS:
            fn = partial(window.apply_diagnostic_action, key)
            control = button(title, partial(window.guard, fn), "primary" if key == "auto_heal" else "")
            control.setToolTip(hint)
            self.buttons[key] = control
            row.addWidget(control)
        self.positioner_button = button("船形焊寻优", window.actions_by_key["optimize_positioner"].trigger)
        self.positioner_button.setToolTip("优化变位机船形焊姿态，并复验单缝和整套转场")
        self.positioner_button.hide()
        row.addWidget(self.positioner_button)
        self.guide_button = button("报错汇总与修正指南", self.open_error_guide)
        self.guide_button.setToolTip("按类型与焊缝汇总本次所有报错，并查阅全部 12 类错误码的含义与针对性修正步骤")
        row.addWidget(self.guide_button)
        column.addLayout(row)
        self.reset()

    def open_error_guide(self):
        from .error_guide_dialog import ErrorGuideDialog
        ErrorGuideDialog(self.w, self).exec()

    def reset(self):
        self.message("待检查", "执行 F8 整机规划，查看各站的中文诊断。", "仅自动应用通过全轨迹复验的方案。")

    def message(self, badge, title, advice, tone="info", *, actions=()):
        bg, accent = COLORS[tone]
        self.setStyleSheet(f"QFrame#diagnosisBar {{background:{bg}; border-left:4px solid {accent};}}")
        self.badge.setStyleSheet(f"background:{accent};color:white;font-weight:600;padding:4px 10px;border-radius:4px;")
        self.badge.setText("智能诊断   ·   "+badge)
        self.title.setText(title)
        self.title.setToolTip(title)
        self.details.clear()
        self.trace.hide()
        self.advice.setText(advice)
        self.advice.setToolTip(advice)
        for key, control in self.buttons.items():
            control.setEnabled(key in actions)

    def present_dual(self, solved, event=None, issue=None):
        if event and event.code in DUAL_PE_CODES:
            title, advice = dual_explanation(event)
            self.message("COLLISION", title, advice, "error")
            self.details.setText(f"{event.t_s:.3f} s    ·    {event.code}")
        elif issue:
            self.message(issue.code, issue.headline_zh, issue.advice_zh, "error")
        elif solved.status == "CLEAR":
            wait = sum(b.wait_end_s-b.wait_start_s for b in solved.sync_barriers)
            title = (f"双臂联合复验通过    ·    总节拍 {solved.duration_s:.2f} s    ·    提效 {solved.speedup_ratio:.2f}×"
                     f"    ·    同步等待 {len(solved.sync_barriers)} 次 / {wait:.2f} s")
            advice = f"联合采样 {len(solved.sample_times_s)} 帧，双臂互碰 0 处。"
            if solved.min_clearance_mm is not None:
                advice += f"    采样净距下界 {solved.min_clearance_mm:.2f} mm"
            if solved.min_saddle_gap_mm is not None:
                advice += (f"    ·    最小滑鞍中心距 {solved.observed_min_saddle_gap_mm:.2f} mm"
                           f"（要求 ≥ {solved.min_saddle_gap_mm:g} mm）")
            self.message("CLEAR", title, advice, "clear")
        else:
            self.message(solved.status, "双臂联合检查未通过", solved.resolution_log[-1], "error")

        self.show_trace(solved.planning_details)

    def show_trace(self, details):
        text = planning_summary(details)
        self.trace.setText(text)
        self.trace.setVisible(bool(text))
        if text:
            self.trace.setToolTip("\n".join([text, *(" ↔ ".join(pair) for pair in details["collision_pairs"])]))

    def available(self, diagnosis):
        if not diagnosis or not diagnosis.recommended_actions:
            return set()
        station = self.w.station
        weld = station.target_weld()
        actions = {"auto_heal"}
        if weld:
            actions.update(("optimize_angles", "flip_weld"))
        if self.w.correction is None:
            actions.add("recompute_station")
            if station.target_part():
                actions.add("rotate_part_z90")
            installed = {f.id for f in self.w.project.fixtures if is_platform(f)}
            if ENV_TABLE in installed and ENV_RISERS not in installed and self.w.project.parts:
                actions.add("add_risers")
        return actions

    def present(self, diagnosis, *, station=None, issue=None, healed=False):
        clear = diagnosis.status == "CLEAR"
        if station is not None:
            headline = diagnosis.station_summaries[station]
            if issue:
                headline = headline.split(" · ", 1)[0]+" · "+issue.headline_zh
        elif clear:
            headline = diagnosis.headline_zh
        else:
            count = len({item.station_index for item in diagnosis.issues})
            headline = (f"{count} 个异常站位    ·    " if count else "")+diagnosis.headline_zh
        badge = "自愈完成" if healed else {"CLEAR": "已通过", "NOT_CHECKED": "未完成",
                                             "COLLISION": "干涉", "WARNING": "警告"}.get(diagnosis.status, "待检查")
        tone = "clear" if clear else "error" if diagnosis.status == "COLLISION" else "warning"
        self.message(badge, headline, issue.advice_zh if issue else diagnosis.advice_zh,
                     tone, actions=self.available(diagnosis))
        self.show_trace(diagnosis.planning_details)
        if station is not None:
            self.title.setToolTip(diagnosis.station_summaries[station])
            if issue and issue.contact_mm is not None:
                xyz = "  /  ".join(f"{v:.1f}" for v in issue.contact_mm)
                self.details.setText("接触点 XYZ    "+xyz+"  mm")
