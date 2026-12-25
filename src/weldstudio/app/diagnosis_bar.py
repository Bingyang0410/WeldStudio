"""Compact station explanation and manual repair controls."""
from functools import partial

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout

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
        column.addLayout(row)
        self.reset()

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
        self.advice.setText(advice)
        self.advice.setToolTip(advice)
        for key, control in self.buttons.items():
            control.setEnabled(key in actions)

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
        if station is not None:
            self.title.setToolTip(diagnosis.station_summaries[station])
            if issue and issue.contact_mm is not None:
                xyz = "  /  ".join(f"{v:.1f}" for v in issue.contact_mm)
                self.details.setText("接触点 XYZ    "+xyz+"  mm")
