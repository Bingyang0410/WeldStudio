from dataclasses import asdict
from datetime import datetime
from functools import partial
from pathlib import Path
import numpy as np

from PySide6.QtCore import Qt, QSize, QEventLoop, QSignalBlocker
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QDockWidget, QTreeWidget, QTreeWidgetItem, QToolBar,
    QHBoxLayout, QVBoxLayout, QLabel, QFileDialog, QMessageBox, QTabWidget,
    QPlainTextEdit, QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QComboBox, QDoubleSpinBox, QInputDialog, QMenu, QStackedWidget,
)

from weldstudio import EXAMPLES
from weldstudio.cad.importer import import_assembly, import_part, read_geometry
from weldstudio.correction import apply_correction
from weldstudio.correction.common import parameters
from weldstudio.collision.checker import check_project
from weldstudio.core.assets import MAX_COMPONENT_BYTES, validate_urdf
from weldstudio.core.models import DEFAULT, PassSpec, Project, WeldError
from weldstudio.core.schema import validate_pass
from weldstudio.core.project_io import save_project, load_project
from weldstudio.core.standard_scenes import build_standard_scene
from weldstudio.robot.mount import component_station, replace_arm, torch_mount
from weldstudio.robot import layout as cell_layout
from weldstudio.robot.dual_arm import STRATEGY_NAMES, DualAssignmentResult
from weldstudio.robot.platforms import build_stable_workcell, mount_platform_preset, visible_bounds
from weldstudio.trajectory.diagnostics import add_risers
from weldstudio.trajectory.program import process_for
from weldstudio.welds import setups
from weldstudio.welds.classify import classify_project_welds, classify_weld, find_similar_welds
from weldstudio.welds.sequencing import apply_weld_order, order_welds
from weldstudio.welds.creator import center_and_ground_parts, from_edge
from weldstudio.welds.csv_io import read_csv, write_csv
from weldstudio.welds.detector import detect_assembly_seams, detect_fillets
from weldstudio.welds.editor import split_weld, trim_weld, join_welds
from . import export_dialog
from .agent_workspace import AgentWorkspace
from .agent_copilot import AssistantStatusBar, CopilotPanel
from .diagnosis_bar import DiagnosisBar
from .style import assignment_badge, icon, STYLE
from .viewport import Viewport
from .timeline import TimelinePanel, PHASE
from .hecz_view import HeczPreview
from .workstation import Workstation, load_arm, load_arms
from .properties import Properties, LABELS, label, button, edit_setting
from .teach_pendant import TeachPendant

CHECKED = Qt.CheckState.Checked
UNCHECKED = Qt.CheckState.Unchecked


class MainWindow(QMainWindow):
    def __init__(self, *, llm_config_path=None):
        super().__init__()
        self.setStyleSheet(STYLE)
        self.setWindowIcon(icon("brand"))
        self.resize(1560, 990)
        self.project = Project()
        self.geometry, self.reports = {}, {}
        self.selected = ("cell", None)
        self.path, self.sample = None, None
        self.dirty = False
        self.actions_by_key = {}
        self.daq_panel = None
        self._menus()
        self._scene()
        self.teach_pendant = TeachPendant(self)
        self.pendant_dock = self.teach_pendant
        self.addDockWidget(Qt.RightDockWidgetArea, self.pendant_dock)
        self.pendant_dock.hide()
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(15)
        self.tree.setMinimumWidth(245)
        self.tree.setIconSize(QSize(18, 18))
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.currentItemChanged.connect(self._current)
        self.tree.itemChanged.connect(self._checked)
        self.tree.itemSelectionChanged.connect(self._update_delete_actions)
        self.properties = Properties(self)
        navigation = QWidget()
        column = QVBoxLayout(navigation)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        self.setup_combo = QComboBox()
        self.setup_combo.setAccessibleName("装夹工步")
        self.setup_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setup_combo.setStyleSheet("QComboBox { padding:8px; background:#e7f2ff; color:#145798; font-weight:600; }")
        self.setup_combo.currentIndexChanged.connect(self._switch_setup)
        column.addWidget(self.setup_combo)
        column.addWidget(self.tree)
        self.left = self._dock("工程与特征", navigation, Qt.LeftDockWidgetArea)
        self.right = self._dock("属性与工艺", self.properties, Qt.RightDockWidgetArea)
        self._diagnostics()
        self.agent_workspace = AgentWorkspace(self, self.scene)
        self.setCentralWidget(self.agent_workspace)
        self.station = Workstation(self)
        self.hecz_preview = HeczPreview(self)
        self.resizeDocks([self.left, self.right], [258, 310], Qt.Horizontal)
        self.resizeDocks([self.bottom], [212], Qt.Vertical)
        self.setStatusBar(AssistantStatusBar(self))
        self.copilot = CopilotPanel(self, llm_config_path)
        self.set_project(self.project)
        self.log("工作台已就绪。可点击「新建工作站向导」或导入 CAD 开始工作。")

    def _dock(self, title, widget, area):
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        dock.setTitleBarWidget(label(title, "section") if title else QWidget())
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        self.addDockWidget(area, dock)
        return dock

    def _menus(self):
        self.engineering_tools = bar = QToolBar("工作台")
        bar.setStyleSheet("QToolBar QToolButton { padding:7px 4px; }")
        bar.setMovable(False)
        bar.setIconSize(QSize(20, 20))
        bar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(bar)
        logo = QLabel()
        logo.setPixmap(icon("brand", "#5ee0dd").pixmap(32, 32))
        bar.addWidget(logo)
        bar.addWidget(label("WeldStudio", "brand"))
        bar.addSeparator()
        file, work, view = [self.menuBar().addMenu(s) for s in ("文件", "焊接", "视图")]

        def action(menu, key, title, glyph, fn, shortcut=None, toolbar=True):
            a = QAction(icon(glyph, "#b9dafb" if toolbar else "#2b638d"), title, self)
            if fn is not None:
                a.triggered.connect(lambda checked=False: self.guard(fn))
            if shortcut:
                a.setShortcut(shortcut)
            menu.addAction(a)
            if toolbar:
                bar.addAction(a)
            self.actions_by_key[key] = a
            return a

        action(file, "new", "新建", "new", self.new, "Ctrl+N")
        wizard = action(file, "workcell_wizard", "新建工作站向导…", "robot",
                        self.open_workcell_wizard, "Ctrl+Shift+W")
        bar.widgetForAction(wizard).setObjectName("run")
        action(file, "open", "打开", "open", self.open_dialog, "Ctrl+O")
        action(file, "save", "保存", "save", self.save, "Ctrl+S")
        action(file, "saveas", "另存为", "save", lambda: self.save(True), "Ctrl+Shift+S", False)
        bar.addSeparator()
        action(file, "import", "导入 CAD", "cube", self.cad_dialog, "Ctrl+I")
        action(file, "delete_part", "删除选中 CAD 部件", "trash", self.remove_part, None, False)
        action(file, "clear_parts", "清空全部 CAD 部件", "trash", self.clear_parts, None, False)
        self.stitch_gap_mm = .01
        action(file, "stitch_gap", "CAD 导入缝合间隙 (mm)…", "cube", self.configure_stitch_gap, toolbar=False)
        action(file, "xcaf", "导入 XCAF 装配体 (STEP)…", "cube", self.xcaf_dialog, toolbar=False)
        ground = action(file, "center_and_ground", "一键居中落台 (归零原点)", "fit",
                        self.center_and_ground_parts, toolbar=False)
        ground.setStatusTip("将全部可见部件作为一个整体平移，XY 居中，最低点落到 Z=0")
        lay_flat = action(file, "auto_lay_flat", "一键自动放平贴台 (消除倾角)", "fit",
                          self.auto_lay_flat, toolbar=False)
        lay_flat.setStatusTip("自动识别工件自带倾角与平面斜置，使底面严丝合缝贴合载物台且长边沿 X 摆正")
        lib_action = action(file, "model_library", "模型库", "library", self.open_library, "Ctrl+L")
        action(file, "csv", "导入 CSV", "csv", self.csv_dialog)
        action(file, "export", "导出 CSV", "csv", self.export_dialog)
        bar.addSeparator()
        daq = action(work, "daq", "过程数采 (DAQ)", "path", self.open_daq, toolbar=False)
        daq.setToolTip("打开离线过程数据采集 (DAQ) 实时看板与工艺闭环复核")
        action(work, "detect", "识别角焊缝", "auto", self.detect, "F6")
        action(work, "advanced", "识别曲面/跨件焊缝", "auto", self.detect_advanced_seams, "Shift+F6", False)
        action(work, "create", "从选中边创建", "seam", self.create_selected, "Ctrl+Return", False)
        action(work, "flip", "翻转方向", "flip", self.flip, None, False)
        from .weld_dialog import edit_weld
        for key, title in (("split", "拆分 (Split)"), ("trim", "端剪 (Trim)"), ("join", "合并 (Join)")):
            action(work, key, title+"…", "seam", partial(edit_weld, self, key), toolbar=False)
        action(work, "delete", "删除选中项", "trash", self.delete_selected, "Delete", True)
        action(work, "clear_welds", "清空全部焊缝", "trash", self.clear_welds, None, False)
        action(work, "shortest_travel", "焊缝顺序规划：最短空程", "path",
               self.sequence_welds, toolbar=False)
        action(work, "thermal_balanced", "焊缝顺序规划：热分散防变形", "path",
               partial(self.sequence_welds, "thermal_balanced"), toolbar=False)
        action(work, "process_library", "船舶工艺库与自动匹配…", "settings",
               self.open_process_library, toolbar=False)
        action(work, "auto_split_setups", "自动拆分双面翻身工步", "flip",
               self.auto_split_double_sided_setups, toolbar=False)
        action(work, "auto_split_yaw180", "自动拆分双侧 180° 水平调头工步", "flip",
               self.auto_split_yaw180_setups, toolbar=False)
        action(work, "new_setup", "新建自定义工步…", "new", self.create_custom_setup, toolbar=False)
        action(work, "delete_setup", "删除当前工步…", "trash", self.delete_setup, toolbar=False)
        # Keep the submenu owned by the window across project and menu rebuilds.
        self.dual_menu = QMenu("双臂焊缝分配", self)
        work.addMenu(self.dual_menu)
        for strategy, title in STRATEGY_NAMES.items():
            action(self.dual_menu, strategy, title, "robot",
                   partial(self.set_dual_assignment_strategy, strategy), toolbar=False)
        self.dual_menu.addSeparator()
        action(self.dual_menu, "dual_reset", "全部恢复自动分配", "auto",
               lambda: self.assign_welds_to_robot(self.project.welds, None), toolbar=False)
        check = action(work, "check", "碰撞检测", "check", self.run_check, "F7")
        bar.widgetForAction(check).setObjectName("run")
        robot = self.menuBar().addMenu("工作站")
        # Keep wrappers alive when callers traverse QAction.menu() between project loads.
        self._menus_owned = (file, work, view, robot)
        self._menu_actions = tuple(self.menuBar().actions())
        robot.addAction(wizard)
        self.std_scene_menu = QMenu("标准验证场景", self)
        robot.addMenu(self.std_scene_menu)
        action(self.std_scene_menu, "std_scene_zhongke", "中科 1.0 标准焊接工作站（真实工作台+底座+机器人）", "robot",
               lambda: self.load_standard_scene("zhongke_v1"), toolbar=False)
        action(self.std_scene_menu, "std_scene_zhongke_large", "中科 1.0 大型地轨焊接工作站（KR 70 R2100-2 + X轴地轨 + 自适应大平台）", "robot",
               lambda: self.load_standard_scene("zhongke_v1_large"), toolbar=False)
        action(self.std_scene_menu, "std_scene_boom_stick", "动臂斗杆多导轨焊接工作站（5大子装+导轨机器人）", "robot",
               lambda: self.load_standard_scene("boom_stick_cell"), toolbar=False)
        robot.addAction(lay_flat)
        action(robot, "recommend_station", "按工件与焊缝重算推荐站位", "fit",
               self.recompute_recommended_station, toolbar=False)
        environment = action(robot, "stable_workcell", "搭建工作环境", "settings", self.setup_stable_workcell)
        environment.setToolTip("自动居中远坐标工件，搭建带腿工作台与机器人落地底座")
        robot.addAction(lib_action)
        robot.addAction(ground)
        action(robot, "cell_builder", "工作站搭建与配置…", "settings", self.cell_builder_dialog, toolbar=False)
        action(robot, "clear_workstation", "清空工作站（移除机器人与平台，保留工件）", "trash",
               lambda: self.clear_workstation(keep_parts=True), toolbar=False)
        action(robot, "clear_workspace", "清空全部工作区（清空工作站与全部工件）", "trash",
               lambda: self.clear_workstation(keep_parts=False), toolbar=False)
        robot.addSeparator()
        for key, title, fn in (
            ("export_robot", "导出机器人程序 (.ls / .mod / .jbi / KRL .src + .dat)…", export_dialog.program_dialog),
            ("export_report", "导出工艺报表 (.md / .json / .csv)…", export_dialog.report_dialog),
        ):
            a = action(file, key, title, "csv", partial(fn, self), toolbar=False)
            robot.addAction(a)
        robot.addSeparator()
        action(robot, "add_arm", "向当前工程添加 weld6_demo", "robot", self.add_arm, toolbar=False)
        action(robot, "load_component", "从文件加载机器人 (.hecz/.hemz)…", "robot",
               self.robot_file_dialog, toolbar=False)
        action(robot, "promote_arm", "设为当前工作站机器人并挂载焊枪", "robot",
               lambda: self.promote_part_to_workstation_robot(self.hecz_preview.part), toolbar=False)
        action(robot, "switch_demo", "切换回 weld6_demo", "robot", self.switch_to_demo_arm, toolbar=False)
        action(robot, "generate_one", "仅为选中焊缝生成轨迹", "path",
               lambda: self.station.generate([self.active()] if self.active() else []), toolbar=False)
        action(robot, "generate", "生成轨迹", "path", lambda: self.station.generate())
        scan = action(robot, "scan", "整机规划与扫描", "check", lambda: self.station.start(), "F8")
        bar.widgetForAction(scan).setObjectName("run")
        action(robot, "cancel_scan", "取消扫描", "stop", lambda: self.station.cancel())
        bar.addSeparator()
        bar.addAction(daq)
        action(robot, "optimize", "姿态避碰寻优", "auto", self.optimize_selected_weld_angles, "F9", False)
        action(robot, "optimize_positioner", "优化变位机船形焊姿态", "auto",
               self.optimize_positioner, toolbar=False)
        action(robot, "correction", "传感纠偏 (手动 / 触测 / ICP)…", "settings", self.sensor_dialog, toolbar=False)
        action(robot, "clear_correction", "清除纠偏", "flip", self.clear_sensor_correction, toolbar=False)
        for key, title in [("iso", "适应窗口"), ("front", "正视"), ("top", "俯视"), ("end", "端视")]:
            action(view, key, title, "fit", lambda k=key: self.viewport.orient(k),
                   "F" if key == "iso" else None, False)
        action(view, "teach_pendant", "虚拟示教器", "robot", self.toggle_pendant, toolbar=False)
        for key, title in [("show_paths", "显示焊缝"), ("show_torch", "显示焊枪"), ("show_robot", "显示机器人"),
                           ("show_frames", "显示坐标系 (WCS / 工作台 / 机器人基座)"),
                           ("show_reach", "显示机器人可达参考圈")]:
            a = action(view, key, title, "view", None, toolbar=False)
            a.setCheckable(True)
            a.setChecked(True)
            a.toggled.connect(lambda checked, k=key: self.guard(partial(self.toggle_scene, k)))

    def _scene(self):
        scene = QWidget()
        scene.setObjectName("panel")
        layout = QVBoxLayout(scene)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(10, 7, 10, 7)
        self.view_mode = QComboBox()
        self.view_mode.addItems(["轴测视图", "俯视图", "正视图", "端视图"])
        head.addWidget(self.view_mode)
        head.addWidget(button("复位", lambda: self.viewport.orient(), glyph="fit"))
        head.addStretch()
        self.operation_note = label("")
        self.operation_note.setStyleSheet("color:#13597c;font-weight:600;padding:0 8px")
        head.addWidget(self.operation_note)
        self.advanced_button = button("曲面 / 跨件识缝", lambda: self.guard(self.detect_advanced_seams), glyph="auto")
        head.addWidget(self.advanced_button)
        self.pick_mode = QComboBox()
        self.pick_mode.addItems(["拾取边", "拾取面"])
        head.addWidget(self.pick_mode)
        self.create_button = button("从选中边创建", lambda: self.guard(self.create_selected))
        self.create_button.setEnabled(False)
        head.addWidget(self.create_button)
        self.align_face_button = button("选中面贴台", lambda: self.guard(self.align_selected_face_to_table))
        self.align_face_button.setToolTip("在「拾取面」模式下单击任意平面，一键将该面严丝合缝贴合载物台")
        self.align_face_button.setEnabled(False)
        head.addWidget(self.align_face_button)
        self.scene_head = QWidget()
        self.scene_head.setLayout(head)
        layout.addWidget(self.scene_head)
        self.viewport = Viewport(scene)
        layout.addWidget(self.viewport, 1)
        self.view_mode.activated.connect(lambda i: self.viewport.orient(["iso", "top", "front", "end"][i]))
        self.pick_mode.currentIndexChanged.connect(self._mode)
        self.viewport.picked.connect(self._picked)
        self.viewport.weld_picked.connect(self._weld_picked)
        legend = QHBoxLayout()
        legend.setContentsMargins(13, 6, 13, 6)
        self.cad_legend = QLabel('　'.join(f'<font color="{color}">●</font> {txt}'
                                         for txt, color in [("选中", "#0063dc"), ("安全", "#07855e"),
                                                            ("碰撞", "#d12740"), ("禁用", "#788490")]))
        self.single_legend = self.cad_legend.text()
        legend.addWidget(self.cad_legend)
        self.motion_legend = QLabel('<font color="#0064df">━━</font> TCP 轨迹　'
                                    '<font color="#dd2666">●</font> 当前 TCP')
        self.motion_legend.hide()
        legend.addWidget(self.motion_legend)
        self.reach_legend = QLabel('　'.join(f'<font color="{color}">━</font> {txt}'
                                           for txt, color in [("最大截圆", "#27639e"), ("推荐环", "#00878c"),
                                                              ("内死区", "#b87630")]))
        self.single_reach_legend = self.reach_legend.text()
        self.reach_legend.setToolTip(cell_layout.DISCLAIMER)
        legend.addWidget(self.reach_legend)
        legend.addStretch()
        self.mouse_hint = label("左键旋转   ·   中键平移   ·   滚轮缩放")
        legend.addWidget(self.mouse_hint)
        layout.addLayout(legend)
        self.scene = scene

    def open_daq(self, *, store=None, guard=None):
        from .daq_panel import DaqPanel
        if self.agent_workspace.worker or self.station.busy:
            raise WeldError("ERR_DAQ_STATE", "请先结束当前规划或工单")
        if self.daq_panel is not None and self.daq_panel.isVisible():
            return self.daq_panel
        if self.daq_panel is None:
            panel = DaqPanel(self.project, store=store, guard=guard)
            self.daq_panel = panel
            self.daq_stack = QStackedWidget()
            self.daq_stack.addWidget(self.takeCentralWidget())
            self.daq_stack.addWidget(panel)
            self.setCentralWidget(self.daq_stack)
            self.daq_stack.show()
            panel.changed.connect(self._daq_changed)
            panel.exit_requested.connect(self._leave_daq)
        else:
            self.daq_panel.project = self.project
            self.daq_panel.refresh()
        self._daq_docks = [d for d in self.findChildren(QDockWidget) if not d.isHidden()]
        for dock in self._daq_docks:
            dock.hide()
        self.engineering_tools.setEnabled(False)
        self.menuBar().setEnabled(False)
        self.statusBar().setEnabled(False)
        self.daq_stack.setCurrentWidget(self.daq_panel)
        self.daq_panel.show()
        return self.daq_panel

    def _daq_changed(self, applied):
        self.modified()
        if applied:
            self.invalidate()
            self.select("weld", self.project.welds[0])

    def _leave_daq(self):
        self.daq_stack.setCurrentWidget(self.agent_workspace)
        for dock in self._daq_docks:
            dock.show()
        self.engineering_tools.setEnabled(True)
        self.menuBar().setEnabled(True)
        self.statusBar().setEnabled(True)

    def set_agent_mode(self, enabled=True):
        previous_size = self.size()
        self.agent_workspace.set_active(enabled)
        if self.copilot.entry.isChecked():
            self.copilot.set_open(True, previous_size=previous_size)

    def _diagnostics(self):
        container = QWidget()
        container.setObjectName("panel")
        column = QVBoxLayout(container)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        steps = QHBoxLayout()
        steps.setContentsMargins(10, 6, 10, 6)
        self.steps = []
        for i, (name, fn) in enumerate([("工程与工件", self.cad_dialog), ("焊缝识别 / 导入", self.detect),
                                         ("工艺与枪姿", self.first_weld), ("碰撞检测与诊断", self.run_check),
                                         ("保存工程", self.save)], 1):
            b = button(f"0{i}    {name}", partial(self.guard, fn))
            b.setCheckable(True)
            steps.addWidget(b, 1)
            self.steps.append(b)
        column.addLayout(steps)
        self.timeline_panel = TimelinePanel(container)
        column.addWidget(self.timeline_panel)
        self.tabs = QTabWidget()
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(500)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["焊缝", "状态", "采样点", "路径位置", "TCP 坐标  (mm)", "干涉对象 / 位置"])
        self.table.horizontalHeader().setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.cellClicked.connect(self._locate)
        self.tabs.addTab(self.log_box, "操作日志")
        page = QWidget()
        diagnostics = QVBoxLayout(page)
        diagnostics.setContentsMargins(0, 0, 0, 0)
        diagnostics.setSpacing(0)
        self.diagnostic_bar = DiagnosisBar(self)
        diagnostics.addWidget(self.diagnostic_bar)
        diagnostics.addWidget(self.table, 1)
        self.tabs.addTab(page, "碰撞诊断")
        corner = QWidget()
        row = QHBoxLayout(corner)
        row.setContentsMargins(2, 1, 15, 1)
        self.summary = label("")
        row.addWidget(self.summary)
        self.gap_label = label("      贴合容差")
        row.addWidget(self.gap_label)
        self.gap = QDoubleSpinBox()
        self.gap.setRange(0., 100.)
        self.gap.setValue(.5)
        self.gap.setSuffix(" mm")
        row.addWidget(self.gap)
        self.tabs.setCornerWidget(corner)
        column.addWidget(self.tabs)
        self.bottom = self._dock("", container, Qt.BottomDockWidgetArea)

    def guard(self, fn):
        try:
            return fn()
        except (ValueError, OSError, RuntimeError) as exc:
            self.log(str(exc))
            QMessageBox.warning(self, "操作未完成", str(exc))

    def log(self, text):
        self.log_box.appendPlainText(f"   {datetime.now():%H:%M:%S}     {text}")
        self.statusBar().showMessage(text)

    def stage(self, n):
        for i, b in enumerate(self.steps, 1):
            b.setChecked(i == n)

    def modified(self, dirty=True):
        self.dirty = dirty
        if dirty:
            self.agent_workspace.project_changed()
        self.setWindowTitle(f"{'* ' if dirty else ''}{self.project.name}   —   WeldStudio")

    def confirm(self):
        if not self.dirty:
            return True
        answer = QMessageBox.question(self, "未保存的更改", "保存当前工程吗？",
                                      QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        return answer == QMessageBox.Discard or (answer == QMessageBox.Save and bool(self.guard(self.save)))

    def set_project(self, project, path=None, *, prepared_kin=None, prepared_geometry=None):
        if self.daq_panel is not None and self.daq_panel.worker is not None:
            self.daq_panel.close()
        geometry = ({p.id: read_geometry(p) for p in project.parts}
                    if prepared_geometry is None else prepared_geometry)
        kin = prepared_kin if prepared_kin is not None else load_arms(project)
        if len(project.robots) > 1 and not isinstance(kin, (list, tuple)):
            kin = load_arms(project)
        self.hecz_preview.select(None)
        self.station.clear()
        self.correction = self.correction_weld_ids = None
        self.operation_note.clear()
        self.project, self.path, self.geometry = project, path, geometry
        self.station.install(kin)
        self.teach_pendant.bind()
        self._station_labels()
        self.agent_workspace.project_changed()
        self.modified(False)
        self.clear_pick()
        self.invalidate()
        self.stage(3 if project.welds else 1)
        if self.station.is_dual:
            self.select("robot", project.robots[0], reset=True)
            self.log(self.station.home_summary)
        else:
            self.select("weld", project.welds[0], reset=True) if project.welds else self.select("cell", None, reset=True)

    def _station_labels(self):
        self.advanced_button.setVisible(not self.station.kin)
        self.cad_legend.setText('<font color="#1763b8">● Arm-1</font>　<font color="#0b8272">● Arm-2</font>'
                                '　<font color="#d6760c">● 不可达</font>　<font color="#788490">● 禁用</font>'
                                if self.station.is_dual else self.single_legend)
        self.reach_legend.setText('<font color="#27639e">━</font> Arm-1　<font color="#00867e">━</font> Arm-2'
                                  '　<font color="#b87630">━</font> 内死区' if self.station.is_dual
                                  else self.single_reach_legend)
        self.reach_legend.setToolTip("几何估算，仅检查静态姿态" if self.station.is_dual else cell_layout.DISCLAIMER)

    def new(self):
        if self.confirm():
            self.set_project(Project())
            self.log("已新建工程")

    def open_workcell_wizard(self):
        from .workcell_wizard import WorkcellWizardDialog
        self.wizard = WorkcellWizardDialog(self)
        self.wizard.setAttribute(Qt.WA_DeleteOnClose)
        self.wizard.open()
        return self.wizard

    def build_workcell_from_spec(self, spec=None, **options):
        from .workcell_wizard import WorkcellSpec, install_workcell, prepare_workcell
        if isinstance(spec, dict) or spec is None:
            spec = WorkcellSpec(**{**(spec or {}), **options})
        elif options:
            raise WeldError("ERR_REFERENCE", "请传入工作站配置或单独指定参数")
        return install_workcell(self, prepare_workcell(self, spec))

    def recompute_recommended_station(self, *, side=None):
        if not self.station.kin:
            raise WeldError("ERR_REFERENCE", "请先添加机械臂")
        result = cell_layout.recompute_recommended_station(self.project, self.geometry, self.station.kin,
                                                           side=side)
        self.correction = self.correction_weld_ids = None
        detail = (result["assessment"]["status"] if result.get("gantry")
                  else f"基座中心距台缘 {result['clearance_mm']:.1f} mm")
        self.log(f"已重算站位 · {detail} · {cell_layout.DISCLAIMER}")
        return self._show_workcell(result)

    def demo(self):
        if self.confirm():
            self.set_project(load_project(EXAMPLES/"demo_project.weldproj"))
            self.log("已加载内置 T 型接头。运行碰撞检测可查看挡板干涉。")

    def demo_robot(self):
        if self.confirm():
            self.set_project(load_project(EXAMPLES/"demo_mvp2_cell.weldproj"))
            self.log("已载入六轴工作站。按 F8 规划，工作角 45° 可复现干涉，68° 可避开挡板。")

    def add_arm(self):
        if self.project.robots:
            raise WeldError("ERR_PROGRAM", "工程已包含机器人")
        self.switch_to_demo_arm()

    def switch_to_demo_arm(self):
        self.station._require_single()
        from weldstudio.core.models import IDENTITY
        template = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
        cell = self.project.cell
        tcp = torch_mount(cell) if self.project.robots or tuple(cell.tcp_matrix) == IDENTITY else cell.tcp_matrix
        project = replace_arm(self.project, template.robots[0], template.assets, tcp)
        kin = load_arm(project)
        cell_layout.remount_on_gantry(project, kin)
        self.set_project(project, self.path, prepared_kin=kin)
        self.modified()
        self.log("已装配 weld6_demo。请核对基座及 TCP 后重新生成轨迹。")

    def cell_builder_dialog(self):
        if self.station.is_dual:
            return self.open_workcell_wizard()
        from .cell_builder import CellBuilderDialog
        CellBuilderDialog(self).exec()

    def robot_file_dialog(self):
        path = QFileDialog.getOpenFileName(self, "加载工作站机器人", "", "机器人 (*.hecz *.hemz)")[0]
        if path:
            self.set_workstation_robot_from_hecz(path)

    def set_workstation_robot_from_hecz(self, path, *, base_matrix=None, tcp_matrix=None):
        with Path(path).open("rb") as stream:
            data = stream.read(MAX_COMPONENT_BYTES+1)
        if len(data) > MAX_COMPONENT_BYTES:
            raise WeldError("ERR_PACKAGE", "机器人组件压缩包过大")
        # An already selected preview of these same bytes must not become a
        # second, stationary copy of the arm in its own collision scene.
        selected = self.hecz_preview.part
        if selected and selected.data == data:
            return self.promote_part_to_workstation_robot(
                selected, base_matrix=base_matrix, tcp_matrix=tcp_matrix)
        return self._mount_component(path, data, base_matrix=base_matrix, tcp_matrix=tcp_matrix)

    def promote_part_to_workstation_robot(self, part, *, base_matrix=None, tcp_matrix=None):
        if part is None or not any(p is part for p in self.project.parts):
            raise WeldError("ERR_REFERENCE", "请先选择机器人部件")
        return self._mount_component(part.name, part.data, part=part, info=self.geometry[part.id].kinematics,
                                     base_matrix=base_matrix, tcp_matrix=tcp_matrix)

    def _mount_component(self, path, data, **options):
        self.station._require_single()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            project, kin = component_station(self.project, path, data, **options)
            cell_layout.remount_on_gantry(project, kin)
            self.set_project(project, self.path, prepared_kin=kin)
        finally:
            QApplication.restoreOverrideCursor()
        self.modified()
        xyz = " / ".join(f"{x:.1f}" for x in kin.model.base_matrix[3:12:4])
        self.log(f"工作站已装配 {kin.model.name} 和焊枪    ·    基座 XYZ {xyz} mm。"
                 "请核对基座、Home 与法兰 TCP，按 F8 重新生成并检查轨迹。")
        return kin

    def open_dialog(self):
        path = QFileDialog.getOpenFileName(self, "打开工程", "", "WeldStudio (*.weldproj)")[0]
        if path and self.confirm():
            self.set_project(load_project(path), path)
            self.log(f"已打开 {path}")

    def save(self, save_as=False):
        path = self.path if not save_as else None
        if not path:
            path = QFileDialog.getSaveFileName(self, "保存工程", self.project.name+".weldproj",
                                               "WeldStudio (*.weldproj)")[0]
        if not path:
            return False
        if not str(path).lower().endswith(".weldproj"):
            path = str(path)+".weldproj"
        save_project(self.project, path)
        self.path = path
        self.modified(False)
        self.stage(5)
        self.log(f"工程已保存至 {path}")
        return True

    def cad_dialog(self):
        path = QFileDialog.getOpenFileName(
            self, "导入工件", "", "工件 (*.step *.stp *.stl *.igs *.iges *.hecz *.hemz)")[0]
        if path:
            self.add_part(path)

    def configure_stitch_gap(self):
        value, ok = QInputDialog.getDouble(self, "CAD 副本修复", "下次导入 STEP / IGES 的缝合间隙 (mm)",
                                           self.stitch_gap_mm, .0000001, 100., 7)
        if ok:
            self.stitch_gap_mm = value
            self.log(f"本次会话后续 CAD 导入缝合间隙 {value:g} mm，原件保持不变")

    def add_part(self, path):
        def progress(message):
            self.log(message)
            QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            part, geo = import_part(path, gap_mm=self.stitch_gap_mm, progress=progress)
        finally:
            QApplication.restoreOverrideCursor()
        if geo.repair and geo.repair.issues:
            self.log(f"{part.name} 存在未修复项，请修复后复检再识缝")
            for issue in geo.repair.issues:
                self.log(f"{issue.subshape} {issue.context} · {issue.reason} · {issue.advice}")
        self.geometry[part.id] = geo
        if not self.project.parts and self.project.name == "未命名工程":
            self.project.name = Path(path).stem
        self.project.parts.append(part)
        for setup in self.project.setups:
            setup.part_matrices[part.id] = part.matrix
        self.modified()
        self.invalidate()
        if self.station.kin:
            if geo.kinematics:
                self.station.rebuild()
                self.log("组件预览不参与整机规划。返回工作站后请重新扫描。")
            else:
                self.station.edited(rebuild=True)
        self.clear_pick()
        if part.format in ("hecz", "hemz") and not geo.edges:
            self.pick_mode.setCurrentIndex(1)
        self.select("part", part, reset=True)
        self.stage(2)
        if part.format in ("hecz", "hemz"):
            mesh = geo.mesh
            dims = " × ".join(f"{d:,.1f}" for d in mesh.extents)
            kind = f"{geo.kinematics.dof} 轴机器人" if self.hecz_preview.part is part else "静态装配"
            self.log(f"已导入 {part.name}    /    {kind}    {mesh.metadata['mesh_count']} 组网格")
            self.log(f"包围盒 {dims} mm    /    {len(mesh.vertices):,} 顶点    {len(mesh.faces):,} 三角面")
            self.tabs.setCurrentWidget(self.log_box)
            return
        note = f"（跳过 {geo.skipped_faces} 个退化面）" if geo.skipped_faces else ""
        self.log(f"已导入 {part.name}    /    {len(geo.solids)} 实体    {len(geo.faces)} 曲面    {len(geo.edges)} 边{note}")

    def xcaf_dialog(self):
        path = QFileDialog.getOpenFileName(self, "导入 XCAF 装配体", "", "STEP (*.step *.stp)")[0]
        if path:
            self.import_xcaf_assembly(path)

    def open_library(self):
        from .library_dialog import open_library_dialog
        return open_library_dialog(self)

    def import_xcaf_assembly(self, path):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            parts, geometry, tree = import_assembly(path)
        finally:
            QApplication.restoreOverrideCursor()
        if not self.project.parts and self.project.name == "未命名工程":
            self.project.name = tree.name
        self.project.parts.extend(parts)
        for setup in self.project.setups:
            setup.part_matrices.update({p.id: p.matrix for p in parts})
        self.geometry.update(geometry)
        self.modified()
        self.invalidate()
        self.clear_pick()
        if self.station.kin:
            self.station.edited(rebuild=True)
        self.select("part", parts[0], reset=True)
        self.stage(2)
        names = ", ".join(p.name for p in parts[:8]) + (" …" if len(parts) > 8 else "")
        skipped = sum(g.skipped_faces for g in geometry.values())
        note = f"（跳过 {skipped} 个退化面）" if skipped else ""
        self.log(f"XCAF   /   {tree.name}   ·   {len(parts)} 个叶件    {names}{note}")
        return tree

    def detect_advanced_seams(self):
        def key(w):
            return w.part_ids, tuple(sorted(tuple(round(x, 5) for x in p.xyz) for p in w.points))
        parts = [p for p in self.project.parts if p.visible]
        seams = detect_assembly_seams(parts, self.geometry, gap_tol_mm=self.gap.value(), cell=self.project.cell)
        existing = {key(w) for w in self.project.welds if not w.needs_recompute}
        new = [w for w in seams if key(w) not in existing]
        self.append_welds(new)
        if new:
            if not self.correction:
                self.operation_note.setText(f"B-Rep    ·    {len(parts)} 个部件    /    {len(new)} 条新焊缝")
            for w in new:
                closed = "闭合" if w.points[0].xyz == w.points[-1].xyz else "开放"
                self.log(f"{w.name}    {closed}交线    /    {len(w.points)} 点    /    长度 {w.length:.3f} mm")
        return new

    def open_process_library(self):
        from .process_library_dialog import ProcessLibraryDialog
        if self.station.busy:
            raise WeldError("ERR_PROGRAM", "请等待扫描完成再匹配工艺")
        dialog = ProcessLibraryDialog(self)
        try:
            dialog.exec()
            return dialog.applied
        finally:
            dialog.deleteLater()

    def start_auto_heal(self):
        return self.station.start_heal()

    def optimize_positioner(self):
        return self.station.start_positioner()

    def apply_diagnostic_action(self, action_id):
        station = self.station
        if station.busy or not station.kin:
            raise WeldError("ERR_PROGRAM", "请等待扫描完成并确认当前工作站")
        if action_id == "auto_heal":
            return self.start_auto_heal()
        if action_id in ("optimize_angles", "flip_weld"):
            target = station.target_weld()
            if target is None:
                raise WeldError("ERR_PROGRAM", "请先选择待处理的焊缝")
            self.select("weld", target)
            if action_id == "optimize_angles":
                return self.optimize_selected_weld_angles()
            return self.flip()
        if self.correction is not None:
            raise WeldError("ERR_CORRECTION", "请先核对并清除现有纠偏，再改变工件或工作站位置")
        if action_id == "recompute_station":
            return self.recompute_recommended_station()
        if action_id == "add_risers":
            return self._show_workcell(add_risers(self.project, self.geometry, station.kin))
        if action_id == "rotate_part_z90":
            part = station.target_part()
            if not part:
                raise WeldError("ERR_REFERENCE", "未找到关联工件，请先选择工件")
            self.select("part", part)
            return self.rotate_part_90(part, "z")
        raise WeldError("ERR_REFERENCE", "未知诊断动作")

    def optimize_selected_weld_angles(self):
        weld = self.active()
        if not self.station.kin or weld is None:
            raise WeldError("ERR_PROGRAM", "请在机器人工作站中选择焊缝")
        program = self.station.program
        if program and not any(s.phase == "weld" and s.weld_id == weld.id for s in program.segments):
            raise WeldError("ERR_PROGRAM", "请先为选中焊缝生成轨迹")
        solved = self.station.solved
        prior = f"{solved.status} · {len(solved.report.conflicts)} 个干涉站" if solved else "待复核"
        self.log(f"开始姿态避碰寻优    {weld.name}    {weld.work_angle_deg:g}° / {weld.travel_angle_deg:g}°   {prior}")
        return self.station.start(optimize_id=weld.id)

    def display_project(self):
        if self.correction is None:
            return self.project
        return apply_correction(self.project, self.correction, weld_ids=self.correction_weld_ids)

    def sensor_dialog(self):
        from .correction_dialog import CorrectionDialog
        if not self.project.parts and not self.project.welds:
            raise WeldError("ERR_CORRECTION", "请先导入工件或焊缝")
        CorrectionDialog(self).exec()

    def apply_sensor_correction(self, correction, *, target="*"):
        ids = None
        if target != "*":
            ids = tuple(w.id for w in self.project.welds if w.name == target)
            if len(ids) != 1:
                raise WeldError("ERR_REFERENCE", "目标焊缝不存在或名称不唯一")
        apply_correction(self.project, correction, weld_ids=ids)
        if correction.confidence <= 0:
            raise WeldError("ERR_CORRECTION", "纠偏未收敛或置信度为零")
        self.correction, self.correction_weld_ids = correction, ids
        xyz = " / ".join(f"{v:+.2f}" for v in parameters(correction)[:3])
        summary = f"{correction.method.upper()}   ΔXYZ   {xyz} mm   ·   置信度 {correction.confidence:.1%}"
        self.log(f"应用传感纠偏    {target}    {summary}")
        return self._rescan_offset(summary)

    def clear_sensor_correction(self):
        self.correction = self.correction_weld_ids = None
        self.log("已清除传感纠偏，恢复工程标称坐标")
        return self._rescan_offset("")

    def _rescan_offset(self, summary):
        self.clear_pick()
        self.invalidate()
        self.operation_note.setText(summary)
        self.properties.show_object(self.selected)
        if self.station.kin:
            self.station.rebuild()
            if self.project.welds and not self.station.is_dual:
                return self.station.start()
            if self.station.is_dual:
                self.properties.show_object(self.selected)
        self.draw(reset=True)

    def csv_dialog(self):
        path = QFileDialog.getOpenFileName(self, "导入焊缝", "", "CSV (*.csv)")[0]
        if path:
            self.append_welds(read_csv(path, self.project))

    def export_robot_program(self, path, plugin_id="fanuc_ls", **options):
        return export_dialog.write_program(self, path, plugin_id, **options)

    def export_process_report(self, path, fmt=None, *, allow_unsafe=False):
        if allow_unsafe is not False:
            raise WeldError("ERR_EXPORT_UNSAFE", "桌面端仅允许导出已通过复验的报表")
        return export_dialog.write_report(self, path, fmt)

    def export_dialog(self):
        if not self.project.welds:
            raise WeldError("ERR_INVALID_CSV", "请先创建焊缝")
        path = QFileDialog.getSaveFileName(self, "导出焊缝", "welds.csv", "CSV (*.csv)")[0]
        if path:
            write_csv(path, self.project.welds)
            self.log(f"已导出 {path}")

    def _setup_changed(self, message):
        self.correction = self.correction_weld_ids = None
        self.station.last_optimization = None
        self.clear_pick()
        self.hecz_preview.select(None)
        self.selected = ("welds_root", None)
        self.invalidate()
        if self.station.kin:
            self.station.rebuild()
            if self.station.is_dual:
                self.summary.setText(self.station.home_summary)
        self.properties.show_object(self.selected)
        self.modified()
        self.draw(reset=True)
        item = setups.active_setup(self.project)
        if item:
            message += f"    ·    {item.name}    ·    {len(item.weld_ids)} 条    ·    {item.flip_note}"
        self.log(message)

    def auto_split_double_sided_setups(self):
        if not self.project.welds:
            raise WeldError("ERR_PROGRAM", "请先识别或创建焊缝")
        items = setups.auto_split_double_sided_setups(self.project, self.geometry)
        self.project.setups = items
        self.project.active_setup_id = None
        setups.activate_setup(self.project, items[0].id)
        summary = "    /    ".join(f"{s.id}  {len(s.weld_ids)} 条" for s in items)
        self._setup_changed("已拆分装夹工步    "+summary)
        if len(items) > 1:
            self.log(items[1].name+"    "+items[1].flip_note)
        return items

    def auto_split_yaw180_setups(self):
        analysis = setups.auto_split_yaw180_setups(self.project, self.geometry, self.station.kin, details=True)
        self.project.setups = analysis.setups
        self.project.active_setup_id = None
        setups.activate_setup(self.project, "YAW1")
        self._setup_changed(analysis.summary)
        self.log(analysis.setups[1].flip_note)
        if analysis.uncovered:
            self.log("两侧未覆盖    /    "+"\n".join(
                f"{w.name}    {analysis.uncovered[w.id]}" for w in self.project.welds if w.id in analysis.uncovered))
        return analysis.setups

    def activate_setup(self, setup_id):
        item = setups.activate_setup(self.project, setup_id)
        self._setup_changed("已切换装夹工步，原纠偏与求解已清除")
        return item

    def assign_welds_to_setup(self, welds, target_setup_id):
        targets = self._selected_welds() if welds is None else welds
        if isinstance(targets, str) or hasattr(targets, "id"):
            targets = [targets]
        ids = [self._project_weld(w).id for w in targets]
        item = setups.assign_welds_to_setup(self.project, ids, target_setup_id)
        self._setup_changed(f"已将 {len(set(ids))} 条焊缝移至 {item.name}")
        return item

    def create_custom_setup(self, name=None, *, setup_id=None, flip_note=""):
        if name is None:
            name, ok = QInputDialog.getText(self, "新建装夹工步", "工步名称")
            if not ok:
                return
            flip_note, ok = QInputDialog.getText(self, "新建装夹工步", "装夹说明（可选）")
            if not ok:
                return
        item = setups.create_custom_setup(self.project, name, setup_id=setup_id, flip_note=flip_note)
        self._setup_changed(f"已记录 {item.name} 的工件位姿，可右键移入焊缝")
        return item

    def delete_setup(self, setup_id=None):
        if setup_id is None:
            item = setups.active_setup(self.project)
            if not item:
                return
            if QMessageBox.question(self, "删除工步", f"删除 {item.name}？焊缝将保留并移至剩余工步。",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            setup_id = item.id
        next_item = setups.delete_setup(self.project, setup_id)
        self._setup_changed(f"已删除 {setup_id}" if next_item else "已清空工步，恢复普通焊接模式")
        return next_item

    def _switch_setup(self):
        key = self.setup_combo.currentData()
        if key and key != self.project.active_setup_id:
            if self.guard(lambda: self.activate_setup(key)) is None:
                self._refresh_setup_combo()

    def _refresh_setup_combo(self):
        with QSignalBlocker(self.setup_combo):
            self.setup_combo.clear()
            for s in self.project.setups:
                self.setup_combo.addItem(f"{s.name}   ·   {len(s.weld_ids)} 条", s.id)
            self.setup_combo.setCurrentIndex(self.setup_combo.findData(self.project.active_setup_id))
            self.setup_combo.setVisible(bool(self.project.setups))
        item = setups.active_setup(self.project)
        self.setup_combo.setToolTip(item.flip_note if item else "")
        self.actions_by_key["delete_setup"].setEnabled(item is not None)

    def append_welds(self, welds):
        if not welds:
            self.log("未发现可新增的角焊缝。请检查实体、显隐和贴合容差。")
            return
        used = {w.name for w in self.project.welds}
        for w in welds:
            count = len(used)+1
            while w.name in used:
                w.name = f"W{count:03}"
                count += 1
            used.add(w.name)
            self.project.welds.append(w)
            if self.project.setups:
                (setups.active_setup(self.project) or self.project.setups[0]).weld_ids.append(w.id)
        self.clear_pick()
        self.modified()
        self.invalidate()
        if self.station.kin:
            self.station.rebuild()
            if not self.station.is_dual:
                self.station.generate()
        self.select("weld", welds[0], reset=True)
        self.stage(3)
        self.log(f"新增 {len(welds)} 条焊缝    /    总长 {sum(w.length for w in welds):.2f} mm    /    可在右侧配置枪姿与工艺")

    def detect(self):
        def key(w):
            return w.part_id, tuple(sorted(tuple(round(v, 5) for v in p.xyz) for p in w.points))
        existing = {key(w) for w in self.project.welds}
        welds = []
        for part in self.project.parts:
            if part.visible:
                candidates = detect_fillets(self.geometry[part.id], part, self.gap.value(), cell=self.project.cell)
                welds.extend(w for w in candidates if key(w) not in existing)
        self.append_welds(sorted(welds, key=lambda w: w.points[0].xyz[1]))

    def _mode(self, i):
        self.viewport.pick_mode = "face" if i else "edge"
        self.clear_pick()
        self.draw()

    def clear_pick(self):
        self.viewport.selection = None
        self.create_button.setEnabled(False)
        self.align_face_button.setEnabled(False)

    def _picked(self, pid, kind, key):
        if self.agent_workspace.worker:
            return
        self.create_button.setEnabled(kind == "edge")
        self.align_face_button.setEnabled(kind == "face")
        part = next(p for p in self.project.parts if p.id == pid)
        self.select("part", part)
        geo = self.geometry[pid]
        info = (f"边 E{key}" if kind == "edge" else
                f"面 F{key} · {geo.faces[key].kind if geo.faces else '网格三角形'}")
        self.log(f"{part.name}   /   选中{info}")

    def _weld_picked(self, wid):
        if self.agent_workspace.worker:
            self.agent_workspace.pick_preview(wid)
            return
        weld = next((w for w in self.project.welds if w.id == wid), None)
        if weld is None:
            return
        self.clear_pick()
        self.select("weld", weld)
        info = self.classifications.get(weld.id) or classify_weld(weld, all_welds=self.project.welds)
        groove = weld.points[len(weld.points)//2].groove_angle_deg if weld.points else 90.
        state = " (已禁用)" if not weld.enabled else ""
        self.log(f"3D 选中焊缝   {weld.name} · {info.display_label} · 长度 {weld.length:.1f} mm · 坡口角 {groove:.1f}°{state}")

    def create_selected(self):
        selection = self.viewport.selection
        if not selection or selection[1] != "edge":
            self.log("请在拾取边模式下单击可见边界")
            return
        pid, _, eid = selection
        part = next(p for p in self.project.parts if p.id == pid)
        weld = from_edge(part, self.geometry[pid], eid, f"W{len(self.project.welds)+1:03}", self.project.cell)
        self.append_welds([weld])

    def active(self):
        return self.selected[1] if self.selected[0] == "weld" else None

    def first_weld(self):
        if self.project.welds:
            self.select("weld", self.project.welds[0])
        else:
            self.select("cell", None)
        self.stage(3)

    def _edited_welds(self, originals, replacements):
        ids = {w.id for w in originals}
        others = [w for w in self.project.welds if w.id not in ids]
        names = {w.name for w in others}
        for weld in replacements:
            if weld.name in names:
                raise WeldError("ERR_WELD_EDIT", "焊缝名称重复，请先修改名称")
            names.add(weld.name)
        index = next(i for i, w in enumerate(self.project.welds) if w.id in ids)
        others[index:index] = replacements
        if self.project.setups:
            owners = [s for s in self.project.setups if ids.intersection(s.weld_ids)]
            if len(owners) != 1:
                raise WeldError("ERR_WELD_EDIT", "请先将焊缝移至同一装夹工步再合并")
            order = owners[0].weld_ids
            first = next(i for i, key in enumerate(order) if key in ids)
            order[:] = [key for key in order if key not in ids]
            order[first:first] = [w.id for w in replacements]
        self.project.welds[:] = others
        self.project.programs[:] = [p for p in self.project.programs if not any(
            s.weld_id in ids for s in p.segments)]
        if ids.intersection(self.correction_weld_ids or ()):
            self.correction = self.correction_weld_ids = None
            self.log("目标焊缝已替换，已清除局部纠偏。")
        self.modified()
        self.invalidate()
        if self.station.kin:
            self.station.rebuild()
        self.select("weld", replacements[0])
        self.log("更新焊缝    "+"    /    ".join(f"{w.name}   {w.length:.3f} mm" for w in replacements))

    def split_selected_weld(self, distance_mm=None, *, fraction=None, names=None):
        weld = self.active()
        pair = split_weld(weld, distance_mm, fraction=fraction, names=names)
        self._edited_welds([weld], pair)
        return pair

    def trim_selected_weld(self, start_mm=0., end_mm=0.):
        weld = self.active()
        trimmed = trim_weld(weld, start_mm, end_mm)
        self._edited_welds([weld], [trimmed])
        return trimmed

    def join_selected_welds(self, second, *, max_gap_mm=5., max_angle_deg=35., name=None):
        weld = self.active()
        if isinstance(second, str):
            second = next((s for s in self.project.welds if s.id == second or s.name == second), None)
        if not any(second is s for s in self.project.welds):
            raise WeldError("ERR_WELD_EDIT", "请选择同一工程的另一条焊缝")
        joined = join_welds(weld, second, max_gap_mm=max_gap_mm, max_angle_deg=max_angle_deg, name=name)
        self._edited_welds([weld, second], [joined])
        return joined

    def flip(self):
        if self.active():
            self.active().flip()
            self.geometry_changed()
            self.properties.show_object(self.selected)
            self.log("已翻转行走方向")

    def _selected_welds(self):
        picked = []
        seen = set()

        def push(w):
            if w.id not in seen:
                seen.add(w.id)
                picked.append(w)

        for item in self.tree.selectedItems():
            ref = getattr(item, "model_ref", None)
            if not ref:
                continue
            kind, target = ref
            if kind == "weld":
                push(target)
            elif kind == "weld_group":
                for w in self.project.welds:
                    if w.group == target:
                        push(w)
            elif kind == "welds_root":
                for w in self.project.welds:
                    push(w)
        if not picked and not self.tree.selectedItems() and self.active():
            push(self.active())
        return picked

    def remove_weld(self, welds=None):
        targets = list(welds) if welds is not None else self._selected_welds()
        if not targets:
            self.log("请先在左侧工程树选中要删除的焊缝或焊缝分组")
            return 0
        ids = {w.id for w in targets}
        if self.correction_weld_ids and ids.intersection(self.correction_weld_ids):
            self.correction = self.correction_weld_ids = None
            self.operation_note.clear()
            self.log("目标焊缝已删除，已清除局部纠偏")
        for setup in self.project.setups:
            setup.weld_ids[:] = [key for key in setup.weld_ids if key not in ids]
        self.project.welds[:] = [w for w in self.project.welds if w.id not in ids]
        self.project.programs[:] = [p for p in self.project.programs
                                   if not any(s.weld_id in ids for s in p.segments)]
        self.modified()
        self.invalidate()
        if self.station.kin:
            self.station.rebuild()
        self.first_weld()
        self.log(f"已删除 {len(ids)} 条焊缝（剩余 {len(self.project.welds)} 条）")
        return len(ids)

    def clear_welds(self):
        if not self.project.welds:
            self.log("当前工程没有可清空的焊缝")
            return 0
        return self.remove_weld(list(self.project.welds))

    def _selected_by_kind(self, kind, root_kind=None, all_items=()):
        picked = []
        seen = set()

        def push(obj):
            oid = getattr(obj, "id", id(obj))
            if oid not in seen:
                seen.add(oid)
                picked.append(obj)

        for item in self.tree.selectedItems():
            ref = getattr(item, "model_ref", None)
            if not ref:
                continue
            if ref[0] == kind and ref[1] is not None:
                push(ref[1])
            elif root_kind and ref[0] == root_kind:
                for obj in all_items:
                    push(obj)
        if not picked and not self.tree.selectedItems() and self.selected[0] == kind and self.selected[1] is not None:
            push(self.selected[1])
        return picked

    def _selected_parts(self):
        return self._selected_by_kind("part", "parts_root", self.project.parts)

    def _selected_fixtures(self):
        return self._selected_by_kind("fixture", "fixtures_root", self.project.fixtures)

    def _selected_positioners(self):
        return self._selected_by_kind("positioner")

    def _selected_robots(self):
        picked = self._selected_by_kind("robot")
        for r in self._selected_by_kind("station_robot"):
            if all(x.id != r.id for x in picked):
                picked.append(r)
        return picked

    def _cleanup_unused_assets(self):
        # A URDF may reference shared meshes and textures outside its own directory.
        used = {f.envelope["path"] for f in self.project.fixtures if "path" in f.envelope}
        for robot in self.project.robots:
            path = robot.urdf_file
            used.add(path)
            if path.lower().endswith(".urdf"):
                used.update(validate_urdf(path, self.project.assets[path], self.project.assets))
        for key in self.project.assets.keys() - used:
            del self.project.assets[key]

    def remove_part(self, parts=None):
        targets = list(parts) if parts is not None else self._selected_parts()
        if not targets:
            self.log("请先在左侧工程树选中要删除的 CAD 部件")
            return 0
        part_ids = {p.id for p in targets}
        if self.hecz_preview.part and self.hecz_preview.part.id in part_ids:
            self.hecz_preview.select(None)
        removed_weld_ids = {
            w.id for w in self.project.welds
            if w.part_id in part_ids or part_ids.intersection(w.part_ids)
        }
        if removed_weld_ids:
            self.project.welds[:] = [w for w in self.project.welds if w.id not in removed_weld_ids]
            for setup in self.project.setups:
                setup.weld_ids[:] = [wid for wid in setup.weld_ids if wid not in removed_weld_ids]
            self.project.programs[:] = [
                p for p in self.project.programs
                if not any(s.weld_id in removed_weld_ids for s in p.segments)
            ]
        for setup in self.project.setups:
            for pid in part_ids:
                setup.part_matrices.pop(pid, None)
        for fixture in self.project.fixtures:
            if fixture.holds:
                fixture.holds = tuple(pid for pid in fixture.holds if pid not in part_ids)
        self.project.parts[:] = [p for p in self.project.parts if p.id not in part_ids]
        for pid in part_ids:
            self.geometry.pop(pid, None)
        if not self.project.parts:
            self.project.setups.clear()
            self.project.active_setup_id = None
        self.station.last_optimization = None
        if self.correction is not None:
            self.correction = self.correction_weld_ids = None
            self.operation_note.clear()
        if ((self.selected[0] == "part" and self.selected[1].id in part_ids) or
                (self.selected[0] == "weld" and self.selected[1].id in removed_weld_ids)):
            self.selected = ("part", self.project.parts[0]) if self.project.parts else ("cell", None)
        self.clear_pick()
        self.modified()
        self.invalidate()
        if self.station.kin:
            self.station.rebuild()
        self.properties.show_object(self.selected)
        self.draw(reset=True)
        self.log(f"已删除 {len(part_ids)} 个 CAD 部件"
                 f"（同步清理 {len(removed_weld_ids)} 条关联焊缝，剩余 {len(self.project.parts)} 个部件）")
        return len(part_ids)

    def clear_parts(self):
        if not self.project.parts:
            self.log("当前工程没有可清空的 CAD 部件")
            return 0
        return self.remove_part(list(self.project.parts))

    def remove_fixture(self, fixtures=None):
        targets = list(fixtures) if fixtures is not None else self._selected_fixtures()
        if not targets:
            self.log("请先在左侧工程树选中要删除的平台或夹具")
            return 0
        fids = {f.id for f in targets}
        self.project.fixtures[:] = [f for f in self.project.fixtures if f.id not in fids]
        # A saved rotary target is invalid if the workholding fixture was removed.
        from weldstudio.trajectory.program import cell_mounts
        mounts = cell_mounts(self.project)
        parts = {w.id: w.part_id for w in self.project.welds}
        self.project.programs[:] = [
            p for p in self.project.programs
            if all(mounts.get(parts.get(s.weld_id)) == axis
                   for s in p.segments for axis in s.positioner_targets)
        ]
        self.station.last_optimization = None
        self._cleanup_unused_assets()
        if self.selected[0] == "fixture" and self.selected[1].id in fids:
            self.selected = ("cell", None)
        self.clear_pick()
        self.modified()
        self.invalidate()
        if self.station.kin:
            self.station.rebuild()
        self.properties.show_object(self.selected)
        self.draw(reset=True)
        self.log(f"已删除 {len(fids)} 个平台/夹具（剩余 {len(self.project.fixtures)} 个）")
        return len(fids)

    def clear_fixtures(self):
        if not self.project.fixtures:
            self.log("当前工程没有可清空的平台或夹具")
            return 0
        return self.remove_fixture(list(self.project.fixtures))

    def remove_positioner(self, positioners=None):
        targets = list(positioners) if positioners is not None else self._selected_positioners()
        if not targets:
            self.log("请先在左侧工程树选中要删除的变位机或导轨")
            return 0
        pids = {p.id for p in targets}
        # Stop playback while the old carrier/actor maps still describe the project.
        self.station.clear()
        self.station.view = None
        self.station.last_optimization = None
        self.project.positioners[:] = [p for p in self.project.positioners if p.id not in pids]
        self.project.programs.clear()
        for pid in pids:
            self.station.axes.pop(pid, None)
        if self.selected[0] == "positioner" and self.selected[1].id in pids:
            self.selected = ("cell", None)
        self.clear_pick()
        self.modified()
        self.invalidate()
        if self.station.kin:
            self.station.rebuild()
        self.properties.show_object(self.selected)
        self.draw(reset=True)
        from weldstudio.trajectory.positioner_opt import workpiece_positioner
        self.diagnostic_bar.positioner_button.setVisible(
            bool(self.station.kin) and not self.station.is_dual and workpiece_positioner(self.project) is not None)
        self.log(f"已删除 {len(pids)} 个变位机/导轨（剩余 {len(self.project.positioners)} 个）")
        return len(pids)

    def remove_robot(self, robots=None):
        targets = list(robots) if robots is not None else self._selected_robots()
        if not targets:
            if robots is None and len(self.project.robots) == 1:
                targets = list(self.project.robots)
            else:
                self.log("请先在左侧工程树选中要删除的机器人")
                return 0
        rids = {r.id for r in targets}
        self.project.robots[:] = [r for r in self.project.robots if r.id not in rids]
        removed_axes = {p.id for p in self.project.positioners if p.carries_robot in rids or p.parent in rids}
        self.project.positioners[:] = [p for p in self.project.positioners if p.id not in removed_axes]
        self.project.programs[:] = [
            p for p in self.project.programs if p.robot_id not in rids
            and not any(removed_axes.intersection(s.positioner_targets) for s in p.segments)
        ]
        for w in self.project.welds:
            if w.robot_id in rids:
                w.robot_id = None
        self._cleanup_unused_assets()
        self.correction = self.correction_weld_ids = None
        self.operation_note.clear()
        self.clear_pick()
        if self.project.robots:
            remaining = load_arms(self.project)
            self.station.install(remaining)
        else:
            self.station.install(None)
        self._station_labels()
        self.selected = ("cell", None)
        self.modified()
        self.invalidate()
        self.properties.show_object(self.selected)
        self.draw(reset=True)
        self.log(f"已移除 {len(rids)} 台机器人（当前剩余 {len(self.project.robots)} 台）")
        return len(rids)

    def clear_workstation(self, *, keep_parts=True):
        had_station = bool(self.project.robots or self.project.fixtures or self.project.positioners)
        had_parts = bool(self.project.parts or self.project.welds)
        if not had_station and (keep_parts or not had_parts):
            self.log("当前工作站已为空")
            return False
        self.hecz_preview.select(None)
        self.project.robots.clear()
        self.project.positioners.clear()
        self.project.fixtures.clear()
        self.project.programs.clear()
        self.project.assets.clear()
        for w in self.project.welds:
            w.robot_id = None
        if not keep_parts:
            self.project.parts.clear()
            self.geometry.clear()
            self.project.welds.clear()
            self.project.setups.clear()
            self.project.active_setup_id = None
        self.correction = self.correction_weld_ids = None
        self.operation_note.clear()
        self.clear_pick()
        self.station.install(None)
        self._station_labels()
        self.selected = ("part", self.project.parts[0]) if (keep_parts and self.project.parts) else ("cell", None)
        self.modified()
        self.invalidate()
        self.properties.show_object(self.selected)
        self.draw(reset=True)
        self.log("已清空工作站（已移除机器人、平台与夹具，保留现有 CAD 工件与焊缝）"
                 if keep_parts else "已彻底清空工作区（已移除全部工作站对象、CAD 部件与焊缝）")
        return True

    def delete_selected(self):
        if not self.tree.selectedItems():
            self.log("请先在左侧工程树选中要删除的对象")
            return 0
        if self._selected_welds():
            return self.remove_weld()
        if self._selected_parts():
            return self.remove_part()
        if self._selected_fixtures():
            return self.remove_fixture()
        if self._selected_positioners():
            return self.remove_positioner()
        if self._selected_robots():
            return self.remove_robot()
        if self.selected[0] == "station_root" and any(
                it.model_ref == self.selected for it in self.tree.selectedItems()):
            return self.clear_workstation(keep_parts=True)
        self.log("请先在左侧工程树选中要删除的焊缝、CAD 部件或工作站对象")
        return 0

    def _project_weld(self, weld=None):
        target = weld if weld is not None else self.active()
        uid = getattr(target, "id", target)
        for w in self.project.welds:
            if w.id == uid:
                return w
        raise WeldError("ERR_PROGRAM", "请先选择当前工程中的焊缝")

    def _refresh_welds(self, rebuild=False, update_checks=False):
        self.modified()
        self.invalidate(refresh_tree=not update_checks)
        if update_checks:
            # itemChanged runs inside QTreeWidgetItem.setData. Destroying
            # the emitting item here would leave Qt with a dangling pointer.
            with QSignalBlocker(self.tree):
                self._update_weld_items()
                if self.station.kin and not self.station.is_dual and not self.station.program:
                    self.program_root.takeChildren()
                    self.program_root.setText(0, "轨迹程序   ·   0")
                    self.program_root.setToolTip(0, self.program_root.text(0))
        if rebuild and self.station.kin:
            self.station.rebuild()
        self.properties.show_object(self.selected)
        self.draw()

    def set_weld_enabled(self, weld, enabled):
        items = weld if isinstance(weld, (list, tuple)) else [weld]
        targets = [self._project_weld(w) for w in items]
        setup = setups.active_setup(self.project)
        if setup and enabled:
            allowed = set(setup.weld_ids)
            targets = [w for w in targets if w.id in allowed]
            if not targets:
                with QSignalBlocker(self.tree):
                    self._update_weld_items()
                self.log("其他工步焊缝不可直接启用，请先切换工步或右键移至当前工步")
                return 0
        changed = {w.id for w in targets if w.enabled != bool(enabled)}
        if not changed:
            return 0
        for w in targets:
            w.enabled = bool(enabled)
        # Re-enabling must also invalidate programs compiled without this seam.
        self.project.programs[:] = [p for p in self.project.programs if not any(
            s.weld_id in changed or (enabled and s.phase == "weld") for s in p.segments)]
        self._refresh_welds(rebuild=True, update_checks=True)
        count = sum(w.enabled for w in self.project.welds)
        self.log(f"已{'启用' if enabled else '禁用'} {len(changed)} 条焊缝    ·    参与规划 {count} 条，旧求解已清除")
        return len(changed)

    def focus_weld(self, weld=None):
        target = self._project_weld(weld)
        if target is not self.active():
            self.select("weld", target)
        if not self.viewport.show_paths:
            self.actions_by_key["show_paths"].setChecked(True)
        displayed = next(w for w in self.display_project().welds if w.id == target.id)
        return self.viewport.focus_weld(displayed)

    def apply_process_to_same_position(self, weld=None):
        source = self._project_weld(weld)
        position = classify_weld(source)
        targets = [w for w in self.project.welds if classify_weld(w).position_code == position.position_code]
        setting = process_for(self.project, source)
        if self.station.has_coordination(targets):
            raise WeldError("ERR_SYNC", "请先关闭联动再批量替换工艺")
        work, travel = source.work_angle_deg, source.travel_angle_deg
        for target in targets:
            for spec in setting.passes:
                try:
                    validate_pass(asdict(spec), work, travel)
                except WeldError as exc:
                    self.log(f"{target.name} 的 {spec.name} 校验失败，未套用工艺。{exc}")
                    raise
        for target in targets:
            target.settings["weld_process"] = setting.name
            target.work_angle_deg, target.travel_angle_deg = work, travel
        self.station.sync_process(targets, passes_changed=True)
        self._refresh_welds()
        self.log(f"{source.name} · {position.display_label}    工艺「{setting.name}」已应用至同位置 {len(targets)} 条"
                 f"    工作角 {work:g}°，行走角 {travel:g}°    ·    "+"、".join(w.name for w in targets))
        return targets

    def refresh_dual_assignment(self, strategy=None, *, reason=""):
        if not self.station.is_dual:
            raise WeldError("ERR_PROGRAM", "请先建立双臂工作站")
        if self.station.busy or self.station.dual_solved:
            self.station.clear()
        result = self.station.assign_dual(strategy)
        with QSignalBlocker(self.tree):
            self._update_weld_items()
        if self.selected[0] in ("weld", "weld_group", "welds_root"):
            self.properties.show_object(self.selected)
        self.draw()
        if reason:
            self.log(reason+"    "+result.summary_zh)
            for warning in result.warnings:
                self.log("归属告警    "+warning)
        return result

    def set_dual_assignment_strategy(self, strategy: str) -> DualAssignmentResult:
        return self.refresh_dual_assignment(strategy, reason="双臂分配")

    def assign_welds_to_robot(self, welds=None, robot_id: str | None = None) -> DualAssignmentResult:
        if not self.station.is_dual:
            raise WeldError("ERR_PROGRAM", "请先建立双臂工作站")
        ids = self.station.robot_order
        if robot_id is not None and robot_id not in ids:
            raise WeldError("ERR_REFERENCE", "目标机器人不在当前工作站")
        if welds is None:
            welds = self._selected_welds()
        elif isinstance(welds, str) or hasattr(welds, "points"):
            welds = [welds]
        targets = {w.id: w for w in map(self._project_weld, welds)}
        changed = [w for w in targets.values() if w.robot_id != robot_id]
        for w in changed:
            w.robot_id = robot_id
        if changed:
            self.modified()
        action = f"指派给 Arm-{ids.index(robot_id)+1}" if robot_id else "恢复自动分配"
        return self.refresh_dual_assignment(reason=f"{len(targets)} 条{action}")

    def sequence_welds(self, strategy="shortest_travel", allow_flip=True):
        result = order_welds(self.project.welds, strategy=strategy, allow_flip=allow_flip)
        if not result.enabled_count:
            raise WeldError("ERR_PROGRAM", "请先启用至少一条焊缝")
        apply_weld_order(self.project, result)
        self._refresh_welds(rebuild=True)
        self.log(result.summary_zh)
        return result

    def similar_welds(self, weld=None, *, mode="same_size_and_type"):
        source = self._project_weld(weld)
        return find_similar_welds(source, self.project.welds, self.classifications, mode=mode)

    def select_similar_welds(self, weld=None, *, mode="same_size_and_type"):
        source = self._project_weld(weld)
        matches = self.similar_welds(source, mode=mode)
        with QSignalBlocker(self.tree):
            self.tree.clearSelection()
            first_item = self.weld_items.get(source.id) or next(
                (self.weld_items[w.id] for w in matches if w.id in self.weld_items), None)
            if first_item is not None:
                self.tree.setCurrentItem(first_item)
            for w in matches:
                it = self.weld_items.get(w.id)
                if it is not None:
                    it.setSelected(True)
            if first_item is not None:
                self.tree.scrollToItem(first_item, QAbstractItemView.PositionAtCenter)
        self.actions_by_key["delete"].setEnabled(bool(matches))
        self.log(f"已在候选列表选中同类焊缝 {len(matches)} 条（参考 {source.name} · {source.length:.1f} mm）")
        return matches

    def set_similar_welds_enabled(self, weld=None, enabled=False, *, mode="same_size_and_type"):
        source = self._project_weld(weld)
        matches = self.similar_welds(source, mode=mode)
        changed = self.set_weld_enabled(matches, enabled)
        labels = {
            "same_size_and_type": "同尺寸同类",
            "same_length": "同尺寸",
            "same_position_and_size": "同焊位同尺寸",
            "same_position": "同焊位",
            "end_wrap": "端面包角",
        }
        tag = labels.get(mode, mode)
        self.log(f"批量{'启用' if enabled else '取消'}{tag}焊缝   ·   命中 {len(matches)} 条（变更 {changed} 条）"
                 f"   ·   参考 {source.name} ({source.length:.1f} mm)")
        return matches

    def remove_similar_welds(self, weld=None, *, mode="same_size_and_type"):
        source = self._project_weld(weld)
        matches = self.similar_welds(source, mode=mode)
        return self.remove_weld(matches)

    def _tree_menu(self, pos):
        item = self.tree.itemAt(pos)
        if item is None:
            return
        ref = getattr(item, "model_ref", None)
        if not ref:
            return
        if not item.isSelected():
            self.tree.setCurrentItem(item)
        kind = ref[0]
        if kind in ("part", "parts_root"):
            menu = QMenu(self)
            parts = self._selected_parts()
            if parts:
                if len(parts) == 1:
                    p = parts[0]
                    act_vis = menu.addAction("隐藏部件" if p.visible else "显示部件")
                    act_vis.triggered.connect(lambda: self.guard(lambda: self.visible(p, not p.visible)))
                    act_flat = menu.addAction("一键自动放平贴台（消除倾角）")
                    act_flat.triggered.connect(lambda: self.guard(lambda: self.auto_lay_flat([p])))
                    act_center = menu.addAction("一键居中落台")
                    act_center.triggered.connect(lambda: self.guard(lambda: self.center_on_table([p])))
                    menu.addSeparator()
                lbl = f"删除所选 CAD 部件（{len(parts)} 个）" if len(parts) > 1 else f"删除 CAD 部件 {parts[0].name}"
                act_del = menu.addAction(icon("trash", "#bc2439"), lbl)
                act_del.triggered.connect(lambda: self.guard(lambda: self.remove_part(parts)))
            if self.project.parts:
                menu.addSeparator()
                act_clear = menu.addAction(icon("trash", "#bc2439"), f"清空全部 CAD 部件（{len(self.project.parts)} 个）")
                act_clear.triggered.connect(lambda: self.guard(self.clear_parts))
            if not menu.isEmpty():
                menu.exec(self.tree.viewport().mapToGlobal(pos))
            return
        if kind in ("station_root", "robot", "station_robot", "positioner", "fixture", "fixtures_root"):
            menu = QMenu(self)
            if kind in ("fixture", "fixtures_root"):
                fixtures = self._selected_fixtures()
                if fixtures:
                    lbl = (f"删除所选平台/夹具（{len(fixtures)} 个）" if len(fixtures) > 1
                           else f"删除平台/夹具 {fixtures[0].name}")
                    act = menu.addAction(icon("trash", "#bc2439"), lbl)
                    act.triggered.connect(lambda: self.guard(lambda: self.remove_fixture(fixtures)))
            elif kind == "positioner":
                positioners = self._selected_positioners()
                if positioners:
                    lbl = f"删除变位机/导轨 {positioners[0].name or positioners[0].id}"
                    act = menu.addAction(icon("trash", "#bc2439"), lbl)
                    act.triggered.connect(lambda: self.guard(lambda: self.remove_positioner(positioners)))
            elif kind in ("robot", "station_robot"):
                robots = self._selected_robots()
                if robots:
                    lbl = f"移除机器人 {robots[0].name}"
                    act = menu.addAction(icon("trash", "#bc2439"), lbl)
                    act.triggered.connect(lambda: self.guard(lambda: self.remove_robot(robots)))
            if self.project.fixtures:
                menu.addSeparator()
                act_cf = menu.addAction(icon("trash", "#bc2439"), f"清空全部平台与夹具（{len(self.project.fixtures)} 个）")
                act_cf.triggered.connect(lambda: self.guard(self.clear_fixtures))
            if self.project.robots or self.project.fixtures or self.project.positioners:
                menu.addSeparator()
                act_cw = menu.addAction(icon("trash", "#bc2439"), "清空工作站（移除机器人与平台，保留工件）")
                act_cw.triggered.connect(lambda: self.guard(lambda: self.clear_workstation(keep_parts=True)))
                act_all = menu.addAction(icon("trash", "#bc2439"), "清空全部工作区（工作站 + 全部工件）")
                act_all.triggered.connect(lambda: self.guard(lambda: self.clear_workstation(keep_parts=False)))
            if not menu.isEmpty():
                menu.exec(self.tree.viewport().mapToGlobal(pos))
            return
        if kind not in ("weld", "weld_group", "welds_root"):
            return
        menu = QMenu(self)
        targets = self._selected_welds()
        if targets:
            if self.project.setups:
                move = QMenu("移至工步", menu)
                menu.addMenu(move)
                for setup in self.project.setups:
                    act = move.addAction(setup.name)
                    act.setEnabled(any(w.id not in setup.weld_ids for w in targets))
                    act.triggered.connect(lambda checked=False, key=setup.id: self.guard(
                        lambda: self.assign_welds_to_setup(targets, key)))
                menu.addSeparator()
            for state, title in ((True, "启用所选焊缝"), (False, "禁用所选焊缝")):
                toggle = menu.addAction(title)
                toggle.setEnabled(any(w.enabled != state for w in targets))
                toggle.triggered.connect(lambda checked=False, value=state: self.set_weld_enabled(targets, value))
            if self.station.is_dual:
                menu.addSeparator()
                for i, robot in enumerate(self.project.robots, 1):
                    menu.addAction(f"指派给 Arm-{i}", partial(self.assign_welds_to_robot, targets, robot.id))
                menu.addAction("恢复自动分配", partial(self.assign_welds_to_robot, targets, None))
                menu.addSeparator()
            if len(targets) == 1:
                src = targets[0]
                menu.addAction("聚焦焊缝", lambda: self.focus_weld(src))
                menu.addAction("应用工艺至同位置焊缝",
                               lambda: self.guard(lambda: self.apply_process_to_same_position(src)))
                same_type = self.similar_welds(src, mode="same_size_and_type")
                same_len = self.similar_welds(src, mode="same_length")
                same_pos = self.similar_welds(src, mode="same_position")
                batch = menu.addMenu(f"同类候选批量操作（同尺寸同类 {len(same_type)} 条）")
                act_off = batch.addAction(f"一键取消（禁用）同尺寸同类（{len(same_type)} 条）")
                act_off.setEnabled(any(w.enabled for w in same_type))
                act_off.triggered.connect(
                    lambda checked=False: self.guard(lambda: self.set_similar_welds_enabled(src, False, mode="same_size_and_type")))
                act_on = batch.addAction(f"一键恢复（启用）同尺寸同类（{len(same_type)} 条）")
                act_on.setEnabled(any(not w.enabled for w in same_type))
                act_on.triggered.connect(
                    lambda checked=False: self.guard(lambda: self.set_similar_welds_enabled(src, True, mode="same_size_and_type")))
                act_len = batch.addAction(f"一键取消（禁用）同尺寸全部（{len(same_len)} 条）")
                act_len.setEnabled(any(w.enabled for w in same_len))
                act_len.triggered.connect(
                    lambda checked=False: self.guard(lambda: self.set_similar_welds_enabled(src, False, mode="same_length")))
                pos_name = self.classifications[src.id].position_name
                act_pos = batch.addAction(f"一键取消全部「{pos_name}」（{len(same_pos)} 条）")
                act_pos.setEnabled(any(w.enabled for w in same_pos))
                act_pos.triggered.connect(
                    lambda checked=False: self.guard(lambda: self.set_similar_welds_enabled(src, False, mode="same_position")))
                batch.addSeparator()
                batch.addAction(f"在列表中全选同尺寸同类（{len(same_type)} 条）",
                                lambda: self.guard(lambda: self.select_similar_welds(src, mode="same_size_and_type")))
                act_del_sim = batch.addAction(icon("trash", "#bc2439"), f"删除同尺寸同类（{len(same_type)} 条）")
                act_del_sim.triggered.connect(
                    lambda checked=False: self.guard(lambda: self.remove_similar_welds(src, mode="same_size_and_type")))
            menu.addSeparator()
            label_text = (f"删除所选焊缝（{len(targets)} 条）" if len(targets) > 1
                          else f"删除焊缝 {targets[0].name}")
            act_del = menu.addAction(icon("trash", "#bc2439"), label_text)
            act_del.triggered.connect(lambda: self.guard(lambda: self.remove_weld(targets)))
        if ref[0] == "weld" and len(targets) == 1:
            menu.addSeparator()
            menu.addAction(self.actions_by_key["flip"])
            for k in ("split", "trim", "join"):
                menu.addAction(self.actions_by_key[k])
        if self.project.welds:
            menu.addSeparator()
            act_clear = menu.addAction(icon("trash", "#bc2439"), f"清空全部焊缝（{len(self.project.welds)} 条）")
            act_clear.triggered.connect(lambda: self.guard(self.clear_welds))
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def set_process_passes(self, setting, passes):
        if not any(s is setting and s.kind == "weld_process" for s in self.project.settings):
            raise WeldError("ERR_SETTING", "请选择当前工程的焊接工艺")
        specs = tuple(passes)
        bound = [w for w in self.project.welds if w.settings["weld_process"] == setting.name]
        for spec in specs:
            if not isinstance(spec, PassSpec):
                raise WeldError("ERR_SCHEMA", "需要 PassSpec 道次")
            for target in bound or [self.project.cell]:
                validate_pass(asdict(spec), target.work_angle_deg, target.travel_angle_deg)
        if specs != setting.passes:
            if self.station.has_coordination(bound):
                raise WeldError("ERR_SYNC", "请先关闭联动再更改道次，避免丢失外轴角度与速率")
            setting.passes = specs
            self.modified()
            self.station.sync_process(bound, passes_changed=True)
            if self.station.view:
                self.station.view.replace_welds(self.project)
            self.draw()
            editor = self.properties.pass_editor
            if editor and editor.setting is setting:
                editor.refresh(max(0, editor.table.currentRow()))
            self.log(f"{setting.name}    ·    {len(specs) or 1} 道焊    ·    {len(bound)} 条关联焊缝")
        return specs

    def new_setting(self, kind, existing=None, name=None):
        s = self.guard(lambda: edit_setting(self.project, kind, self, existing, name))
        if s:
            self.modified()
            if existing and kind == "weld_process":
                self.station.sync_process(self.project.welds)
            self.select("setting", s)

    def drop_setting(self, s):
        affected = [w for w in self.project.welds if w.settings[s.kind] == s.name]
        if s.kind == "weld_process":
            if self.station.has_coordination(affected):
                raise WeldError("ERR_SYNC", "请先关闭联动再删除关联工艺")
            default = next(p for p in self.project.settings if p.kind == s.kind and p.name == DEFAULT)
            for weld in affected:
                for spec in default.passes:
                    validate_pass(asdict(spec), weld.work_angle_deg, weld.travel_angle_deg)
        self.project.change_setting(s)
        self.modified()
        if s.kind == "weld_process":
            self.station.sync_process(affected, passes_changed=True)
        self.select("library", s.kind)

    def visible(self, p, state):
        p.visible = state
        self.clear_pick()
        self.modified()
        self.refresh_tree()
        if self.selected == ("part", p):
            self.properties.show_object(self.selected)
        self.draw()
        self.log("显隐只影响视图，隐藏部件仍参与碰撞检测")

    def toggle_scene(self, key):
        setattr(self.viewport, key, self.actions_by_key[key].isChecked())
        if key in ("show_frames", "show_reach"):
            self.viewport.update_guides()
            if self.station.view:
                self.station.view.update_tcp_frame()
            self.reach_legend.setVisible(self.viewport.show_reach and bool(self.station.kin))
            self.viewport.render()
            return
        self.draw()

    def toggle_pendant(self):
        self.pendant_dock.setVisible(not self.pendant_dock.isVisible())
        return self.pendant_dock.isVisible()

    def set_hecz_joints(self, values):
        return self.hecz_preview.set_joints(values)

    def generate_hecz_demo(self, mode="joint"):
        return self.hecz_preview.generate(mode)

    def seek_hecz_demo(self, t_s):
        if not self.hecz_preview.solved:
            raise WeldError("ERR_PROGRAM", "请先生成演示轨迹")
        timeline = self.timeline_panel.timeline
        timeline.seek(t_s)
        return timeline.frame

    def _update_delete_actions(self):
        selected = self.tree.selectedItems()
        parts = bool(selected and self._selected_parts())
        can_delete = bool(selected and (
            parts or self._selected_welds() or self._selected_fixtures() or self._selected_positioners()
            or self._selected_robots() or any(it.model_ref == ("station_root", None) for it in selected)
        ))
        self.actions_by_key["delete"].setEnabled(can_delete)
        self.actions_by_key["delete_part"].setEnabled(parts)

    def draw(self, reset=False):
        preview = self.hecz_preview if self.hecz_preview.part else None
        for key in ("split", "trim", "join"):
            self.actions_by_key[key].setEnabled(bool(self.active()) and (key != "join" or len(self.project.welds) > 1))
        self._update_delete_actions()
        self.actions_by_key["clear_parts"].setEnabled(bool(self.project.parts))
        self.actions_by_key["clear_workstation"].setEnabled(
            bool(self.project.robots or self.project.fixtures or self.project.positioners)
        )
        self.actions_by_key["clear_welds"].setEnabled(bool(self.project.welds))
        self.actions_by_key["promote_arm"].setEnabled(bool(preview) and not self.station.is_dual)
        self.actions_by_key["switch_demo"].setEnabled(bool(self.station.kin) and not self.station.is_dual)
        self.cad_legend.setVisible(not preview)
        self.motion_legend.setVisible(bool(preview))
        self.reach_legend.setVisible(self.viewport.show_reach and bool(self.station.kin))
        if self.station.kin and not preview:
            self.station.draw(reset)
        else:
            project = self.display_project()
            active = self.active()
            if active and self.correction:
                active = next(w for w in project.welds if w.id == active.id)
            self.viewport.draw(project, self.geometry, active, self.reports, self.sample, reset,
                               preview=preview, kin=self.station.kin)

    def _aligned(self, action, result):
        self.correction = self.correction_weld_ids = None
        self.clear_pick()
        self.geometry_changed(reset=True)
        self.properties.show_object(self.selected)
        shift = ", ".join(f"{v:+.6f}" for v in result.shift_mm)
        surface = cell_layout.bearing_surface(self.project)
        delta = result.after_bounds[0][2]-surface.top_z
        self.log(f"{action} · {len(result.part_ids)} 件 · 中心位移 ({shift}) mm · "
                 f"承载面 Z {surface.top_z:.6f} mm · 底面高差 {delta:+.6f} mm")
        if result.affected_weld_ids:
            self.log(f"{len(result.affected_weld_ids)} 条跨件焊缝受影响，请重新识缝。")
        if self.station.kin:
            for slot, kin in enumerate(self.station.kins.values(), 1):
                if self.station.is_dual and any(p.carries_robot == kin.model.id for p in self.project.positioners):
                    assessment = cell_layout.assess_gantry_reach(self.project, self.geometry, kin)
                else:
                    assessment = cell_layout.assess_table_and_parts_reach(self.project, self.geometry, kin)
                self.log(f"Arm-{slot} · "+assessment["status"] if self.station.is_dual
                         else assessment["status"]+"。"+assessment["disclaimer"])
        return result

    def center_on_table(self, parts=None):
        return self._aligned("居中落台", cell_layout.center_on_table(self.project, self.geometry, parts))

    def snap_to_table(self, parts=None):
        return self._aligned("贴合台面", cell_layout.snap_to_table(self.project, self.geometry, parts))

    def rotate_part_90(self, part, axis, *, angle_deg=90., snap=True):
        result = cell_layout.rotate_part_90(self.project, self.geometry, part, axis, angle_deg=angle_deg, snap=snap)
        return self._aligned(f"绕世界 {axis.upper()} 轴旋转 {angle_deg:g}°", result)

    def auto_lay_flat(self, parts=None):
        result = cell_layout.auto_lay_flat_on_table(self.project, self.geometry, parts)
        before = "×".join(f"{v:.1f}" for v in result.before_extents_mm)
        after = "×".join(f"{v:.1f}" for v in result.after_extents_mm)
        self._aligned(
            f"自动放平贴台（消除倾角 {result.tilt_corrected_deg:.2f}° · 摆正 {result.yaw_corrected_deg:.2f}° · "
            f"包围盒 {before} → {after} mm）",
            result,
        )
        return result

    def align_selected_face_to_table(self, *, parts=None):
        sel = self.viewport.selection
        if not sel or sel[1] != "face":
            raise WeldError("ERR_REFERENCE", "请先将顶部拾取模式切为「拾取面」，并在 3D 视图中单击一个平面")
        pid, _, fid = sel
        part = next((p for p in self.project.parts if p.id == pid), None)
        if part is None:
            raise WeldError("ERR_REFERENCE", "未找到选中面所属部件")
        result = cell_layout.align_face_to_table(self.project, self.geometry, part, fid, parts=parts)
        gap_note = (f"（该面距台面 +{result.bottom_gap_mm:.2f} mm，已按最低点贴台防穿透）"
                    if result.bottom_gap_mm > .05 else "（该面与台面严丝合缝贴合）")
        self._aligned(
            f"选中面 F{fid} 贴台（消除倾角 {result.tilt_corrected_deg:.2f}° · 摆正 {result.yaw_corrected_deg:.2f}°）{gap_note}",
            result,
        )
        return result

    def center_and_ground_parts(self, parts=None):
        result = center_and_ground_parts(self.project, self.geometry, parts)
        if self.correction is not None:
            self.correction = self.correction_weld_ids = None
            self.log("落台已清除旧位姿下的临时传感纠偏，请重新测量。")
        self.clear_pick()
        self.geometry_changed(reset=True)
        self.properties.show_object(self.selected)
        self.viewport.orient()

        def xyz(values):
            return "(" + ", ".join(f"{v:.3f}" for v in values) + ")"

        def bounds(box):
            return f"[{xyz(box[0])} ～ {xyz(box[1])}]"

        self.log(f"归零落台 · 共 {len(result.part_ids)} 件 · 位移 {xyz(result.shift_mm)} mm · "
                 f"原包围盒 {bounds(result.before_bounds)} → 归零后 {bounds(result.after_bounds)}")
        if result.affected_weld_ids:
            self.log(f"相对位置已改变，{len(result.affected_weld_ids)} 条跨件焊缝须重新识别。")
        return result

    def setup_stable_workcell(self, table_preset="adaptive", *, add_pedestal=True,
                              add_risers=False, auto_ground=True):
        """Create the stable table, supports and optional robot pedestal.

        Existing user fixtures remain untouched.  Only the three fixed ``env_*``
        fixture IDs are replaced, which makes repeated toolbar/menu clicks
        idempotent and keeps project serialization backward compatible.
        """
        if self.station.is_dual:
            raise WeldError("ERR_REFERENCE", "请通过双臂向导调整平台")
        if auto_ground and self.project.parts:
            lo, hi = visible_bounds(self.project.parts, self.geometry)
            if np.linalg.norm((lo+hi)[:2]/2) > 1000 or abs(lo[2]) > 500:
                self.center_and_ground_parts()
        result = build_stable_workcell(self.project, self.geometry, kin=self.station.kin,
                                       table_preset=table_preset, add_pedestal=add_pedestal,
                                       add_risers=add_risers)
        return self._show_workcell(result)

    def mount_platform_preset(self, preset_id):
        result = mount_platform_preset(self.project, self.geometry, preset_id, kin=self.station.kin)
        return self._show_workcell(result)

    def load_standard_scene(self, scene_id, *, robot_source=None):
        result = build_standard_scene(scene_id, self.project, self.geometry, robot_source=robot_source)
        self.correction = self.correction_weld_ids = None
        self.clear_pick()
        self.set_project(result["project"], self.path, prepared_kin=result["kin"])
        self.modified()
        self.viewport.orient()
        self.log(
            f"已载入标准验证场景 · {result['scene_name']} · 机器人 {result['robot_name']} · "
            f"地面 Z={result['floor_z']:.1f} mm（可直接导入工件执行 F6 识缝与 F8 整机规划）"
        )
        return result

    def _show_workcell(self, result):
        if result.get("gantry"):
            track = result["track"]
            self.station.axes[track.id] = tuple(a.home for a in track.axes)
            # An old scene has no actor or home transform for the new slide.
            self.station.view = None
            self.correction = self.correction_weld_ids = None
        self.clear_pick()
        self.geometry_changed(reset=True)
        self.properties.show_object(self.selected)
        self.viewport.orient()
        dims = result["table_dims_mm"]
        pedestal = result["pedestal"]
        detail = f"底座高度 {pedestal['height_mm']:.1f} mm" if pedestal else "未添加机器人底座"
        if result.get("gantry"):
            detail = f"倒挂龙门 · 行程 {result['gantry_stroke_mm']:g} mm · 净高 {result['gantry_height_mm']:g} mm"
        self.log(f"工作环境已搭建 · {result['table'].name} {dims[0]:.1f} × {dims[1]:.1f} × {dims[2]:.1f} mm · "
                 f"统一地面 Z={result['floor_z']:.3f} mm · {detail}")
        return result

    def geometry_changed(self, reset=False):
        self.modified()
        self.invalidate()
        if self.station.kin:
            self.station.edited(rebuild=True)
        self.draw(reset)

    def select(self, kind, target, reset=False, sample=None):
        self.selected, self.sample = (kind, target), sample
        self.refresh_tree()
        self.properties.show_object(self.selected)
        self.draw(reset)

    def _current(self, item, old):
        if item is None:
            return
        data = item.model_ref
        if data:
            self.clear_pick()
            if data[0] == "dual_segment":
                if self.station.dual_solved:
                    self.station.timeline.pause()
                    self.station.timeline.seek(data[1])
                return
            if data[0] == "segment":
                if self.hecz_preview.part:
                    self.select("cell", None)
                t = self.station.timeline
                if t.solved:
                    t.pause()
                    t.seek(next(f.t_s for f in t.solved.frames if f.segment_index == data[1]))
                return
            self.selected, self.sample = data, None
            self.properties.show_object(data)
            self.draw()

    def _checked(self, item, column):
        if item.model_ref and item.model_ref[0] == "weld":
            self.set_weld_enabled(item.model_ref[1], item.checkState(0) == CHECKED)
            return
        if item.model_ref and item.model_ref[0] == "part":
            p = item.model_ref[1]
            p.visible = item.checkState(0) == CHECKED
            self.clear_pick()
            self.modified()
            if self.selected == ("part", p):
                self.properties.show_object(self.selected)
            self.draw()

    def _update_weld_items(self):
        numbered = len({w.group for w in self.project.welds}) > 1
        owners = {wid: s.id for s in self.project.setups for wid in s.weld_ids}
        for index, w in enumerate(self.project.welds, 1):
            it = self.weld_items[w.id]
            r = self.reports.get(w.id)
            color = ("#c72742" if r.conflicts else "#078558") if r else "#1e64b8"
            info = self.classifications[w.id]
            position = info.position_name+(" · 端面包角" if info.end_wrap else "")
            title = (f"{index:02}  " if numbered else "")+f"{w.name} · {position} · {w.length:.1f} mm"
            if w.id in owners:
                title = f"[{owners[w.id]}]  {w.name} · {info.position_code} · {w.length:.1f} mm"
            if self.station.dual_assignment and w.enabled:
                tag, color = assignment_badge(self.station.dual_assignment, w)
                title = f"[{tag}]  {title}"
            if not w.enabled:
                color = "#8c98a6"
                title += " (禁用)"
            elif r:
                title += " · "+r.status
            it.setText(0, title)
            it.setToolTip(0, title)
            it.setIcon(0, icon("seam", color))
            it.setCheckState(0, CHECKED if w.enabled else UNCHECKED)
            it.setForeground(0, QColor(color))

    def refresh_tree(self):
        self._refresh_setup_combo()
        self.tree.blockSignals(True)
        self.tree.clear()
        selected_item = None

        def node(parent, title, glyph, ref=None, color="#436381"):
            nonlocal selected_item
            it = QTreeWidgetItem(parent, [title])
            it.setIcon(0, icon(glyph, color))
            it.model_ref = ref
            it.setToolTip(0, title)
            if parent is self.tree:
                font = it.font(0)
                font.setBold(True)
                it.setFont(0, font)
            if ref and ref[0] == self.selected[0] and ref[1] is self.selected[1]:
                selected_item = it
                self.tree.setCurrentItem(it)
            return it

        cell = node(self.tree, "工作单元", "cube")
        node(cell, "焊枪与 TCP", "torch", ("cell", None))
        parts = node(self.tree, f"CAD 部件   ·   {len(self.project.parts)}", "open", ("parts_root", None))
        for p in self.project.parts:
            it = node(parts, p.name, "cube", ("part", p))
            it.setCheckState(0, CHECKED if p.visible else UNCHECKED)
        root = node(self.tree, f"焊缝   ·   {len(self.project.welds)}", "seam", ("welds_root", None))
        self.classifications = classify_project_welds(self.project, self.geometry)
        self.weld_items = {}
        groups = {}
        for w in self.project.welds:
            if w.group not in groups:
                groups[w.group] = node(root, w.group, "open", ("weld_group", w.group))
            self.weld_items[w.id] = node(groups[w.group], "", "seam", ("weld", w))
        self._update_weld_items()
        if self.project.positioners and not self.station.kin:
            axes = node(self.tree, "变位机与导轨", "settings")
            for pos in self.project.positioners:
                node(axes, f"{pos.id}   ·   {pos.name or pos.kind}", "flip", ("positioner", pos))
        if self.project.fixtures and not self.station.kin:
            fixtures = node(self.tree, f"工作环境与夹具   ·   {len(self.project.fixtures)}", "settings",
                            ("fixtures_root", None))
            for fixture in self.project.fixtures:
                node(fixtures, fixture.name, "cube", ("fixture", fixture))
        if self.station.kin:
            station = node(self.tree, "机器人工作站", "robot", ("station_root", None))
            if self.station.is_dual:
                for i, robot in enumerate(self.project.robots, 1):
                    node(station, f"Arm-{i}  ·  {robot.name}", "robot", ("robot", robot),
                         "#137485" if i == 2 else "#2c608c")
            else:
                node(station, self.station.kin.model.name, "robot", ("station_robot", self.project.robots[0]))
            for pos in self.project.positioners:
                node(station, f"{pos.id}   ·   {pos.name or pos.kind}", "flip", ("positioner", pos))
            for fixture in self.project.fixtures:
                node(station, fixture.name, "cube", ("fixture", fixture))
            program = self.station.program
            segments = program.segments if program else []
            root = node(self.tree, f"轨迹程序   ·   {len(segments)}", "path")
            self.program_root = root
            names = {w.id: w.name for w in self.project.welds}
            if self.station.is_dual:
                dual = self.station.dual_solved
                root.setText(0, f"轨迹程序   ·   {2 if dual else len(self.project.programs)}")
                for slot, robot in enumerate(self.project.robots, 1):
                    group = node(root, f"Arm-{slot}", "open")
                    if dual:
                        arm = dual.arm_trajectories[robot.id]
                        group.setText(0, f"Arm-{slot}   ·   {len(arm.program.segments)} 段    {arm.duration_s:.2f} s")
                        for i, seg in enumerate(arm.program.segments):
                            f = next(f for f in arm.frames if f.segment_index == i)
                            label = PHASE[seg.phase]
                            t = f.t_s
                            if seg.phase == "sync_wait":
                                wait = next(b for b in dual.sync_barriers if b.waiting_robot_id == robot.id
                                            and b.wait_end_s == t)
                                label = f"{PHASE[seg.phase]} {t-wait.wait_start_s:.2f} s"
                                t = (wait.wait_start_s+t)/2
                            node(group, f"{i+1:02}   {label}   {names.get(seg.weld_id, '')}",
                                 "play", ("dual_segment", t))
                        continue
                    for program in self.project.programs:
                        if program.robot_id == robot.id:
                            node(group, f"{program.id} · {len(program.segments)} 段", "path")
                segments = []
            for i, s in enumerate(segments):
                prefix = f"道 {s.pass_index+1}   " if s.pass_index is not None else ""
                node(root, f"{i+1:02}   {prefix}{PHASE[s.phase]}   {names.get(s.weld_id, '')}",
                     "play", ("segment", i))
        library = node(self.tree, "命名设置库", "settings")
        for k, name in LABELS.items():
            folder = node(library, name, "open", ("library", k))
            for s in self.project.settings:
                if s.kind == k:
                    node(folder, s.name, "settings", ("setting", s))
        self.tree.expandAll()
        if self.station.kin:
            library.setExpanded(False)
        if selected_item is not None:
            selected_item.setSelected(True)
            self.tree.setCurrentItem(selected_item)
            self.tree.scrollToItem(selected_item, QAbstractItemView.PositionAtCenter)
        self.tree.blockSignals(False)

    def invalidate(self, *, refresh_tree=True):
        if not self.correction:
            self.operation_note.clear()
        self.station.clear()
        if self.station.is_dual:
            self.station.assign_dual()
        self.reports.clear()
        self.table.setRowCount(0)
        self.sample = None
        self.tabs.setCurrentIndex(0)
        self.summary.setText(self.station.home_summary if self.station.is_dual else
                             "待规划" if self.station.kin else "待检测")
        if refresh_tree:
            self.refresh_tree()
        self.stage(3 if self.project.welds else 2)

    def run_check(self):
        if self.station.kin:
            return self.guard(self.station.start)
        if not self.project.welds or not self.project.parts:
            self.log("请先添加工件与焊缝")
            return
        enabled = [w for w in self.project.welds if w.enabled]
        if not enabled:
            self.log("请先启用至少一条焊缝")
            return
        self.reports = check_project(self.display_project(), self.geometry)
        self.table.setRowCount(0)
        self.rows = []
        total = sum(len(r.samples) for r in self.reports.values())
        count = sum(len(r.conflicts) for r in self.reports.values())
        self.summary.setText(f"{len(self.reports)} 条焊缝     {total} 个姿态     {count} 处干涉")
        for w in enabled:
            report = self.reports[w.id]
            for s in report.conflicts or [None]:
                row = self.table.rowCount()
                self.rows.append((w, s.index if s else None))
                self.table.insertRow(row)
                values = [w.name, report.status, f"#{s.index:02}" if s else f"{len(report.samples)} 点",
                          f"{s.distance_mm:.1f} mm" if s else "全段",
                          "   ".join(f"{x:.1f}" for x in s.xyz) if s else "—",
                          "；".join(s.hits) if s else "未检出干涉"]
                for col, value in enumerate(values):
                    item = QTableWidgetItem("  "+value)
                    item.setToolTip(value)
                    if col == 1:
                        item.setForeground(QColor("#c52440" if s else "#007b57"))
                    self.table.setItem(row, col, item)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        first = next((w for w in enabled if self.reports[w.id].conflicts),
                     self.active() if self.active() in enabled else enabled[0])
        self.clear_pick()
        self.select("weld", first)
        self.stage(4)
        self.tabs.setCurrentIndex(1)
        self.log(f"检测完成    /    {count} 个干涉姿态，共 {total} 个采样点。单击诊断行定位焊枪。")

    def _locate(self, row, column):
        if self.station.kin:
            self.station.locate(row)
            return
        w, index = self.rows[row]
        self.select("weld", w, sample=index)

    def closeEvent(self, event):
        if self.daq_panel is not None and self.daq_panel.worker is not None:
            self.daq_panel.close()
        if self.confirm():
            self.copilot.shutdown()
            self.agent_workspace.shutdown()
            self.station.close()
            self.viewport.close()
            event.accept()
        else:
            event.ignore()
