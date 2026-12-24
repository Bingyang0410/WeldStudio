from dataclasses import asdict
from datetime import datetime
from functools import partial
from pathlib import Path
import numpy as np

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QDockWidget, QTreeWidget, QTreeWidgetItem, QToolBar,
    QHBoxLayout, QVBoxLayout, QLabel, QFileDialog, QMessageBox, QTabWidget,
    QPlainTextEdit, QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QComboBox, QDoubleSpinBox,
)

from weldstudio import EXAMPLES
from weldstudio.cad.importer import import_assembly, import_part, read_geometry
from weldstudio.correction import apply_correction
from weldstudio.correction.common import parameters
from weldstudio.collision.checker import check_project
from weldstudio.core.assets import MAX_COMPONENT_BYTES
from weldstudio.core.models import DEFAULT, PassSpec, Project, WeldError
from weldstudio.core.schema import validate_pass
from weldstudio.core.project_io import save_project, load_project
from weldstudio.robot.mount import component_station, replace_arm, torch_mount
from weldstudio.robot.platforms import build_stable_workcell, mount_platform_preset, visible_bounds
from weldstudio.welds.creator import center_and_ground_parts, from_edge
from weldstudio.welds.csv_io import read_csv, write_csv
from weldstudio.welds.detector import detect_assembly_seams, detect_fillets
from weldstudio.welds.editor import split_weld, trim_weld, join_welds
from . import export_dialog
from .style import icon, STYLE
from .viewport import Viewport
from .timeline import TimelinePanel, PHASE
from .hecz_view import HeczPreview
from .workstation import Workstation, load_arm
from .properties import Properties, LABELS, label, button, edit_setting

CHECKED = Qt.CheckState.Checked
UNCHECKED = Qt.CheckState.Unchecked


class MainWindow(QMainWindow):
    def __init__(self):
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
        self._menus()
        self._scene()
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(15)
        self.tree.setMinimumWidth(245)
        self.tree.setIconSize(QSize(18, 18))
        self.tree.currentItemChanged.connect(self._current)
        self.tree.itemChanged.connect(self._checked)
        self.properties = Properties(self)
        self.left = self._dock("工程与特征", self.tree, Qt.LeftDockWidgetArea)
        self.right = self._dock("属性与工艺", self.properties, Qt.RightDockWidgetArea)
        self._diagnostics()
        self.station = Workstation(self)
        self.hecz_preview = HeczPreview(self)
        self.resizeDocks([self.left, self.right], [258, 310], Qt.Horizontal)
        self.resizeDocks([self.bottom], [212], Qt.Vertical)
        self.statusBar().addPermanentWidget(label("WeldStudio   /   MVP-3      mm   ·   deg     "))
        self.set_project(self.project)
        self.log("工作台已就绪。可导入 STEP，或打开内置示例。")

    def _dock(self, title, widget, area):
        dock = QDockWidget(title, self)
        dock.setObjectName(title)
        dock.setWidget(widget)
        dock.setTitleBarWidget(label(title, "section") if title else QWidget())
        dock.setFeatures(QDockWidget.NoDockWidgetFeatures)
        self.addDockWidget(area, dock)
        return dock

    def _menus(self):
        bar = QToolBar("工作台")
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
            a.triggered.connect(lambda checked=False: self.guard(fn))
            if shortcut:
                a.setShortcut(shortcut)
            menu.addAction(a)
            if toolbar:
                bar.addAction(a)
            self.actions_by_key[key] = a
            return a

        action(file, "new", "新建", "new", self.new, "Ctrl+N")
        action(file, "open", "打开", "open", self.open_dialog, "Ctrl+O")
        action(file, "save", "保存", "save", self.save, "Ctrl+S")
        action(file, "saveas", "另存为", "save", lambda: self.save(True), "Ctrl+Shift+S", False)
        action(file, "demo", "内置示例", "play", self.demo)
        action(file, "demo_robot", "载入机器人工作站示例", "robot", self.demo_robot)
        bar.addSeparator()
        action(file, "import", "导入 CAD", "cube", self.cad_dialog, "Ctrl+I")
        action(file, "xcaf", "导入 XCAF 装配体 (STEP)…", "cube", self.xcaf_dialog, toolbar=False)
        ground = action(file, "center_and_ground", "一键居中落台 (归零原点)", "fit",
                        self.center_and_ground_parts, toolbar=False)
        ground.setStatusTip("将全部可见部件作为一个整体平移，XY 居中，最低点落到 Z=0")
        lib_action = action(file, "model_library", "模型库", "library", self.open_library, "Ctrl+L")
        action(file, "csv", "导入 CSV", "csv", self.csv_dialog)
        action(file, "export", "导出 CSV", "csv", self.export_dialog)
        bar.addSeparator()
        action(work, "detect", "识别角焊缝", "auto", self.detect, "F6")
        action(work, "advanced", "识别曲面/跨件焊缝", "auto", self.detect_advanced_seams, "Shift+F6", False)
        action(work, "create", "从选中边创建", "seam", self.create_selected, "Ctrl+Return", False)
        action(work, "flip", "翻转方向", "flip", self.flip, None, False)
        from .weld_dialog import edit_weld
        for key, title in (("split", "拆分 (Split)"), ("trim", "端剪 (Trim)"), ("join", "合并 (Join)")):
            action(work, key, title+"…", "seam", partial(edit_weld, self, key), toolbar=False)
        action(work, "delete", "删除焊缝", "trash", self.remove_weld, None, False)
        check = action(work, "check", "碰撞检测", "check", self.run_check, "F7")
        bar.widgetForAction(check).setObjectName("run")
        robot = self.menuBar().addMenu("工作站")
        environment = action(robot, "stable_workcell", "搭建工作环境", "settings", self.setup_stable_workcell)
        environment.setToolTip("自动居中远坐标工件，搭建带腿工作台与机器人落地底座")
        robot.addAction(lib_action)
        robot.addAction(ground)
        action(robot, "cell_builder", "工作站搭建与配置…", "settings", self.cell_builder_dialog, toolbar=False)
        robot.addSeparator()
        for key, title, fn in (
            ("export_robot", "导出机器人程序 (.ls / .mod / .jbi)…", export_dialog.program_dialog),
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
        action(robot, "optimize", "姿态避碰寻优", "auto", self.optimize_selected_weld_angles, "F9", False)
        action(robot, "correction", "传感纠偏 (手动 / 触测 / ICP)…", "settings", self.sensor_dialog, toolbar=False)
        action(robot, "clear_correction", "清除纠偏", "flip", self.clear_sensor_correction, toolbar=False)
        for key, title in [("iso", "适应窗口"), ("front", "正视"), ("top", "俯视"), ("end", "端视")]:
            action(view, key, title, "fit", lambda k=key: self.viewport.orient(k),
                   "F" if key == "iso" else None, False)
        for key, title in [("show_paths", "显示焊缝"), ("show_torch", "显示焊枪"), ("show_robot", "显示机器人")]:
            a = action(view, key, title, "view", partial(self.toggle_scene, key), None, False)
            a.setCheckable(True)
            a.setChecked(True)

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
        layout.addLayout(head)
        self.viewport = Viewport(scene)
        layout.addWidget(self.viewport, 1)
        self.view_mode.activated.connect(lambda i: self.viewport.orient(["iso", "top", "front", "end"][i]))
        self.pick_mode.currentIndexChanged.connect(self._mode)
        self.viewport.picked.connect(self._picked)
        legend = QHBoxLayout()
        legend.setContentsMargins(13, 6, 13, 6)
        self.cad_legend = QLabel('　'.join(f'<font color="{color}">●</font> {txt}'
                                         for txt, color in [("选中", "#0063dc"), ("安全", "#07855e"),
                                                            ("碰撞", "#d12740")]))
        legend.addWidget(self.cad_legend)
        self.motion_legend = QLabel('<font color="#0064df">━━</font> TCP 轨迹　'
                                    '<font color="#dd2666">●</font> 当前 TCP')
        self.motion_legend.hide()
        legend.addWidget(self.motion_legend)
        legend.addStretch()
        legend.addWidget(label("左键旋转   ·   中键平移   ·   滚轮缩放"))
        layout.addLayout(legend)
        self.setCentralWidget(scene)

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
        self.tabs.addTab(self.table, "碰撞诊断")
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
        self.setWindowTitle(f"{'* ' if dirty else ''}{self.project.name}   —   WeldStudio")

    def confirm(self):
        if not self.dirty:
            return True
        answer = QMessageBox.question(self, "未保存的更改", "保存当前工程吗？",
                                      QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        return answer == QMessageBox.Discard or (answer == QMessageBox.Save and bool(self.guard(self.save)))

    def set_project(self, project, path=None, *, prepared_kin=None):
        geometry = {p.id: read_geometry(p) for p in project.parts}
        kin = prepared_kin if prepared_kin is not None else load_arm(project)
        self.hecz_preview.select(None)
        self.station.clear()
        self.correction = self.correction_weld_ids = None
        self.operation_note.clear()
        self.advanced_button.setVisible(not kin)
        self.project, self.path, self.geometry = project, path, geometry
        self.station.install(kin)
        self.modified(False)
        self.clear_pick()
        self.invalidate()
        self.stage(3 if project.welds else 1)
        self.select("weld", project.welds[0], reset=True) if project.welds else self.select("cell", None, reset=True)

    def new(self):
        if self.confirm():
            self.set_project(Project())
            self.log("已新建工程")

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
        from weldstudio.core.models import IDENTITY
        template = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
        cell = self.project.cell
        tcp = torch_mount(cell) if self.project.robots or tuple(cell.tcp_matrix) == IDENTITY else cell.tcp_matrix
        project = replace_arm(self.project, template.robots[0], template.assets, tcp)
        self.set_project(project, self.path)
        self.modified()
        self.log("已装配 weld6_demo。请核对基座及 TCP 后重新生成轨迹。")

    def cell_builder_dialog(self):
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
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            project, kin = component_station(self.project, path, data, **options)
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

    def add_part(self, path):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            part, geo = import_part(path)
        finally:
            QApplication.restoreOverrideCursor()
        self.geometry[part.id] = geo
        if not self.project.parts and self.project.name == "未命名工程":
            self.project.name = Path(path).stem
        self.project.parts.append(part)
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
            if self.project.welds:
                return self.station.start()
        self.draw(reset=True)

    def csv_dialog(self):
        path = QFileDialog.getOpenFileName(self, "导入焊缝", "", "CSV (*.csv)")[0]
        if path:
            self.append_welds(read_csv(path, self.project))

    def export_robot_program(self, path, plugin_id="fanuc_ls", **options):
        return export_dialog.write_program(self, path, plugin_id, **options)

    def export_process_report(self, path, fmt=None):
        return export_dialog.write_report(self, path, fmt)

    def export_dialog(self):
        if not self.project.welds:
            raise WeldError("ERR_INVALID_CSV", "请先创建焊缝")
        path = QFileDialog.getSaveFileName(self, "导出焊缝", "welds.csv", "CSV (*.csv)")[0]
        if path:
            write_csv(path, self.project.welds)
            self.log(f"已导出 {path}")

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
        self.clear_pick()
        self.modified()
        self.invalidate()
        if self.station.kin:
            self.station.rebuild()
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

    def _picked(self, pid, kind, key):
        self.create_button.setEnabled(kind == "edge")
        part = next(p for p in self.project.parts if p.id == pid)
        self.select("part", part)
        geo = self.geometry[pid]
        info = (f"边 E{key}" if kind == "edge" else
                f"面 F{key} · {geo.faces[key].kind if geo.faces else '网格三角形'}")
        self.log(f"{part.name}   /   选中{info}")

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

    def remove_weld(self):
        if self.active():
            uid = self.active().id
            if self.correction_weld_ids and uid in self.correction_weld_ids:
                self.correction = self.correction_weld_ids = None
                self.operation_note.clear()
                self.log("目标焊缝已删除，已清除局部纠偏")
            self.project.welds.remove(self.active())
            self.project.programs[:] = [p for p in self.project.programs
                                       if not any(s.weld_id == uid for s in p.segments)]
            self.modified()
            self.invalidate()
            if self.station.kin:
                self.station.rebuild()
            self.first_weld()
            self.log("已删除所选焊缝")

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
            setting.passes = specs
            self.modified()
            self.station.sync_process(bound, passes_changed=True)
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
        self.draw()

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

    def draw(self, reset=False):
        preview = self.hecz_preview if self.hecz_preview.part else None
        for key in ("split", "trim", "join"):
            self.actions_by_key[key].setEnabled(bool(self.active()) and (key != "join" or len(self.project.welds) > 1))
        self.actions_by_key["promote_arm"].setEnabled(bool(preview))
        self.actions_by_key["switch_demo"].setEnabled(bool(self.station.kin))
        self.cad_legend.setVisible(not preview)
        self.motion_legend.setVisible(bool(preview))
        if self.station.kin and not preview:
            self.station.draw(reset)
        else:
            project = self.display_project()
            active = self.active()
            if active and self.correction:
                active = next(w for w in project.welds if w.id == active.id)
            self.viewport.draw(project, self.geometry, active, self.reports, self.sample, reset,
                               preview=preview)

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
        if auto_ground:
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

    def _show_workcell(self, result):
        self.clear_pick()
        self.geometry_changed(reset=True)
        self.properties.show_object(self.selected)
        self.viewport.orient()
        dims = result["table_dims_mm"]
        pedestal = result["pedestal"]
        detail = f"底座高度 {pedestal['height_mm']:.1f} mm" if pedestal else "未添加机器人底座"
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
        if item.model_ref and item.model_ref[0] == "part":
            p = item.model_ref[1]
            p.visible = item.checkState(0) == CHECKED
            self.clear_pick()
            self.modified()
            if self.selected == ("part", p):
                self.properties.show_object(self.selected)
            self.draw()

    def refresh_tree(self):
        self.tree.blockSignals(True)
        self.tree.clear()

        def node(parent, title, glyph, ref=None, color="#436381"):
            it = QTreeWidgetItem(parent, [title])
            it.setIcon(0, icon(glyph, color))
            it.model_ref = ref
            it.setToolTip(0, title)
            if parent is self.tree:
                font = it.font(0)
                font.setBold(True)
                it.setFont(0, font)
            if ref and ref[0] == self.selected[0] and ref[1] is self.selected[1]:
                self.tree.setCurrentItem(it)
            return it

        cell = node(self.tree, "工作单元", "cube")
        node(cell, "焊枪与 TCP", "torch", ("cell", None))
        parts = node(self.tree, f"CAD 部件   ·   {len(self.project.parts)}", "open")
        for p in self.project.parts:
            it = node(parts, p.name, "cube", ("part", p))
            it.setCheckState(0, CHECKED if p.visible else UNCHECKED)
        root = node(self.tree, f"焊缝   ·   {len(self.project.welds)}", "seam")
        groups = {}
        for w in self.project.welds:
            if w.group not in groups:
                groups[w.group] = node(root, w.group, "open")
            r = self.reports.get(w.id)
            color = ("#c72742" if r.conflicts else "#078558") if r else "#1e64b8"
            title = f"{w.name}   {r.status}" if r else f"{w.name}   ·   {w.length:.1f} mm"
            it = node(groups[w.group], title, "seam", ("weld", w), color)
            it.setForeground(0, QColor(color))
        if self.project.fixtures and not self.station.kin:
            fixtures = node(self.tree, f"工作环境与夹具   ·   {len(self.project.fixtures)}", "settings")
            for fixture in self.project.fixtures:
                node(fixtures, fixture.name, "cube", ("cell", None))
        if self.station.kin:
            station = node(self.tree, "机器人工作站", "robot")
            node(station, self.station.kin.model.name, "robot", ("cell", None))
            for pos in self.project.positioners:
                node(station, f"{pos.id}   ·   {pos.name or pos.kind}", "flip", ("cell", None))
            for fixture in self.project.fixtures:
                node(station, fixture.name, "cube", ("cell", None))
            program = self.station.program
            segments = program.segments if program else []
            root = node(self.tree, f"轨迹程序   ·   {len(segments)}", "path")
            names = {w.id: w.name for w in self.project.welds}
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
        self.tree.blockSignals(False)

    def invalidate(self):
        if not self.correction:
            self.operation_note.clear()
        self.station.clear()
        self.reports.clear()
        self.table.setRowCount(0)
        self.sample = None
        self.tabs.setCurrentIndex(0)
        self.summary.setText("待规划" if self.station.kin else "待检测")
        self.refresh_tree()
        self.stage(3 if self.project.welds else 2)

    def run_check(self):
        if self.station.kin:
            return self.guard(self.station.start)
        if not self.project.welds or not self.project.parts:
            self.log("请先添加工件与焊缝")
            return
        self.reports = check_project(self.display_project(), self.geometry)
        self.table.setRowCount(0)
        self.rows = []
        total = sum(len(r.samples) for r in self.reports.values())
        count = sum(len(r.conflicts) for r in self.reports.values())
        self.summary.setText(f"{len(self.reports)} 条焊缝     {total} 个姿态     {count} 处干涉")
        for w in self.project.welds:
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
        first = next((w for w in self.project.welds if self.reports[w.id].conflicts),
                     self.active() or self.project.welds[0])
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
        if self.confirm():
            self.station.close()
            self.viewport.close()
            event.accept()
        else:
            event.ignore()
