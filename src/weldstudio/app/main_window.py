from datetime import datetime
from functools import partial
from pathlib import Path

from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QAction, QColor
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QDockWidget, QTreeWidget, QTreeWidgetItem, QToolBar,
    QHBoxLayout, QVBoxLayout, QLabel, QFileDialog, QMessageBox, QTabWidget,
    QPlainTextEdit, QTableWidget, QTableWidgetItem, QHeaderView, QAbstractItemView,
    QComboBox, QDoubleSpinBox,
)

from weldstudio import EXAMPLES
from weldstudio.cad.importer import import_part, read_geometry
from weldstudio.collision.checker import check_project
from weldstudio.core.models import Project, WeldError
from weldstudio.core.project_io import save_project, load_project
from weldstudio.welds.creator import from_edge
from weldstudio.welds.csv_io import read_csv, write_csv
from weldstudio.welds.detector import detect_fillets
from .style import icon, STYLE
from .viewport import Viewport
from .timeline import TimelinePanel, PHASE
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
        self.resizeDocks([self.left, self.right], [258, 310], Qt.Horizontal)
        self.resizeDocks([self.bottom], [212], Qt.Vertical)
        self.statusBar().addPermanentWidget(label("WeldStudio   /   MVP-2      mm   ·   deg     "))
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
        action(file, "csv", "导入 CSV", "csv", self.csv_dialog)
        action(file, "export", "导出 CSV", "csv", self.export_dialog)
        bar.addSeparator()
        action(work, "detect", "识别角焊缝", "auto", self.detect, "F6")
        action(work, "create", "从选中边创建", "seam", self.create_selected, "Ctrl+Return", False)
        action(work, "flip", "翻转方向", "flip", self.flip, None, False)
        action(work, "delete", "删除焊缝", "trash", self.remove_weld, None, False)
        check = action(work, "check", "碰撞检测", "check", self.run_check, "F7")
        bar.widgetForAction(check).setObjectName("run")
        robot = self.menuBar().addMenu("工作站")
        action(robot, "add_arm", "向当前工程添加 weld6_demo", "robot", self.add_arm, toolbar=False)
        action(robot, "generate_one", "仅为选中焊缝生成轨迹", "path",
               lambda: self.station.generate([self.active()] if self.active() else []), toolbar=False)
        action(robot, "generate", "生成轨迹", "path", lambda: self.station.generate())
        scan = action(robot, "scan", "整机规划与扫描", "check", lambda: self.station.start(), "F8")
        bar.widgetForAction(scan).setObjectName("run")
        action(robot, "cancel_scan", "取消扫描", "stop", lambda: self.station.cancel())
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
        for txt, color in [("选中", "#0063dc"), ("安全", "#07855e"), ("碰撞", "#d12740")]:
            legend.addWidget(QLabel(f'<font color="{color}">●</font> {txt}   '))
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

    def set_project(self, project, path=None):
        geometry = {p.id: read_geometry(p) for p in project.parts}
        kin = load_arm(project)
        self.station.clear()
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
        from weldstudio.core.models import IDENTITY
        if self.project.robots:
            raise WeldError("ERR_PROGRAM", "工程已包含机器人")
        template = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
        if any(k in self.project.assets and self.project.assets[k] != v for k, v in template.assets.items()):
            raise WeldError("ERR_ASSET_PATH", "现有资产与示例机器人同名")
        self.project.robots.append(template.robots[0])
        self.project.assets.update(template.assets)
        cell = self.project.cell
        if tuple(cell.tcp_matrix) == IDENTITY:
            cell.tcp_matrix = (1., 0., 0., -.09*cell.length_mm, 0., -1., 0., 0.,
                               0., 0., -1., cell.length_mm+cell.stickout_clearance_mm, 0., 0., 0., 1.)
        self.set_project(self.project, self.path)
        self.modified()
        self.log("已添加 weld6_demo 和法兰标定。请核对基座及 TCP 后生成轨迹。")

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
        path = QFileDialog.getOpenFileName(self, "导入工件", "", "工件 (*.step *.stp *.stl)")[0]
        if path:
            self.add_part(path)

    def add_part(self, path):
        part, geo = import_part(path)
        self.geometry[part.id] = geo
        if not self.project.parts and self.project.name == "未命名工程":
            self.project.name = Path(path).stem
        self.project.parts.append(part)
        self.modified()
        self.invalidate()
        if self.station.kin:
            self.station.edited(rebuild=True)
        self.clear_pick()
        self.select("part", part, reset=True)
        self.stage(2)
        self.log(f"已导入 {part.name}    /    {len(geo.solids)} 实体    {len(geo.faces)} 曲面    {len(geo.edges)} 边")

    def csv_dialog(self):
        path = QFileDialog.getOpenFileName(self, "导入焊缝", "", "CSV (*.csv)")[0]
        if path:
            self.append_welds(read_csv(path, self.project))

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
                f"面 F{key} · {geo.faces[key].kind if geo.faces else 'STL 三角形'}")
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

    def flip(self):
        if self.active():
            self.active().flip()
            self.geometry_changed()
            self.properties.show_object(self.selected)
            self.log("已翻转行走方向")

    def remove_weld(self):
        if self.active():
            uid = self.active().id
            self.project.welds.remove(self.active())
            self.project.programs[:] = [p for p in self.project.programs
                                       if not any(s.weld_id == uid for s in p.segments)]
            self.modified()
            self.invalidate()
            if self.station.kin:
                self.station.rebuild()
            self.first_weld()
            self.log("已删除所选焊缝")

    def new_setting(self, kind, existing=None, name=None):
        s = self.guard(lambda: edit_setting(self.project, kind, self, existing, name))
        if s:
            self.modified()
            if existing and kind == "weld_process":
                self.station.sync_process(self.project.welds)
            self.select("setting", s)

    def drop_setting(self, s):
        self.project.change_setting(s)
        self.modified()
        if s.kind == "weld_process":
            self.station.sync_process(self.project.welds)
        self.select("library", s.kind)

    def visible(self, p, state):
        p.visible = state
        self.clear_pick()
        self.modified()
        self.refresh_tree()
        self.draw()
        self.log("显隐只影响视图，隐藏部件仍参与碰撞检测")

    def toggle_scene(self, key):
        setattr(self.viewport, key, self.actions_by_key[key].isChecked())
        self.draw()

    def draw(self, reset=False):
        if self.station.kin:
            self.station.draw(reset)
        else:
            self.viewport.draw(self.project, self.geometry, self.active(), self.reports, self.sample, reset)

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
            self.draw()
            if self.selected == ("part", p):
                self.properties.show_object(self.selected)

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
        if self.station.kin:
            station = node(self.tree, "机器人工作站", "robot")
            node(station, self.station.kin.model.name, "robot", ("cell", None))
            for pos in self.project.positioners:
                node(station, f"{pos.id}   ·   {pos.kind}", "flip", ("cell", None))
            for fixture in self.project.fixtures:
                node(station, fixture.name, "cube", ("cell", None))
            program = self.station.program
            segments = program.segments if program else []
            root = node(self.tree, f"轨迹程序   ·   {len(segments)}", "path")
            names = {w.id: w.name for w in self.project.welds}
            for i, s in enumerate(segments):
                node(root, f"{i+1:02}   {PHASE[s.phase]}   {names.get(s.weld_id, '')}",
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
        self.reports = check_project(self.project, self.geometry)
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
