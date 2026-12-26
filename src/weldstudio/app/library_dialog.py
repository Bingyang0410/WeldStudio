"""Desktop Model & Asset Library dialog connecting robot_lib and user model storage."""
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton,
    QSplitter, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from weldstudio import EXAMPLES
from weldstudio.core.model_library import (
    CATEGORIES, LibraryItem, add_library_item, delete_library_item,
    library_item_file, list_library_items, read_library_thumbnail,
    resolve_model_lib_dir,
)
from weldstudio.core.models import WeldError
from weldstudio.core.standard_scenes import list_standard_scene_files, list_standard_scenes
from weldstudio.robot.robot_lib import (
    default_layout_assets, discover_robot_templates, inspect_component_archive,
    list_brand_scripts, list_cad_samples, list_machine_components,
    list_rl_assets, list_robot_components, read_archive_thumbnail,
)
from weldstudio.robot.platforms import PLATFORM_PRESETS, render_preset_thumbnail
from .style import icon


def _fmt_size(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.2f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes} B"


def _set_preview(label: QLabel, data: bytes | None, placeholder: str):
    if data:
        pix = QPixmap()
        if pix.loadFromData(data):
            scaled = pix.scaled(label.width() - 8, label.height() - 8,
                                Qt.KeepAspectRatio, Qt.SmoothTransformation)
            label.setPixmap(scaled)
            return
    label.setPixmap(QPixmap())
    label.setText(placeholder)


class _AddModelDialog(QDialog):
    def __init__(self, parent, files: list[str]):
        super().__init__(parent)
        self.setWindowTitle("模型入库设置")
        self.setMinimumWidth(420)
        layout = QFormLayout(self)
        summary = Path(files[0]).name if len(files) == 1 else f"已选择 {len(files)} 个文件"
        layout.addRow("源文件", QLabel(summary))
        self.name_edit = QLineEdit(Path(files[0]).stem if len(files) == 1 else "")
        self.name_edit.setPlaceholderText("多文件入库时自动使用各自文件名")
        self.name_edit.setEnabled(len(files) == 1)
        layout.addRow("名称", self.name_edit)
        self.category = QComboBox()
        for key, title in CATEGORIES:
            self.category.addItem(title, key)
        layout.addRow("分类", self.category)
        self.notes = QLineEdit()
        self.notes.setPlaceholderText("可选备注（如型号、安装基座说明）")
        layout.addRow("备注", self.notes)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("确认入库")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)


class LibraryDialog(QDialog):
    """Unified browser for discovered local asset databases and the user's CAD model library."""

    def __init__(self, main_window, *, model_lib_root=None, component_root=None, robot_lib_root=None):
        super().__init__(main_window)
        self.main_window = main_window
        self.model_lib_root = model_lib_root
        self.component_root = component_root
        self.robot_lib_root = robot_lib_root
        self._archive_cache: dict[Path, tuple[bool, list[str], bytes | None, str]] = {}
        self.setWindowTitle("模型与资产库 — WeldStudio")
        self.setWindowIcon(icon("library"))
        self.resize(1080, 680)

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_asset_tab(), "资产数据库浏览器")
        self.tabs.addTab(self._build_user_tab(), "自主三维模型库")
        root_layout.addWidget(self.tabs, 1)

        footer = QHBoxLayout()
        self.status_label = QLabel("")
        self.status_label.setObjectName("hint")
        footer.addWidget(self.status_label, 1)
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root_layout.addLayout(footer)

        self.refresh_assets()
        self.refresh_user_library()

    # ── Tab 1: Discovered local asset databases (robot_lib + built-in examples) ──

    def _build_asset_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(6, 8, 6, 6)
        layout.setSpacing(8)

        bar = QHBoxLayout()
        self.asset_search = QLineEdit()
        self.asset_search.setPlaceholderText("搜索工作台、垫块、底座、机器人或 CAD 样例…")
        self.asset_search.textChanged.connect(self._filter_asset_tree)
        bar.addWidget(self.asset_search, 1)
        refresh_btn = QPushButton("刷新索引")
        refresh_btn.clicked.connect(self.refresh_assets)
        bar.addWidget(refresh_btn)
        layout.addLayout(bar)

        splitter = QSplitter(Qt.Horizontal)
        self.asset_tree = QTreeWidget()
        self.asset_tree.setHeaderLabels(["资产名称", "类型 / 数量"])
        self.asset_tree.setColumnWidth(0, 360)
        self.asset_tree.currentItemChanged.connect(self._on_asset_selected)
        self.asset_tree.itemDoubleClicked.connect(self._on_asset_double_clicked)
        splitter.addWidget(self.asset_tree)

        detail = QWidget()
        detail.setObjectName("panel")
        dl = QVBoxLayout(detail)
        dl.setContentsMargins(14, 12, 14, 12)
        dl.setSpacing(10)

        self.asset_title = QLabel("请选择左侧资产项")
        self.asset_title.setObjectName("title")
        self.asset_title.setWordWrap(True)
        dl.addWidget(self.asset_title)

        self.asset_badge = QLabel("")
        self.asset_badge.setVisible(False)
        dl.addWidget(self.asset_badge, 0, Qt.AlignLeft)

        self.asset_preview = QLabel("暂无缩略图预览")
        self.asset_preview.setAlignment(Qt.AlignCenter)
        self.asset_preview.setFixedSize(360, 230)
        self.asset_preview.setStyleSheet(
            "background:#f4f7fb; border:1px solid #d5dfea; border-radius:6px; color:#5c7490;"
        )
        dl.addWidget(self.asset_preview, 0, Qt.AlignHCenter)

        self.asset_info = QPlainTextEdit()
        self.asset_info.setReadOnly(True)
        dl.addWidget(self.asset_info, 1)

        actions = QHBoxLayout()
        self.btn_asset_import = QPushButton("导入到 3D 视口")
        self.btn_asset_import.setObjectName("primary")
        self.btn_asset_import.setEnabled(False)
        self.btn_asset_import.clicked.connect(lambda: self._import_selected_asset(xcaf=False))
        actions.addWidget(self.btn_asset_import)

        self.btn_asset_xcaf = QPushButton("XCAF 装配体导入")
        self.btn_asset_xcaf.setEnabled(False)
        self.btn_asset_xcaf.clicked.connect(lambda: self._import_selected_asset(xcaf=True))
        actions.addWidget(self.btn_asset_xcaf)

        self.btn_asset_save_user = QPushButton("收录到自主模型库")
        self.btn_asset_save_user.setEnabled(False)
        self.btn_asset_save_user.clicked.connect(self._collect_asset_to_user_lib)
        actions.addWidget(self.btn_asset_save_user)
        dl.addLayout(actions)
        self.btn_asset_robot = QPushButton("作为工作站机器人加载")
        self.btn_asset_robot.setEnabled(False)
        self.btn_asset_robot.clicked.connect(self._load_station_robot)
        dl.addWidget(self.btn_asset_robot)
        self.btn_platform_mount = QPushButton("装配到当前工作站")
        self.btn_platform_mount.setObjectName("primary")
        self.btn_platform_mount.hide()
        self.btn_platform_mount.setEnabled(False)
        self.btn_platform_mount.clicked.connect(self._mount_platform)
        dl.addWidget(self.btn_platform_mount)

        splitter.addWidget(detail)
        splitter.setSizes([560, 480])
        layout.addWidget(splitter, 1)
        return page

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "asset_preview"):
            size = max(360, min(820, int(self.width()*.4), int(self.height()*.65)))
            self.asset_preview.setFixedSize(size, int(size*.64))
            current = self._selected_asset()
            if current and current[0] == "platform":
                _set_preview(self.asset_preview, render_preset_thumbnail(current[1]), "平台缩略图")

    def refresh_assets(self):
        self._archive_cache.clear()
        self.asset_tree.clear()

        def group(parent, title, count_text, glyph="open"):
            item = QTreeWidgetItem(parent, [title, count_text])
            item.setIcon(0, icon(glyph))
            item.setData(0, Qt.UserRole, None)
            return item

        def leaf(parent, title, tag, kind, path: Path, glyph="cube"):
            item = QTreeWidgetItem(parent, [title, tag])
            item.setIcon(0, icon(glyph))
            item.setData(0, Qt.UserRole, (kind, path))
            return item

        platform_root = group(self.asset_tree, "标准焊接工作平台与支撑（内置 · 可一键装配）",
                              f"{len(PLATFORM_PRESETS)} 项", "settings")
        for preset in PLATFORM_PRESETS:
            item = QTreeWidgetItem(platform_root, [preset.name, preset.dims_summary])
            item.setIcon(0, icon("cube"))
            item.setData(0, Qt.UserRole, ("platform", preset.id))
        platform_root.setExpanded(True)

        std_scenes = list_standard_scenes()
        std_files = list_standard_scene_files()
        if std_scenes or std_files:
            std_root = group(
                self.asset_tree,
                "标准验证场景（中科 1.0 / 动臂斗杆 · 秒级建站）",
                f"{len(std_scenes)} 场景 / {len(std_files)} 模型",
                "robot",
            )
            for spec in std_scenes:
                item = QTreeWidgetItem(std_root, [f"一键搭建 · {spec.name}", spec.summary])
                item.setIcon(0, icon("robot"))
                item.setData(0, Qt.UserRole, ("std_scene", spec.id))
            for scene_label, title, p in std_files:
                leaf(std_root, title, f"{scene_label} · {p.suffix.upper().lstrip('.')}", "cad", p, "cube")
            std_root.setExpanded(True)

        # 1. CAD samples (built-in examples + robot_lib CAD samples)
        example_cads = sorted(
            (p for p in EXAMPLES.iterdir() if p.is_file() and p.suffix.lower() in {".step", ".stp", ".igs", ".iges", ".stl"}),
            key=lambda p: p.name.casefold(),
        ) if EXAMPLES.is_dir() else []
        vendor_cads = list_cad_samples()
        cad_total = len(example_cads) + len(vendor_cads)
        cad_root = group(self.asset_tree, "CAD 模型样例（可直接导入 3D）", f"{cad_total} 项", "cube")
        for p in example_cads:
            leaf(cad_root, p.name, f"内置示例 · {p.suffix.upper().lstrip('.')}", "cad", p, "cube")
        for p in vendor_cads:
            leaf(cad_root, p.name, f"资产样例 · {p.suffix.upper().lstrip('.')}", "cad", p, "cube")
        cad_root.setExpanded(True)

        # 2. Robot component library by brand
        robots = list_robot_components(self.component_root)
        # Candidate status comes from the index, not an arbitrary folder name.
        # The main chain is validated on load, never decoded while browsing.
        self._arm_candidates = {path for paths in robots.values() for path in paths}
        robot_total = sum(len(v) for v in robots.values())
        robot_root = group(
            self.asset_tree,
            "机器人组件库（可导入 3D）",
            f"{len(robots)} 品牌 / {robot_total} 项",
            "robot",
        )
        for brand, paths in robots.items():
            bnode = group(robot_root, brand, f"{len(paths)} 项", "open")
            for p in paths:
                leaf(bnode, p.stem, p.suffix.upper().lstrip("."), "component", p, "robot")
        robot_root.setExpanded(True)

        # 3. Machine / workcell components
        machines = list_machine_components(self.component_root)
        machine_root = group(
            self.asset_tree,
            "设备与工作站组件（Machine）",
            f"{len(machines)} 项",
            "settings",
        )
        for p in machines:
            leaf(machine_root, p.stem, p.suffix.upper().lstrip("."), "component", p, "cube")

        # 4. Layouts / local RobotLib templates
        templates = discover_robot_templates(self.robot_lib_root)
        self._arm_candidates.update(templates)
        layout_assets = default_layout_assets()
        extra_archives = []
        if layout_assets["archive"].is_file():
            extra_archives.append(("默认布局 · DefaultLayout", layout_assets["archive"]))
        for p in templates:
            extra_archives.append((f"本地模板 · {p.stem}", p))
        if extra_archives:
            tpl_root = group(self.asset_tree, "场景布局与模板（HEMZ）", f"{len(extra_archives)} 项", "open")
            for title, p in extra_archives:
                leaf(tpl_root, title, p.suffix.upper().lstrip("."), "component", p, "open")

        # 5. Brand scripts (read-only index)
        scripts = list_brand_scripts()
        script_total = sum(len(v) for v in scripts.values())
        script_root = group(
            self.asset_tree,
            "品牌脚本目录（只读索引）",
            f"{len(scripts)} 品牌 / {script_total} 项",
            "csv",
        )
        for brand, paths in scripts.items():
            bnode = group(script_root, brand, f"{len(paths)} 项", "open")
            for p in paths:
                leaf(bnode, p.name, "PY", "script", p, "csv")

        # 6. RL data assets (read-only index)
        rl_items = list_rl_assets()
        if rl_items:
            rl_root = group(self.asset_tree, "算法数据快照（只读索引）", f"{len(rl_items)} 项", "settings")
            for p in rl_items:
                leaf(rl_root, p.name, p.suffix.upper().lstrip(".") or "FILE", "data", p, "settings")

        total = (len(PLATFORM_PRESETS) + cad_total + robot_total + len(machines) + len(extra_archives)
                 + script_total + len(rl_items))
        self.status_label.setText(
            f"已索引本地资产共 {total} 项（内置平台 {len(PLATFORM_PRESETS)} · CAD 样例 {cad_total} · 机器人组件 {robot_total} · "
            f"设备组件 {len(machines)} · 品牌脚本 {script_total}）"
        )
        if self.asset_search.text().strip():
            self._filter_asset_tree(self.asset_search.text())

    def _filter_asset_tree(self, query: str):
        needle = query.strip().casefold()

        def visit(item: QTreeWidgetItem) -> bool:
            if item.childCount() == 0:
                matched = not needle or needle in item.text(0).casefold() or needle in item.text(1).casefold()
                item.setHidden(not matched)
                return matched
            parent_hit = bool(needle and needle in item.text(0).casefold())
            any_child = False
            for idx in range(item.childCount()):
                child = item.child(idx)
                if parent_hit:
                    child.setHidden(False)
                    any_child = True
                elif visit(child):
                    any_child = True
            item.setHidden(not any_child)
            if needle and any_child:
                item.setExpanded(True)
            return any_child

        for i in range(self.asset_tree.topLevelItemCount()):
            visit(self.asset_tree.topLevelItem(i))

    def _inspect_cached(self, path: Path):
        if path not in self._archive_cache:
            try:
                members = inspect_component_archive(path)
                thumb = read_archive_thumbnail(path)
                self._archive_cache[path] = (True, members, thumb, "")
            except WeldError as exc:
                self._archive_cache[path] = (False, [], None, str(exc))
            except OSError as exc:
                self._archive_cache[path] = (False, [], None, str(exc))
        return self._archive_cache[path]

    def _selected_asset(self):
        item = self.asset_tree.currentItem()
        if item is None:
            return None
        return item.data(0, Qt.UserRole)

    def _set_badge(self, text: str, color: str, bg: str):
        self.asset_badge.setText(text)
        self.asset_badge.setStyleSheet(
            f"color:{color}; background:{bg}; border-radius:4px; padding:4px 8px; font-weight:600;"
        )
        self.asset_badge.setVisible(True)

    def _on_asset_selected(self, current, _prev=None):
        payload = current.data(0, Qt.UserRole) if current is not None else None
        self.btn_asset_robot.setEnabled(False)
        self.btn_asset_import.setEnabled(False)
        self.btn_asset_xcaf.setEnabled(False)
        self.btn_asset_save_user.setEnabled(False)
        platform = bool(payload and payload[0] in {"platform", "std_scene"})
        for widget in (self.btn_asset_import, self.btn_asset_xcaf, self.btn_asset_save_user, self.btn_asset_robot):
            widget.setVisible(not platform)
        self.btn_platform_mount.setVisible(platform)
        self.btn_platform_mount.setEnabled(False)
        if not payload:
            self.asset_title.setText(current.text(0) if current else "请选择左侧资产项")
            self.asset_badge.setVisible(False)
            _set_preview(self.asset_preview, None, "请选择具体资产查看预览与详情")
            self.asset_info.setPlainText("")
            return

        kind, path = payload
        if kind == "std_scene":
            spec = next((s for s in list_standard_scenes() if s.id == path), None)
            if spec is None:
                self.asset_info.setPlainText("标准场景缓存已变化，请重新打开模型库。")
                self.btn_platform_mount.setEnabled(False)
                return
            self.asset_title.setText(spec.name)
            self._set_badge("标准验证工作站 · 一键秒级搭建", "#087755", "#e2f7f0")
            _set_preview(self.asset_preview, None, f"{spec.name}\n\n{spec.summary}\n点击下方按钮一键装配")
            self.asset_info.setPlainText(
                f"场景标识：{spec.id}\n配置摘要：{spec.summary}\n\n{spec.description}\n\n"
                "装配后全部夹具与导轨即刻参与 F7/F8 物理碰撞校验，并随 .weldproj 工程无损保存。"
            )
            self.btn_platform_mount.setText("一键装配标准场景")
            self.btn_platform_mount.setEnabled(True)
            return
        if kind == "platform":
            self.btn_platform_mount.setText("装配到当前工作站")
            preset = next(p for p in PLATFORM_PRESETS if p.id == path)
            self.asset_title.setText(preset.name)
            self._set_badge("内置参数化平台 · 可一键装配", "#087755", "#e2f7f0")
            _set_preview(self.asset_preview, render_preset_thumbnail(path), "平台缩略图")
            self.asset_info.setPlainText(f"类别：{preset.category}\n尺寸：{preset.dims_summary}\n\n{preset.description}\n\n"
                                         "装配后随工程保存。更换平台后，请重新规划并检查碰撞。")
            self.btn_platform_mount.setEnabled(True)
            return
        size_text = _fmt_size(path.stat().st_size) if path.is_file() else "缺失"
        self.asset_title.setText(path.name)

        if kind == "cad":
            ext = path.suffix.lower().lstrip(".")
            self._set_badge(f"标准 CAD · {ext.upper()} · 可直接导入 3D", "#087755", "#e2f7f0")
            _set_preview(self.asset_preview, None, f"标准 {ext.upper()} 模型\n点击下方按钮导入 3D 视口")
            self.asset_info.setPlainText(
                f"类型：标准 CAD 交换文件 ({ext.upper()})\n"
                f"文件大小：{size_text}\n"
                f"路径：{path}\n\n"
                "支持直接导入到 WeldStudio 3D 视口进行查看、焊缝识别与碰撞检查，"
                "也可收录到「自主三维模型库」自动生成缩略图。"
            )
            self.btn_asset_import.setEnabled(True)
            self.btn_asset_xcaf.setEnabled(ext in {"step", "stp"})
            self.btn_asset_save_user.setEnabled(True)
        elif kind == "component":
            valid, members, thumb, err = self._inspect_cached(path)
            if valid:
                self._set_badge("容器头校验通过 · 可导入 3D 视口", "#087755", "#e2f7f0")
                self.btn_asset_robot.setEnabled(path in self._arm_candidates)
                self.btn_asset_import.setEnabled(True)
                self.btn_asset_save_user.setEnabled(True)
                _set_preview(self.asset_preview, thumb, "容器内无 picture.bmp 缩略图")
                lines = [
                    f"类型：只读组件容器 ({path.suffix.upper().lstrip('.')})",
                    f"文件大小：{size_text}",
                    f"路径：{path}",
                    f"容器成员 ({len(members)})：{', '.join(members)}",
                    "",
                    "双击导入已装配的三角网格，也可收录到自主三维模型库。"
                    "选中含有效关节链的机器人后，可在右侧调节姿态、生成轨迹并回放。",
                ]
                if self.btn_asset_robot.isEnabled():
                    lines.append("作为工作站机器人加载时会检查关节链，替换当前机械臂、挂载焊枪并清除旧臂程序。")
                self.asset_info.setPlainText("\n".join(lines))
            else:
                self._set_badge("容器损坏 / 截断 · 已拦截", "#ba1f37", "#fde8ec")
                _set_preview(self.asset_preview, None, "无法读取缩略图（归档校验失败）")
                self.asset_info.setPlainText(
                    f"类型：只读组件容器 ({path.suffix.upper().lstrip('.')})\n"
                    f"文件大小：{size_text}\n"
                    f"路径：{path}\n"
                    f"校验错误：{err}\n\n"
                    "该文件在源盘存在截断或结构异常，已按安全策略拒绝读取。"
                )
        else:
            label = "品牌后处理脚本（只读索引）" if kind == "script" else "算法数据文件（只读索引）"
            self._set_badge(label, "#4a6178", "#eef3f8")
            _set_preview(self.asset_preview, None, "非图形资产（无缩略图）")
            self.asset_info.setPlainText(
                f"类型：{label}\n"
                f"文件大小：{size_text}\n"
                f"路径：{path}\n\n"
                "说明：按安全策略仅提供只读目录索引，不自动导入或执行第三方脚本。"
            )

    def _on_asset_double_clicked(self, item, _column):
        payload = item.data(0, Qt.UserRole) if item else None
        if payload and payload[0] in {"platform", "std_scene"}:
            self._mount_platform()
            return
        if payload and payload[0] in {"cad", "component"} and self.btn_asset_import.isEnabled():
            self._import_selected_asset(xcaf=False)

    def _mount_platform(self):
        payload = self._selected_asset()
        if payload and payload[0] == "platform":
            if self.main_window.guard(lambda: self.main_window.mount_platform_preset(payload[1])):
                self.accept()
        elif payload and payload[0] == "std_scene":
            if self.main_window.guard(lambda: self.main_window.load_standard_scene(payload[1])):
                self.accept()

    def _import_selected_asset(self, *, xcaf: bool):
        payload = self._selected_asset()
        button = self.btn_asset_xcaf if xcaf else self.btn_asset_import
        if not payload or not button.isEnabled():
            return
        _, path = payload
        before = len(self.main_window.project.parts)
        if xcaf:
            self.main_window.guard(lambda: self.main_window.import_xcaf_assembly(str(path)))
        else:
            self.main_window.guard(lambda: self.main_window.add_part(str(path)))
        if payload[0] == "component" and len(self.main_window.project.parts) > before:
            self.accept()

    def _collect_asset_to_user_lib(self):
        payload = self._selected_asset()
        if not payload or not self.btn_asset_save_user.isEnabled():
            return
        _, path = payload
        self._add_files_to_user_lib([str(path)])

    # ── Tab 2: User-managed clean-room 3D CAD Model Library ──

    def _build_user_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(6, 8, 6, 6)
        layout.setSpacing(8)

        bar = QHBoxLayout()
        self.user_category = QComboBox()
        self.user_category.addItem("全部分类", None)
        for key, title in CATEGORIES:
            self.user_category.addItem(title, key)
        self.user_category.currentIndexChanged.connect(self.refresh_user_library)
        bar.addWidget(self.user_category)

        self.user_search = QLineEdit()
        self.user_search.setPlaceholderText("搜索自主模型库名称或备注…")
        self.user_search.textChanged.connect(self.refresh_user_library)
        bar.addWidget(self.user_search, 1)

        add_btn = QPushButton("入库模型…")
        add_btn.setObjectName("primary")
        add_btn.clicked.connect(self._prompt_add_models)
        bar.addWidget(add_btn)

        self.btn_user_delete = QPushButton("删除")
        self.btn_user_delete.setObjectName("danger")
        self.btn_user_delete.setEnabled(False)
        self.btn_user_delete.clicked.connect(self._delete_selected_user_item)
        bar.addWidget(self.btn_user_delete)

        open_dir_btn = QPushButton("打开库目录")
        open_dir_btn.clicked.connect(self._open_user_lib_dir)
        bar.addWidget(open_dir_btn)
        layout.addLayout(bar)

        splitter = QSplitter(Qt.Horizontal)
        self.user_tree = QTreeWidget()
        self.user_tree.setHeaderLabels(["名称", "分类", "格式", "尺寸 (mm)", "大小"])
        self.user_tree.setColumnWidth(0, 210)
        self.user_tree.setColumnWidth(1, 76)
        self.user_tree.setColumnWidth(2, 58)
        self.user_tree.setColumnWidth(3, 140)
        self.user_tree.currentItemChanged.connect(self._on_user_selected)
        self.user_tree.itemDoubleClicked.connect(lambda *_: self._import_selected_user_item(xcaf=False))
        splitter.addWidget(self.user_tree)

        detail = QWidget()
        detail.setObjectName("panel")
        dl = QVBoxLayout(detail)
        dl.setContentsMargins(14, 12, 14, 12)
        dl.setSpacing(10)

        self.user_title = QLabel("自主三维模型库为空")
        self.user_title.setObjectName("title")
        self.user_title.setWordWrap(True)
        dl.addWidget(self.user_title)

        self.user_preview = QLabel("点击左上角「入库模型…」\n添加 CAD / HECZ / HEMZ 到自主模型库")
        self.user_preview.setAlignment(Qt.AlignCenter)
        self.user_preview.setFixedSize(360, 230)
        self.user_preview.setStyleSheet(
            "background:#f4f7fb; border:1px solid #d5dfea; border-radius:6px; color:#5c7490;"
        )
        dl.addWidget(self.user_preview, 0, Qt.AlignHCenter)

        self.user_info = QPlainTextEdit()
        self.user_info.setReadOnly(True)
        dl.addWidget(self.user_info, 1)

        actions = QHBoxLayout()
        self.btn_user_import = QPushButton("导入到 3D 视口")
        self.btn_user_import.setObjectName("primary")
        self.btn_user_import.setEnabled(False)
        self.btn_user_import.clicked.connect(lambda: self._import_selected_user_item(xcaf=False))
        actions.addWidget(self.btn_user_import)

        self.btn_user_xcaf = QPushButton("XCAF 装配体导入")
        self.btn_user_xcaf.setEnabled(False)
        self.btn_user_xcaf.clicked.connect(lambda: self._import_selected_user_item(xcaf=True))
        actions.addWidget(self.btn_user_xcaf)
        dl.addLayout(actions)

        splitter.addWidget(detail)
        splitter.setSizes([560, 480])
        layout.addWidget(splitter, 1)
        return page

    def refresh_user_library(self):
        cat = self.user_category.currentData()
        needle = self.user_search.text().strip().casefold()
        items = list_library_items(self.model_lib_root, category=cat)
        self.user_tree.clear()
        for entry in items:
            if needle and needle not in entry.name.casefold() and needle not in entry.notes.casefold():
                continue
            dx, dy, dz = entry.dims_mm
            row = QTreeWidgetItem(self.user_tree, [
                entry.name,
                entry.category_label,
                entry.format.upper(),
                f"{dx:.1f} × {dy:.1f} × {dz:.1f}",
                _fmt_size(entry.size_bytes),
            ])
            row.setIcon(0, icon("robot" if entry.category == "robot" else "cube"))
            row.setData(0, Qt.UserRole, entry)
        if self.user_tree.topLevelItemCount():
            self.user_tree.setCurrentItem(self.user_tree.topLevelItem(0))
        else:
            self._on_user_selected(None)

    def _selected_user_item(self) -> LibraryItem | None:
        row = self.user_tree.currentItem()
        return row.data(0, Qt.UserRole) if row is not None else None

    def _on_user_selected(self, current, _prev=None):
        entry: LibraryItem | None = current.data(0, Qt.UserRole) if current is not None else None
        has_item = entry is not None
        self.btn_user_delete.setEnabled(has_item)
        self.btn_user_import.setEnabled(has_item)
        self.btn_user_xcaf.setEnabled(has_item and entry.format in {"step", "stp"})
        if not has_item:
            self.user_title.setText("自主三维模型库暂无匹配项")
            _set_preview(self.user_preview, None, "点击左上角「入库模型…」\n添加 CAD / HECZ / HEMZ 模型")
            self.user_info.setPlainText(f"本地存储目录：{resolve_model_lib_dir(self.model_lib_root)}")
            return
        self.user_title.setText(f"{entry.name}  ({entry.category_label})")
        thumb = read_library_thumbnail(entry.id, self.model_lib_root)
        _set_preview(self.user_preview, thumb, "暂无 3D 缩略图")
        dx, dy, dz = entry.dims_mm
        skip_line = f"\n跳过退化面：{entry.skipped_faces}" if entry.skipped_faces else ""
        self.user_info.setPlainText(
            f"分类：{entry.category_label}    格式：{entry.format.upper()}    大小：{_fmt_size(entry.size_bytes)}\n"
            f"包围盒尺寸：{dx:.2f} × {dy:.2f} × {dz:.2f} mm\n"
            f"拓扑统计：{entry.solids} 实体 / {entry.faces} 曲面 / {entry.edges} 边 / {entry.triangles} 三角面{skip_line}\n"
            f"源文件：{entry.source_filename}\n"
            f"入库时间：{entry.created_at}\n"
            f"备注：{entry.notes or '无'}\n"
            f"SHA-256：{entry.sha256[:16]}…"
        )

    def _prompt_add_models(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择要入库的 3D 模型", "", "三维模型 (*.step *.stp *.igs *.iges *.stl *.hecz *.hemz)"
        )
        if files:
            self._add_files_to_user_lib(files)

    def _load_station_robot(self):
        selected = self._selected_asset()
        if selected and selected[0] == "component" and self.btn_asset_robot.isEnabled():
            win = self.main_window
            if win.guard(lambda: win.set_workstation_robot_from_hecz(selected[1])):
                self.accept()

    def _add_files_to_user_lib(self, files: list[str]):
        dlg = _AddModelDialog(self, files)
        if len(files) == 1 and Path(files[0]).suffix.lower() in {".hecz", ".hemz"}:
            category = "robot" if "Robot" in Path(files[0]).parts else "workbench"
            dlg.category.setCurrentIndex(dlg.category.findData(category))
        if not dlg.exec():
            return
        category = dlg.category.currentData()
        notes = dlg.notes.text().strip()
        single_name = dlg.name_edit.text().strip() if len(files) == 1 else None
        QApplication.setOverrideCursor(Qt.WaitCursor)
        added = 0
        try:
            for path in files:
                add_library_item(
                    path,
                    name=single_name,
                    category=category,
                    notes=notes,
                    root=self.model_lib_root,
                )
                added += 1
        except (WeldError, OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "入库未完成", str(exc))
        finally:
            QApplication.restoreOverrideCursor()
        if added:
            self.refresh_user_library()
            self.tabs.setCurrentIndex(1)
            self.main_window.log(f"已向自主模型库入库 {added} 个模型")

    def _delete_selected_user_item(self):
        entry = self._selected_user_item()
        if entry is None:
            return
        delete_library_item(entry.id, self.model_lib_root)
        self.refresh_user_library()
        self.main_window.log(f"已从自主模型库移除 {entry.name}")

    def _open_user_lib_dir(self):
        folder = resolve_model_lib_dir(self.model_lib_root)
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _import_selected_user_item(self, *, xcaf: bool):
        entry = self._selected_user_item()
        if entry is None:
            return
        path = library_item_file(entry, self.model_lib_root)
        before = len(self.main_window.project.parts)
        if xcaf:
            self.main_window.guard(lambda: self.main_window.import_xcaf_assembly(str(path)))
        else:
            self.main_window.guard(lambda: self.main_window.add_part(str(path)))
        if entry.format in {"hecz", "hemz"} and len(self.main_window.project.parts) > before:
            self.accept()


def open_library_dialog(main_window):
    dialog = LibraryDialog(main_window)
    dialog.exec()
    return dialog
