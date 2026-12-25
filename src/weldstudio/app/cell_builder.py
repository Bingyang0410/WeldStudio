"""Edit a private copy of the cell, then validate and install it in one operation."""
from copy import deepcopy
from dataclasses import replace
from functools import partial

import numpy as np
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFormLayout, QGridLayout, QHBoxLayout, QLineEdit,
    QListWidget, QScrollArea, QSizePolicy, QTabWidget, QVBoxLayout, QWidget,
)

from weldstudio.core.models import (CorrectionResult, Fixture, IDENTITY, Positioner,
                                    PositionerAxis, WeldError)
from weldstudio.core.project_io import validate_project
from weldstudio.core.schema import check_matrix
from weldstudio.correction import manual_correction
from weldstudio.correction.common import parameters
from weldstudio.robot.mount import torch_mount
from weldstudio.robot.platforms import (
    ENV_GANTRY, ENV_PEDESTAL, GANTRY_TRACK, PLATFORM_PRESETS, cleanup_env_assets, is_platform, mount_platform_preset,
    render_preset_thumbnail,
)
from .properties import button, label, number

FIXTURES = {"box": "长方体", "cylinder": "圆柱体"}
PLATFORMS = {"turntable": "单轴回转台", "positioner_2axis": "双轴变位机", "linear_track": "直线导轨"}


def _pose(values):
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise WeldError("ERR_INVALID_MATRIX", "需要六维位姿或 4×4 矩阵") from exc
    if raw.shape == (6,):
        return manual_correction(*values).offset_matrix
    if raw.shape not in ((16,), (4, 4)):
        raise WeldError("ERR_INVALID_MATRIX", "需要六维位姿或 4×4 矩阵")
    result = tuple(raw.ravel().tolist())
    check_matrix(result)
    return result


def _coordinate(value, suffix=""):
    box = number(value, -1e9, 1e9, suffix, 5)
    box.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
    box.setMinimumWidth(115)
    return box


def _pose_fields(column, title, initial, setter):
    column.addWidget(label(title, "label"))
    grid = QGridLayout()
    column.addLayout(grid)
    boxes, values = [], []

    def load(pose):
        nonlocal initial
        initial = pose
        values[:] = parameters(CorrectionResult(pose, "manual", 1.))
        for box, value in zip(boxes, values):
            with QSignalBlocker(box):
                box.setValue(value)

    def update(index, value):
        nonlocal initial
        values[index] = value
        if index < 3:
            # Translation alone must never quantize a saved rotation.
            m = list(initial)
            m[3:12:4] = values[:3]
            initial = tuple(m)
        else:
            initial = _pose(values)
        setter(initial)

    for i, axis in enumerate(("X", "Y", "Z", "Rx", "Ry", "Rz")):
        box = _coordinate(0., " mm" if i < 3 else " °")
        box.valueChanged.connect(partial(update, i))
        boxes.append(box)
        grid.addWidget(label(axis), i//3, i % 3*2)
        grid.addWidget(box, i//3, i % 3*2+1)
        grid.setColumnStretch(i % 3*2+1, 1)
    load(initial)
    return boxes, load


def _axes(kind):
    if kind == "positioner_2axis":
        return [PositionerAxis("revolute", _pose((0, 0, 0, 0, tilt, 0))) for tilt in (90, -90)]
    if kind == "linear_track":
        return [PositionerAxis("prismatic", _pose((0, 0, 0, 0, 90, 0)), (-500., 500.))]
    return [PositionerAxis("revolute")]


class _Objects(QWidget):
    def __init__(self, items, kinds, add, edit, quick=None):
        super().__init__()
        self.items, self.edit = items, edit
        row = QHBoxLayout(self)
        left = QVBoxLayout()
        self.list = QListWidget()
        self.list.setFixedWidth(215)
        self.list.currentRowChanged.connect(self.display)
        left.addWidget(self.list)
        self.kind = QComboBox()
        for key, title in kinds.items():
            self.kind.addItem(title, key)
        left.addWidget(self.kind)
        left.addWidget(button("＋ 新增", lambda: add(self.kind.currentData()), "primary"))
        if quick is not None:
            left.addWidget(quick)
        self.remove = button("删除所选", self.delete, "danger")
        left.addWidget(self.remove)
        row.addLayout(left)
        self.detail = QScrollArea()
        self.detail.setWidgetResizable(True)
        row.addWidget(self.detail, 1)
        self.refresh(0)

    def refresh(self, index):
        with QSignalBlocker(self.list):
            self.list.clear()
            for item in self.items:
                self.list.addItem(item.name or item.id)
            self.list.setCurrentRow(min(index, len(self.items)-1))
        self.display(self.list.currentRow())

    def display(self, index):
        self.remove.setEnabled(index >= 0)
        page = QWidget()
        col = QVBoxLayout(page)
        col.setSpacing(12)
        if index >= 0:
            item = self.items[index]
            if ((isinstance(item, Positioner) and item.id == GANTRY_TRACK and item.carries_robot)
                    or (isinstance(item, Fixture) and item.id == ENV_GANTRY and is_platform(item))):
                self.remove.setEnabled(False)
            title = QFormLayout()
            name = QLineEdit(item.name or "")
            name.setMaxLength(256)

            def rename(text):
                item.name = text or (None if isinstance(item, Positioner) else "")
                self.list.item(index).setText(item.name or item.id)

            name.textChanged.connect(rename)
            title.addRow("名称", name)
            col.addLayout(title)
            self.edit(item, col, title)
        else:
            col.addWidget(label("选择类型后点击“新增”。"))
        col.addStretch()
        self.detail.setWidget(page)

    def delete(self):
        index = self.list.currentRow()
        if index >= 0:
            self.items.pop(index)
            self.refresh(index)


class CellBuilderDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self.original = deepcopy(window.project)
        self.draft = deepcopy(self.original)
        self.setWindowTitle("工作站搭建与配置")
        self.resize(1090, 755)
        col = QVBoxLayout(self)
        col.addWidget(label("工作站搭建与配置", "title"))
        col.addWidget(label("世界坐标以毫米、度表示，旋转顺序为外旋 XYZ。应用后清除旧扫描与临时纠偏，请重新规划。"))
        self.tabs = QTabWidget()
        quick = QWidget()
        quick_layout = QVBoxLayout(quick)
        quick_layout.setContentsMargins(0, 4, 0, 0)
        self.platform_combo = QComboBox()
        for preset in PLATFORM_PRESETS:
            self.platform_combo.addItem(preset.name, preset.id)
        quick_layout.addWidget(self.platform_combo)
        self.platform_preview = label("")
        self.platform_preview.setFixedSize(205, 122)
        self.platform_preview.setAlignment(Qt.AlignCenter)
        quick_layout.addWidget(self.platform_preview)
        self.platform_combo.currentIndexChanged.connect(self._preview_platform)
        self._preview_platform()
        self.platform_add = button("＋ 添加内置工作平台 / 底座", self.add_builtin_platform, "primary")
        quick_layout.addWidget(self.platform_add)
        self.fixtures = _Objects(self.draft.fixtures, FIXTURES, self.add_fixture, self._fixture, quick=quick)
        self.positioners = _Objects(self.draft.positioners, PLATFORMS, self.add_positioner, self._platform)
        self.tabs.addTab(self.fixtures, "夹具与障碍物")
        self.tabs.addTab(self.positioners, "变位机")
        tool = QWidget()
        self.tabs.addTab(tool, "机器人基座与焊枪 TCP")
        layout = QVBoxLayout(tool)
        layout.setSpacing(18)
        self.base_boxes = []
        if self.draft.robots:
            root = self.draft.robots[0]
            self.base_boxes, self._load_base = _pose_fields(layout, "机器人基座    /    "+root.name, root.base_matrix,
                                                           partial(setattr, root, "base_matrix"))
        else:
            layout.addWidget(label("加载工作站机器人后可配置基座。"))
        self._sync_base()
        self.tcp_boxes, self._load_tcp = _pose_fields(layout, "机械法兰 → 焊枪 TCP", self.draft.cell.tcp_matrix,
                                                     partial(setattr, self.draft.cell, "tcp_matrix"))
        self.reset = button("重置为默认法兰焊枪 TCP", self.reset_tcp)
        layout.addWidget(self.reset)
        layout.addStretch()
        self.tabs.currentChanged.connect(self._tab_changed)
        col.addWidget(self.tabs)
        self.error = label("")
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color:#bc2439")
        col.addWidget(self.error)
        footer = QHBoxLayout()
        footer.addStretch()
        footer.addWidget(button("取消", self.reject))
        self.apply_button = button("应用配置", self._commit, "primary")
        footer.addWidget(self.apply_button)
        col.addLayout(footer)

    def _sync_base(self):
        if self.base_boxes:
            self._load_base(self.draft.robots[0].base_matrix)
            mounted = any(p.carries_robot == self.draft.robots[0].id for p in self.draft.positioners)
            for box in self.base_boxes:
                box.setReadOnly(mounted)
                box.setToolTip("请在工作站向导中整体调整倒挂基座与导轨" if mounted else "")

    def _tab_changed(self, index):
        if index == 1:
            self.positioners.display(self.positioners.list.currentRow())

    def _fixture(self, fixture, col, form):
        env = fixture.envelope
        kind = env["kind"]
        form.addRow("类型", label(FIXTURES.get(kind, "已有网格 · "+env.get("path", ""))))
        if fixture.id == ENV_GANTRY and is_platform(fixture):
            col.addWidget(label("龙门架与滑鞍联动安装，请在工作站向导中调整。"))
            return
        if kind == "box":
            def size(i, value):
                env["size_mm"][i] = value

            env["size_mm"] = list(env["size_mm"])
            for i, dim in enumerate(("长", "宽", "高")):
                box = number(env["size_mm"][i], .00001, 1e9, " mm", 5)
                box.valueChanged.connect(partial(size, i))
                form.addRow(dim, box)
        elif kind == "cylinder":
            for field, dim in (("radius_mm", "半径"), ("height_mm", "高度")):
                box = number(env[field], .00001, 1e9, " mm", 5)
                box.valueChanged.connect(partial(env.__setitem__, field))
                form.addRow(dim, box)
        self.fixture_boxes, _ = _pose_fields(col, "夹具中心  /  世界位姿", fixture.placement,
                                             partial(setattr, fixture, "placement"))
        col.addWidget(label("夹持工件", "label"))
        note = label("仅勾选的工件豁免与此夹具的接触。其余工件均参与碰撞检测。")
        note.setWordWrap(True)
        col.addWidget(note)
        self.holds = {}

        def hold(pid, checked):
            if checked:
                fixture.holds += (pid,)
            else:
                fixture.holds = tuple(key for key in fixture.holds if key != pid)

        for part in self.draft.parts:
            check = QCheckBox(part.name)
            check.setChecked(part.id in fixture.holds)
            check.toggled.connect(partial(hold, part.id))
            col.addWidget(check)
            self.holds[part.id] = check

    def _platform(self, pos, col, form):
        form.addRow("类型", label(PLATFORMS[pos.kind]))
        if pos.id == GANTRY_TRACK and pos.carries_robot:
            lo, hi = pos.axes[0].operating_limit
            form.addRow("导轨范围", label(f"{lo:g} 至 {hi:g} mm"))
            col.addWidget(label("承载倒挂机器人，F8 按焊缝自动分区。请在工作站向导中调整行程。"))
            return
        key = QLineEdit(pos.id)
        key.setMaxLength(64)
        key.textChanged.connect(partial(setattr, pos, "id"))
        form.addRow("ID", key)
        parent = next((r for r in self.draft.robots if r.id == pos.parent), None)
        base = np.reshape(parent.base_matrix if parent else IDENTITY, (4, 4))
        pose = base @ np.reshape(pos.placement, (4, 4))

        def set_world(matrix):
            local = np.linalg.inv(base) @ np.reshape(matrix, (4, 4))
            pos.placement = tuple(local.ravel().tolist())

        self.platform_boxes, _ = _pose_fields(col, "世界放置位姿", tuple(pose.flat), set_world)
        self.axis_rows = []
        for i, axis in enumerate(pos.axes):
            col.addWidget(label(f"轴 {i+1}    /    "+("直线 · mm" if axis.kind == "prismatic" else "旋转 · °"), "label"))
            grid = QGridLayout()
            col.addLayout(grid)
            boxes = []
            for j, (title, value) in enumerate(zip(("硬下限", "硬上限", "软下限", "软上限", "Home"),
                                                    (*axis.limit, *(axis.soft_limit or axis.limit), axis.home))):
                box = _coordinate(value)
                grid.addWidget(label(title), 0, j)
                grid.addWidget(box, 1, j)
                boxes.append(box)
            for j, box in enumerate(boxes):
                box.valueChanged.connect(partial(self._limit, axis, boxes, j))
            self.axis_rows.append(boxes)
        note = label("软限位须在机械硬限位内，Home 须在软限位内。单台时夹持组件随台运动，多台时不自动挂载。")
        note.setWordWrap(True)
        col.addWidget(note)

    @staticmethod
    def _limit(axis, boxes, j, value):
        if j == 4:
            axis.home = value
            return
        if j < 2:
            axis.limit = tuple(b.value() for b in boxes[:2])
            if axis.soft_limit is None:
                with QSignalBlocker(boxes[j+2]):
                    boxes[j+2].setValue(value)
        else:
            axis.soft_limit = tuple(b.value() for b in boxes[2:4])

    def add_fixture(self, kind="box", *, name=None, size_mm=(60., 60., 60.), radius_mm=25.,
                    height_mm=60., placement=IDENTITY, holds=()):
        if kind not in FIXTURES:
            raise WeldError("ERR_SCHEMA", "夹具仅支持 box / cylinder")
        env = (dict(kind=kind, size_mm=list(size_mm)) if kind == "box" else
               dict(kind=kind, radius_mm=radius_mm, height_mm=height_mm))
        item = Fixture(name or f"{FIXTURES[kind]} {len(self.draft.fixtures)+1}", tuple(holds), env, _pose(placement))
        self.draft.fixtures.append(item)
        self.fixtures.refresh(len(self.draft.fixtures)-1)
        self.tabs.setCurrentIndex(0)
        return item

    def add_positioner(self, kind="turntable", *, name=None, identifier=None, placement=IDENTITY, axes=None):
        if kind not in PLATFORMS:
            raise WeldError("ERR_SCHEMA", "变位机类型无效")
        ids = {p.id for p in self.draft.positioners}
        key = identifier or next(f"A{i}" for i in range(1, len(ids)+2) if f"A{i}" not in ids)
        item = Positioner(kind, _pose(placement), axes=_axes(kind) if axes is None else deepcopy(list(axes)),
                          id=key, name=name or PLATFORMS[kind])
        self.draft.positioners.append(item)
        self.positioners.refresh(len(self.draft.positioners)-1)
        self.tabs.setCurrentIndex(1)
        return item

    def _preview_platform(self):
        pix = QPixmap()
        pix.loadFromData(render_preset_thumbnail(self.platform_combo.currentData()))
        self.platform_preview.setPixmap(pix.scaled(self.platform_preview.size(), Qt.KeepAspectRatio,
                                                  Qt.SmoothTransformation))

    def add_builtin_platform(self):
        preset_id = self.platform_combo.currentData()
        try:
            kin = self.w.station.kin
            arm = replace(kin, model=self.draft.robots[0]) if kin else None
            result = mount_platform_preset(self.draft, self.w.geometry, preset_id, kin=arm)
            if result.get("gantry"):
                self._sync_base()
                self.positioners.refresh(self.draft.positioners.index(result["track"]))
            field = {"robot_pedestal": "pedestal_fixture", "riser_blocks": "risers",
                     "gantry_frame": "gantry"}.get(preset_id, "table")
            self.fixtures.refresh(self.draft.fixtures.index(result[field]))
            self.error.clear()
        except WeldError as exc:
            self.error.setText(str(exc))

    def set_base(self, values):
        if not self.draft.robots:
            raise WeldError("ERR_REFERENCE", "请先装配机器人")
        self.draft.robots[0].base_matrix = _pose(values)
        self._load_base(self.draft.robots[0].base_matrix)

    def set_tcp(self, values):
        self.draft.cell.tcp_matrix = _pose(values)
        self._load_tcp(self.draft.cell.tcp_matrix)

    def reset_tcp(self):
        self.set_tcp(torch_mount(self.draft.cell))

    def apply(self):
        if self.original != self.w.project:
            raise WeldError("ERR_REFERENCE", "工程已变化，请重新打开配置")
        candidate = deepcopy(self.draft)
        if (candidate.robots and candidate.robots[0].base_matrix != self.original.robots[0].base_matrix
                and any(f.id == ENV_PEDESTAL and is_platform(f) for f in candidate.fixtures)):
            # A base adjustment made on tab 3 must use the same floor as the draft table.
            mount_platform_preset(candidate, self.w.geometry, "robot_pedestal", kin=self.w.station.kin)
        cleanup_env_assets(candidate)
        for pos in candidate.positioners:
            if len(pos.axes) != (2 if pos.kind == "positioner_2axis" else 1):
                raise WeldError("ERR_SCHEMA", f"{pos.id} 轴数与类型不符")
        validate_project(candidate)
        kin = self.w.station.kin
        prepared = replace(kin, model=candidate.robots[0]) if kin else None
        self.w.set_project(candidate, self.w.path, prepared_kin=prepared)
        self.w.modified()
        self.w.log(f"工作站已更新    ·    {len(candidate.fixtures)} 个夹具    ·    "
                   f"{len(candidate.positioners)} 台变位机    ·    请重新检查碰撞")
        self.accept()
        return candidate

    def _commit(self):
        try:
            self.apply()
        except WeldError as exc:
            self.error.setText(str(exc))
