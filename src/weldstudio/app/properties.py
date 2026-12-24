from dataclasses import asdict
from functools import partial
from PySide6.QtCore import Qt, QSignalBlocker
import numpy as np
from scipy.spatial.transform import Rotation
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
                               QLineEdit, QDoubleSpinBox, QPushButton, QCheckBox, QComboBox,
                               QScrollArea, QInputDialog)

from weldstudio.core.assets import COMPONENT_FORMATS
from weldstudio.core.models import DEFAULT, KINDS, WeldProcess, WeldError
from weldstudio.core.schema import validate_pass
from weldstudio.correction.common import parameters
from weldstudio.trajectory.program import process_for
from weldstudio.welds.creator import move_part
from .style import badge, icon

LABELS = dict(zip(KINDS, ["焊接工艺", "标定", "机器人变位机", "工件变位机"]))


def label(text, name="hint"):
    widget = QLabel(text)
    widget.setObjectName(name)
    return widget


def button(text, callback, name="", glyph=None):
    b = QPushButton(text)
    b.setObjectName(name)
    if glyph:
        b.setIcon(icon(glyph))
    b.clicked.connect(lambda checked=False: callback())
    return b


def number(value, lo, hi, suffix="", digits=1):
    box = QDoubleSpinBox()
    box.setRange(lo, hi)
    box.setDecimals(digits)
    box.setSuffix(suffix)
    box.setValue(value)
    box.setKeyboardTracking(False)
    return box


class Properties(QScrollArea):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.setWidgetResizable(True)
        self.setMinimumWidth(290)

    def show_object(self, item):
        page = QWidget()
        page.setObjectName("panel")
        self.column = QVBoxLayout(page)
        self.column.setContentsMargins(15, 13, 15, 14)
        self.column.setSpacing(9)
        self.fields = {}
        self.pass_editor = None
        kind, target = item
        editing_passes = kind == "setting" and target.kind == "weld_process"
        win = self.window
        if editing_passes and not hasattr(self, "_previous_width"):
            self._previous_width = win.right.width()
            win.resizeDocks([win.right], [min(750, int(win.width()*.43))], Qt.Horizontal)
        elif not editing_passes and hasattr(self, "_previous_width"):
            win.resizeDocks([win.right], [self._previous_width], Qt.Horizontal)
            del self._previous_width
        self.window.hecz_preview.select(target if kind == "part" else None)
        if kind == "weld":
            self._weld(target)
        elif kind == "part":
            self._part(target)
        elif kind in ("setting", "library"):
            self._setting(target if kind == "setting" else None, target if kind == "library" else target.kind)
        else:
            self._cell()
        if self.window.station.kin and kind in ("weld", "cell"):
            self._station()
        self.column.addStretch()
        previous = self.takeWidget()
        if previous:
            previous.deleteLater()
        self.setWidget(page)

    def _form(self, title):
        self.column.addWidget(label(title, "label"))
        form = QFormLayout()
        form.setVerticalSpacing(7)
        form.setHorizontalSpacing(10)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        self.column.addLayout(form)
        return form

    def _row(self, *widgets):
        row = QHBoxLayout()
        for widget in widgets:
            row.addWidget(widget)
        self.column.addLayout(row)

    def _text(self, form, title, obj, field):
        box = QLineEdit(getattr(obj, field))
        box.setMaxLength(256)

        def edit():
            value = box.text().strip() or getattr(obj, field)
            if field == "name" and any(w != obj and w.name == value for w in self.window.project.welds):
                box.setText(obj.name)
                self.window.log("名称重复，保留原名称")
                return
            setattr(obj, field, value)
            box.setText(value)
            self.window.refresh_tree()
            self.window.modified()

        box.editingFinished.connect(edit)
        form.addRow(title, box)
        self.fields[field] = box

    def _number(self, form, title, obj, field, lo, hi, suffix, physical=False):
        box = number(getattr(obj, field), lo, hi, suffix, 2)
        box.setObjectName(field)

        def changed(value):
            if obj is self.window.active() and field in ("work_angle_deg", "travel_angle_deg"):
                spec = process_for(self.window.project, obj)
                work = value if field == "work_angle_deg" else obj.work_angle_deg
                travel = value if field == "travel_angle_deg" else obj.travel_angle_deg
                if not self._valid_angles(spec, work, travel):
                    with QSignalBlocker(box):
                        box.setValue(getattr(obj, field))
                    return
            setattr(obj, field, value)
            self.window.modified()
            if isinstance(obj, WeldProcess):
                self.window.station.sync_process(w for w in self.window.project.welds
                                                 if w.settings["weld_process"] == obj.name)
            if physical:
                self.window.invalidate()
                if self.window.station.kin:
                    self.window.station.edited(rebuild=obj is self.window.project.cell)
                self.window.draw()
                if self.status is not None and not self.window.station.kin:
                    self.status.hide()

        box.valueChanged.connect(changed)
        self.fields[field] = box
        form.addRow(title, box)

    def _station(self):
        station = self.window.station
        form = self._form("工作站  /  调整后自动重算")
        for p in self.window.project.positioners:
            for i, axis in enumerate(p.axes):
                box = number(station.axes[p.id][i], *axis.operating_limit, " °" if axis.kind == "revolute" else " mm")
                box.setSingleStep(5.)
                box.valueChanged.connect(partial(station.axis_changed, p.id, i))
                form.addRow(f"{p.id}   轴 {i+1}", box)
                self.fields[f"axis_{p.id}_{i}"] = box
        if station.kin.dof > 1:
            joint = station.kin.active[1]
            if np.isfinite([joint.lower, joint.upper]).all():
                lower = station.limits.get(joint.name, (joint.lower,))[0]
                box = number(lower, joint.lower, joint.upper, " °" if joint.kind != "prismatic" else " mm")
                box.setSingleStep(5.)
                box.valueChanged.connect(partial(station.limit_changed, joint))
                self.fields["j2_lower"] = box
                form.addRow("J2 软下限", box)
        self.column.addWidget(label("外轴目标及软限位仅用于本次模拟。"))
        win = self.window
        if win.active():
            self.column.addWidget(button("姿态避碰寻优    F9", lambda: win.guard(win.optimize_selected_weld_angles),
                                         glyph="auto"))
        self.column.addWidget(button("传感纠偏…", lambda: win.guard(win.sensor_dialog), glyph="settings"))
        if win.correction:
            c = win.correction
            self.column.addWidget(badge(f"{c.method.upper()}    ·    置信度 {c.confidence:.1%}", "#096757", "#dcf8eb"))
            values = parameters(c)
            for name, units, data in (("Δ XYZ", "mm", values[:3]), ("Δ Rxyz", "°", values[3:])):
                self.column.addWidget(label(name+"    "+"   ".join(f"{v:+.2f}" for v in data)+" "+units))
            self.column.addWidget(button("清除纠偏", win.clear_sensor_correction))

    def _cell(self):
        self.status = None
        self.column.addWidget(button("工作站搭建与配置…", self.window.actions_by_key["cell_builder"].trigger,
                                     "primary", "settings"))
        cell = self.window.project.cell
        kin = self.window.station.kin
        if kin and kin.model.urdf_file.lower().endswith(COMPONENT_FORMATS):
            self.column.addWidget(label("机器人基座  /  世界坐标", "title"))
            form = self._form("核对安装位置，调整后重新规划")
            for i, axis in enumerate("XYZ"):
                index = 4*i+3
                box = number(kin.model.base_matrix[index], -100000, 100000, " mm", 3)
                box.valueChanged.connect(partial(self._base_offset, index))
                self.fields["base_"+axis] = box
                form.addRow(axis, box)
        self.column.addWidget(label("工作单元  /  焊枪", "title"))
        form = self._form("包络尺寸")
        for key, title, lo, hi in [("length_mm", "焊枪长度", 40, 2000),
                                   ("nozzle_radius_mm", "喷嘴半径", .1, 200),
                                   ("body_radius_mm", "枪体半径", .1, 300),
                                   ("stickout_clearance_mm", "干伸余量", 0, 300)]:
            self._number(form, title, cell, key, lo, hi, " mm", True)
        form = self._form("新焊缝默认姿态")
        self._number(form, "工作角", cell, "work_angle_deg", 0, 90, " °")
        self._number(form, "行走角", cell, "travel_angle_deg", -85, 85, " °")
        form = self._form("TCP 局部偏移")
        for i, axis in enumerate("XYZ"):
            offset = number(cell.tcp_matrix[4*i+3], -10000, 10000, " mm", 3)
            offset.valueChanged.connect(partial(self._offset, 4*i+3))
            form.addRow(axis, offset)

    def _base_offset(self, index, value):
        model = self.window.station.kin.model
        matrix = list(model.base_matrix)
        matrix[index] = value
        model.base_matrix = tuple(matrix)
        self.window.geometry_changed()

    def _offset(self, index, value):
        cell = self.window.project.cell
        matrix = list(cell.tcp_matrix)
        matrix[index] = value
        cell.tcp_matrix = tuple(matrix)
        self.window.geometry_changed()

    def _weld(self, w):
        win = self.window
        report = win.reports.get(w.id)
        if win.station.kin:
            self.status = badge("整机模式", "#096757", "#dcf8eb")
        elif report and report.conflicts:
            self.status = badge("碰撞  COLLISION", "#bc2439", "#ffe6e9")
        elif report:
            self.status = badge("安全  CLEAR", "#097450", "#dcf8eb")
        else:
            self.status = badge("待检测", "#3a6d9e", "#e9f2ff")
        self._row(label(f"{w.name}  /  焊缝", "title"), self.status)
        self.column.addWidget(label(f"长度  {w.length:.2f} mm    ·    坡口角  {w.points[0].groove_angle_deg:.1f}°"))
        if len(w.part_ids) > 1:
            closed = w.points[0].xyz == w.points[-1].xyz
            self.column.addWidget(badge(f"{'闭合' if closed else '开放'}相贯线   ·   {len(w.points)} 点",
                                        "#11518e", "#e6f1ff"))
            for part in win.project.parts:
                if part.id in w.part_ids:
                    self.column.addWidget(label("↳   "+part.name))
            if w.needs_recompute:
                self.column.addWidget(label("部件已相对移动，须重新识缝。"))
        form = self._form("标识与分组")
        self._text(form, "名称", w, "name")
        self._text(form, "组别", w, "group")
        form = self._form("焊枪姿态")
        self._number(form, "工作角", w, "work_angle_deg", 0, 90, " °", True)
        self._number(form, "行走角", w, "travel_angle_deg", -85, 85, " °", True)
        self._row(button("翻转方向", win.flip, glyph="flip"),
                  button("删除", win.remove_weld, "danger", "trash"))
        edits = []
        for k in ("split", "trim", "join"):
            action = win.actions_by_key[k]
            self.fields[k] = button(action.text().rstrip("…"), action.trigger)
            self.fields[k].setEnabled(k != "join" or len(win.project.welds) > 1)
            edits.append(self.fields[k])
        self._row(*edits)
        form = self._form("命名设置")
        for k, title in LABELS.items():
            combo = QComboBox()
            combo.addItems(win.project.names(k))
            combo.setCurrentText(w.settings[k])
            combo.currentTextChanged.connect(partial(self._bind, w, k))
            form.addRow(title, combo)
            self.fields[k] = combo
        caption = "整机规划与扫描   F8" if win.station.kin else ("重新检测碰撞" if report else "运行碰撞检测")
        self.column.addWidget(button(caption, win.run_check, "primary"))

    def _valid_angles(self, setting, work, travel):
        for spec in setting.passes:
            try:
                validate_pass(asdict(spec), work, travel)
            except WeldError:
                self.window.log(f"道次 {spec.name} 的枪姿超出范围，保留原设置。")
                return False
        return True

    def _bind(self, w, k, name):
        if k == "weld_process":
            setting = next(s for s in self.window.project.settings if s.kind == k and s.name == name)
            if not self._valid_angles(setting, w.work_angle_deg, w.travel_angle_deg):
                with QSignalBlocker(self.fields[k]):
                    self.fields[k].setCurrentText(w.settings[k])
                return
        w.settings[k] = name
        self.window.modified()
        if k == "weld_process":
            self.window.station.sync_process([w], passes_changed=True)

    def _part(self, p):
        win = self.window
        geo = win.geometry[p.id]
        if win.hecz_preview.part is p:
            from .hecz_view import JointPanel
            self.fields["promote_arm"] = button("设为当前工作站机器人并挂载焊枪",
                                               lambda: win.guard(lambda: win.promote_part_to_workstation_robot(p)),
                                               "primary", "robot")
            self.column.addWidget(self.fields["promote_arm"])
            win.hecz_preview.panel = JointPanel(win.hecz_preview)
            self.column.addWidget(win.hecz_preview.panel)
        elif p.format in ("hecz", "hemz"):
            mesh = geo.mesh
            self.column.addWidget(label(f"{p.format.upper()} 静态装配", "title"))
            self.column.addWidget(label(f"{mesh.metadata['mesh_count']} 组网格    "
                                        f"{len(mesh.vertices):,} 顶点    {len(mesh.faces):,} 三角面"))
            dimensions = " × ".join(f"{d:,.1f}" for d in mesh.extents)
            self.column.addWidget(label(f"包围盒    {dimensions} mm"))
        else:
            self.column.addWidget(label("CAD 部件", "title"))
            self.column.addWidget(label(f"{len(geo.solids)} 实体    {len(geo.faces)} 面    {len(geo.edges)} 边"))
        check = QCheckBox("显示部件")
        check.setChecked(p.visible)
        check.toggled.connect(lambda state: win.visible(p, state))
        self.column.addWidget(check)
        matrix = np.reshape(p.matrix, (4, 4))
        xyz = matrix[:3, 3]
        angles = Rotation.from_matrix(matrix[:3, :3]).as_euler("xyz", degrees=True)
        form = self._form("世界坐标位姿")
        boxes = []
        for i, value in enumerate([*xyz, *angles]):
            box = number(value, -1e6, 1e6, " mm" if i < 3 else " °", 4)
            boxes.append(box)
            axis = ("X", "Y", "Z", "Rx", "Ry", "Rz")[i]
            self.fields[axis] = box
            form.addRow(axis, box)

        def apply():
            values = [box.value() for box in boxes]
            m = np.eye(4)
            m[:3, 3] = values[:3]
            m[:3, :3] = Rotation.from_euler("xyz", values[3:], degrees=True).as_matrix()
            move_part(win.project, p, tuple(m.ravel().tolist()))
            win.geometry_changed(reset=True)

        self.column.addWidget(button("应用变换", apply, "primary"))
        if len(win.project.parts) > 1:
            self.fields["ground_visible"] = button("全部可见件整体落台", partial(win.guard, win.center_and_ground_parts))
            self.column.addWidget(self.fields["ground_visible"])
            self.column.addWidget(label("下方按钮只移动当前件，可能改变装配关系。"))
        self.fields["ground_part"] = button("一键居中落台 (归零原点)",
                                            partial(win.guard, partial(win.center_and_ground_parts, [p])))
        self.column.addWidget(self.fields["ground_part"])
        self.column.addWidget(label("关联焊缝同步移动，CSV 焊缝保持世界坐标。"))

    def _setting(self, s, kind):
        win = self.window
        self.column.addWidget(label(LABELS[kind], "title"))
        self.column.addWidget(button("＋  新建命名设置", lambda: win.new_setting(kind)))
        if s is None:
            return
        self.column.addWidget(label(s.name, "title"))
        if kind == "weld_process":
            form = self._form("焊接参数")
            for title, field, suffix in [("电压", "voltage_v", " V"), ("电流", "current_a", " A"),
                                         ("焊速", "speed_mm_s", " mm/s"), ("起弧", "arc_start_s", " s"),
                                         ("收弧", "arc_end_s", " s")]:
                self._number(form, title, s, field, .01 if field == "speed_mm_s" else 0, 1e6, suffix)
            weave = QCheckBox("启用摆动")
            weave.setChecked(s.weave)
            def toggle(yes):
                s.weave = yes
                win.modified()
                win.station.sync_process(w for w in win.project.welds if w.settings["weld_process"] == s.name)

            weave.toggled.connect(toggle)
            self.column.addWidget(weave)
            self.fields["weave"] = weave
            from .pass_editor import PassEditor
            self.pass_editor = PassEditor(win, s)
            self.fields["passes"] = self.pass_editor.table
            self.column.addWidget(self.pass_editor)
        if s.name != DEFAULT:
            self._row(button("重命名", lambda: win.new_setting(kind, s)),
                      button("删除并回退默认", lambda: win.guard(lambda: win.drop_setting(s)), "danger"))


def edit_setting(project, kind, parent, existing=None, name=None):
    if name is None:
        name, ok = QInputDialog.getText(parent, LABELS[kind], "设置名称", text=existing.name if existing else "")
        if not ok:
            return
    name = name.strip()
    if not name or len(name) > 256:
        raise WeldError("ERR_SETTING", "名称应为 1–256 个字符")
    if existing:
        project.change_setting(existing, name)
        return existing
    if name in project.names(kind):
        raise WeldError("ERR_SETTING", "名称重复")
    setting = WeldProcess(name, kind)
    project.settings.append(setting)
    return setting
