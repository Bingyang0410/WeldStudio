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
from weldstudio.export.ir import matrix_to_xyz_wpr
from weldstudio.correction.common import parameters
from weldstudio.trajectory.program import process_for
from weldstudio.robot.dual_arm import STRATEGY_NAMES
from weldstudio.welds.creator import move_part
from .style import ARM_COLORS, assignment_badge, badge, icon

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
        if kind == "robot":
            self._robot(target)
        elif kind == "weld":
            self._weld(target)
        elif kind in ("welds_root", "weld_group"):
            self._welds_group(target if kind == "weld_group" else None)
        elif kind == "part":
            self._part(target)
        elif kind in ("setting", "library"):
            self._setting(target if kind == "setting" else None, target if kind == "library" else target.kind)
        else:
            self._cell()
        if self.window.station.kin and not self.window.station.is_dual and kind in (
            "weld", "cell", "station_root", "station_robot", "positioner", "fixture", "fixtures_root",
        ):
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
            old = getattr(obj, field)
            setattr(obj, field, value)
            self.window.modified()
            if isinstance(obj, WeldProcess):
                self.window.station.sync_process((w for w in self.window.project.welds
                                                  if w.settings["weld_process"] == obj.name),
                                                 previous_speed=old if field == "speed_mm_s" else None)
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

    def _robot(self, robot):
        from weldstudio.robot.kinematics import link_transforms
        station = self.window.station
        arm = station.kins[robot.id]
        slot = station.robot_order.index(robot.id)+1
        base = np.reshape(robot.base_matrix, (4, 4))
        project = self.window.project
        program = next((p for p in project.programs if p.robot_id == robot.id), None)
        q = program.home_joints if program else robot.joint_zeros or (0.,)*arm.dof
        tcp = base @ link_transforms(arm, q)["tool_flange"] @ np.reshape(project.cell.tcp_matrix, (4, 4))
        track = next((p for p in project.positioners if p.carries_robot == robot.id), None)
        color = "#086e68" if slot == 2 else "#235789"
        title = label(f"Arm-{slot}    /    "+("龙门倒挂" if track else "对置落地"))
        title.setStyleSheet(f"background:{color};color:white;padding:10px;font-weight:700;font-size:16px")
        self.column.addWidget(title)
        model = label(robot.name, "title")
        model.setWordWrap(True)
        self.column.addWidget(model)
        self.column.addWidget(label(f"{arm.dof} 轴    ·    参考臂展 {arm.reach_mm:.1f} mm"))
        carrier = station.view.carriers[robot.id]
        if carrier:
            base = carrier.delta(station.axes) @ base
        for name, pose in (("基座世界坐标", base), (f"Home TCP-{slot} 世界坐标", tcp)):
            form = self._form(name+"   /   mm")
            for axis, val in zip("XYZ", pose[:3, 3]):
                value = label(f"{val:+.2f}")
                value.setAlignment(Qt.AlignRight)
                form.addRow(axis, value)
        if track:
            axis = track.axes[0]
            form = self._form("所属外轴   /   mm")
            form.addRow("导轨", label(track.id))
            form.addRow("Home", label(f"{axis.home:+.2f}"))
            form.addRow("工作范围", label(f"{axis.operating_limit[0]:g} 至 {axis.operating_limit[1]:g}"))
            box = number(station.axes[track.id][0], *axis.operating_limit, " mm", 2)
            box.setSingleStep(25.)
            box.valueChanged.connect(partial(station.axis_changed, track.id, 0))
            self.fields[f"axis_{track.id}_0"] = box
            form.addRow("静态预览", box)
            if station.axes[track.id][0] != axis.home:
                form.addRow(button("回到该轴 Home", lambda: station.axis_changed(track.id, 0, axis.home)))
        else:
            self.column.addWidget(label(f"固定安装    ·    Arm-{slot} 落地立柱底座"))
        status = label(station.home_summary)
        status.setWordWrap(True)
        status.setStyleSheet("padding:10px;font-weight:700;"+(
            "color:#a22e22;background:#fff0e9" if station.home_hits else "color:#09694f;background:#dff7ed"))
        status.setToolTip("\n".join(" / ".join(h.names) for h in station.home_hits))
        self.column.addWidget(status)
        self.column.addWidget(label("静态检查仅覆盖当前姿态。"))

    def hide_positioner_summary(self):
        for key, widget in list(self.fields.items()):
            if key.startswith("boat_"):
                widget.hide()
                del self.fields[key]

    def _positioner(self):
        win = self.window
        action = win.actions_by_key["optimize_positioner"]
        run = button(action.text(), action.trigger, glyph="auto")
        self.fields["optimize_positioner"] = run
        self.column.addWidget(run)
        result = win.station.positioner_result
        if not result:
            return
        self.fields["boat_header"] = label("分缝变位角    /    整机复验", "label")
        self.column.addWidget(self.fields["boat_header"])
        for row in result.weld_results:
            angles = "    /    ".join(f"A{i}  {v:+.2f}°" for i, v in enumerate(row.after_angles_deg, 1))
            card = label(f"{row.weld_name}    ·    {row.before_position} → {row.after_position}\n"
                         f"{angles}\n接近角  {row.before_approach_z_deg:.2f}° → "
                         f"{row.after_approach_z_deg:.2f}°    ·    CLEAR")
            card.setTextFormat(Qt.PlainText)
            card.setWordWrap(True)
            card.setStyleSheet("background:#e5f6f2;color:#086357;font-weight:600;padding:10px")
            card.setToolTip("\n".join(row.rejected) or row.note)
            self.fields["boat_"+row.weld_id] = card
            self.column.addWidget(card)

    def _station(self):
        station = self.window.station
        form = self._form("工作站  /  调整后自动重算")
        for p in self.window.project.positioners:
            if p.carries_robot and p.kind == "linear_track":
                form.addRow(label(f"龙门轴 {p.axes[0].home:g} mm 自动分区，其他值固定。"))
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
        self.column.addWidget(label("手动外轴值仅用于本次模拟，分缝目标随程序保存。"))
        self._positioner()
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
        if self.window.project.robots or self.window.project.fixtures or self.window.project.positioners:
            self.fields["clear_workstation"] = button(
                "清空工作站（移除机器人与平台）",
                lambda: self.window.guard(lambda: self.window.clear_workstation(keep_parts=True)),
                "danger", "trash",
            )
            self.column.addWidget(self.fields["clear_workstation"])
        cell = self.window.project.cell
        kin = self.window.station.kin
        if kin and not self.window.station.is_dual and kin.model.urdf_file.lower().endswith(COMPONENT_FORMATS):
            self.column.addWidget(label("机器人基座  /  世界坐标", "title"))
            form = self._form("核对安装位置，调整后重新规划")
            for i, axis in enumerate("XYZ"):
                index = 4*i+3
                box = number(kin.model.base_matrix[index], -100000, 100000, " mm", 3)
                if any(pos.carries_robot == kin.model.id for pos in self.window.project.positioners):
                    box.setReadOnly(True)
                    box.setToolTip("请在工作站向导中整体调整倒挂基座与导轨")
                box.valueChanged.connect(partial(self._base_offset, index))
                self.fields["base_"+axis] = box
                form.addRow(axis, box)
        self.column.addWidget(label("工作单元  /  焊枪", "title"))
        self._torch_status_card()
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

    def _torch_status_card(self):
        win = self.window
        cell = win.project.cell
        if win.station.is_dual:
            self.column.addWidget(label("Arm-1 与 Arm-2 共用焊枪参数，安装位姿见各自属性。"))
        elif win.station.kin:
            from weldstudio.robot.kinematics import link_transforms
            kin = win.station.kin
            prog = win.station.program
            q = prog.home_joints if prog else (kin.model.joint_zeros or (0.,)*kin.dof)
            base = np.reshape(kin.model.base_matrix, (4, 4))
            flange = base @ link_transforms(kin, q)["tool_flange"]
            tcp = flange @ np.reshape(cell.tcp_matrix, (4, 4))
            xyz, wpr = matrix_to_xyz_wpr(tcp)
            self.column.addWidget(badge(f"已挂载至 {kin.model.name} 机械法兰", "#097450", "#dcf8eb"))
            info = label(
                f"Home 位 TCP：{xyz[0]:.1f}, {xyz[1]:.1f}, {xyz[2]:.1f} mm\n"
                f"WPR：{wpr[0]:.1f}°, {wpr[1]:.1f}°, {wpr[2]:.1f}° · 干伸 {cell.stickout_clearance_mm:g} mm"
            )
            info.setWordWrap(True)
            self.column.addWidget(info)
        else:
            self.column.addWidget(badge("独立焊枪配置 · 尚未挂载机器人", "#3a6d9e", "#e9f2ff"))
            info = label(
                f"长度 {cell.length_mm:g} mm · 喷嘴 R{cell.nozzle_radius_mm:g} · 枪体 R{cell.body_radius_mm:g} · 干伸 {cell.stickout_clearance_mm:g} mm"
            )
            info.setWordWrap(True)
            self.column.addWidget(info)

    def _ownership(self, w):
        win = self.window
        result = win.station.dual_assignment
        text, color = assignment_badge(result, w)
        reach = result.reach_info.get(w.id)
        if reach and w.id in result.assignments:
            text += "    "+("独占可达" if w.id in result.auto_locked_weld_ids else
                            "自动分配" if not w.robot_id else "锁定归属")
        self.column.addWidget(badge(text, color, "#edf4f8"))
        box = QComboBox()
        box.addItem("自动分配", None)
        for i, arm in enumerate(win.project.robots, 1):
            box.addItem(f"Arm-{i} · {arm.name}", arm.id)
        box.setCurrentIndex(0 if not w.robot_id else box.findData(w.robot_id))
        box.currentIndexChanged.connect(lambda: win.assign_welds_to_robot([w], box.currentData()))
        self.fields["robot_id"] = box
        self._row(label("归属臂"), box)
        if reach and (not reach.reachable_robot_ids or w.robot_id and w.robot_id not in reach.reachable_robot_ids):
            note = label("双臂均不可达，未计入工时。" if not reach.reachable_robot_ids else
                         "手动指定的机械臂几何不可达，请复核归属。")
            note.setWordWrap(True)
            note.setStyleSheet("color:#9d460d;background:#fff1dc;padding:7px;font-weight:600")
            self.column.addWidget(note)

    def _dual_stats(self):
        win = self.window
        result = win.station.dual_assignment
        self.column.addWidget(label("双臂分配    /    全站启用焊缝", "title"))
        box = QComboBox()
        for key, text in STRATEGY_NAMES.items():
            box.addItem(text, key)
        box.setCurrentIndex(box.findData(result.strategy))
        box.currentIndexChanged.connect(lambda: win.set_dual_assignment_strategy(box.currentData()))
        self.fields["dual_strategy"] = box
        self._row(label("分配策略"), box)
        solved = win.station.dual_solved
        for i, rid in enumerate(result.robot_ids):
            n, seconds = len(result.arm_weld_ids[rid]), result.estimated_times_s[rid]
            line = label(f"Arm-{i+1}　　{n} 条焊缝　　预计 {seconds:.1f} s")
            if solved:
                line.setText(f"Arm-{i+1}　　{n} 条焊缝　　轨迹 {solved.arm_trajectories[rid].duration_s:.2f} s")
            line.setStyleSheet(f"color:white;background:{ARM_COLORS[i]};padding:10px;font-weight:700;font-size:14px")
            self.column.addWidget(line)
        form = self._form("负载估算")
        for title, text in (("较长单臂工时", f"{result.makespan_s:.1f} s"),
                            ("均衡比", f"{result.balance_ratio:.3f}"),
                            ("对称配对", f"{len(result.mirror_pairs)} 对"),
                            ("手动指派", f"{len(result.manual_weld_ids)} 条"),
                            ("不可达 · 未分配", f"{len(result.unassigned_weld_ids)} 条")):
            value = label(text)
            value.setAlignment(Qt.AlignRight)
            form.addRow(title, value)
        if result.warnings:
            note = label(f"共 {len(result.warnings)} 条告警 · "+result.warnings[0])
            note.setWordWrap(True)
            note.setToolTip("\n".join(result.warnings))
            note.setStyleSheet("color:#a4500f;background:#fff2df;padding:8px")
            self.column.addWidget(note)
        hint = label("按几何可达范围预筛。工时含焊接、起收弧、进退枪和缝间空移，未校验运动路径。")
        if solved:
            hint.setText(f"联合时空检查    /    {solved.status}\n"
                         f"{len(solved.sample_times_s)} 帧    ·    {len(solved.conflicts)} 条冲突记录\n"
                         f"同步等待 {len(solved.sync_barriers)} 次    ·    节拍 {solved.duration_s:.2f} s")
            tone = "color:#067556;background:#e7f7ef" if solved.status == "CLEAR" else "color:#b83035;background:#fff0ed"
            hint.setStyleSheet("padding:10px;font-weight:700;"+tone)
        hint.setWordWrap(True)
        self.column.addWidget(hint)
        reset = button("全部恢复自动分配", win.actions_by_key["dual_reset"].trigger, glyph="auto")
        self.fields["dual_reset"] = reset
        self.column.addWidget(reset)

    def _setups(self):
        win = self.window
        items = win.project.setups
        action = win.actions_by_key["auto_split_setups"]
        self.fields["auto_split_setups"] = button(action.text(), action.trigger, glyph="flip")
        if items:
            self.column.addWidget(label("装夹工步    /    整站", "label"))
            for s in items:
                active = s.id == win.project.active_setup_id
                current = button(f"{s.name}    ·    {len(s.weld_ids)} 条",
                                 lambda key=s.id: win.guard(lambda: win.activate_setup(key)))
                current.setToolTip(s.flip_note)
                current.setEnabled(not active)
                if active:
                    current.setStyleSheet("background:#1262b5; color:white; font-weight:600; padding:8px")
                self.column.addWidget(current)
                self.fields["setup_"+s.id] = current
            setup = next((s for s in items if s.id == win.project.active_setup_id), None)
            if setup:
                note = label(setup.flip_note)
                note.setTextFormat(Qt.PlainText)
                note.setWordWrap(True)
                note.setStyleSheet("background:#edf5fc; color:#19456e; padding:9px")
                self.column.addWidget(note)
                ids = set(setup.weld_ids)
                enabled = [w for w in win.project.welds if w.enabled and w.id in ids]
                info = label(f"{setup.id}    ·    启用 {len(enabled)} / {len(ids)} 条    ·    "
                             f"{sum(w.length for w in enabled):.2f} mm")
                info.setWordWrap(True)
                self.column.addWidget(info)
                if enabled:
                    names = label("参与规划    "+"、".join(
                        f"{w.name}  {win.classifications[w.id].position_code}" for w in enabled[:3])
                        +(" …" if len(enabled) > 3 else ""))
                    names.setTextFormat(Qt.PlainText)
                    names.setWordWrap(True)
                    names.setStyleSheet("color:#087461; background:#e6f7f1; padding:7px; font-weight:600")
                    self.column.addWidget(names)
        self.column.addWidget(self.fields["auto_split_setups"])
        yaw = win.actions_by_key["auto_split_yaw180"]
        self.fields["auto_split_yaw180"] = button(yaw.text(), yaw.trigger, glyph="flip")
        self.column.addWidget(self.fields["auto_split_yaw180"])
        self.fields["new_setup"] = button("新建工步", win.actions_by_key["new_setup"].trigger, glyph="new")
        self.fields["delete_setup"] = button("删除当前工步", win.actions_by_key["delete_setup"].trigger)
        self.fields["delete_setup"].setEnabled(bool(win.project.active_setup_id))
        self._row(self.fields["new_setup"], self.fields["delete_setup"])

    def _welds_group(self, group=None):
        win = self.window
        welds = [w for w in win.project.welds if group is None or w.group == group]
        title = f"焊缝分组  ·  {group}" if group else "全部焊缝管理"
        self.column.addWidget(label(title, "title"))
        total_len = sum(w.length for w in welds)
        self.column.addWidget(label(f"共 {len(welds)} 条焊缝    ·    总长 {total_len:.2f} mm"))
        if group is None:
            action = win.actions_by_key["process_library"]
            self.fields["process_library"] = button(action.text(), action.trigger, glyph="settings")
            self.column.addWidget(self.fields["process_library"])
        if win.station.kin and not win.station.is_dual and group is None:
            self._positioner()
        if win.project.setups or group is None:
            self._setups()
        if win.station.dual_assignment:
            self._dual_stats()
        tip = label("提示：在左侧工程树支持 Ctrl / Shift 多选焊缝，按 Delete 键或右键可直接批量删除。")
        tip.setWordWrap(True)
        self.column.addWidget(tip)
        if welds:
            self.column.addWidget(label("全部启用焊缝的加工顺序", "label"))
            for key in ("shortest_travel", "thermal_balanced"):
                action = win.actions_by_key[key]
                self.fields[key] = button(action.text(), action.trigger, glyph="path")
                self.column.addWidget(self.fields[key])
            del_label = f"删除分组 {group} 全部焊缝（{len(welds)} 条）" if group else f"清空全部焊缝（{len(welds)} 条）"
            self.fields["clear_welds"] = button(
                del_label, lambda: win.guard(lambda: win.remove_weld(welds)), "danger", "trash"
            )
            self.column.addWidget(self.fields["clear_welds"])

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

    def _coordination(self, weld):
        from weldstudio.trajectory.coordination import bind_motion
        win = self.window
        tables = [p for p in win.project.positioners if p.kind == "turntable" and len(p.axes) == 1]
        if not tables:
            return
        form = self._form("焊中变位联动")
        axes, easing = QComboBox(), QComboBox()
        for p in tables:
            axes.addItem(p.name or p.id, p.id)
        easing.addItem("线性", "linear")
        easing.addItem("S 曲线", "scurve")
        segments = [s for pg in win.project.programs for s in pg.segments
                    if s.weld_id == weld.id and s.positioner_motion]
        first = segments[0].positioner_motion if segments else {}
        last = segments[-1].positioner_motion if segments else {}
        if first:
            axes.setCurrentIndex(axes.findData(first["axis_id"]))
            easing.setCurrentIndex(easing.findData(first["smooth"]))
        start = number(first.get("start_deg", tables[0].axes[0].home), -3600., 3600., "°", 3)
        end = number(last.get("end_deg", 10.), -3600., 3600., "°", 3)
        proc = process_for(win.project, weld)
        speed = proc.passes and proc.passes[0].speed_mm_s or proc.speed_mm_s
        ratio = number(segments[0].speed_mm_s/speed if segments else 1., .1, 1., "", 2)
        for title, widget in (("外轴", axes), ("起始角", start), ("终止角", end), ("速度系数", ratio), ("插补", easing)):
            form.addRow(title, widget)

        def apply(enabled):
            if enabled:
                bind_motion(win.project, weld, axes.currentData(), start.value(), end.value(),
                            easing.currentData(), ratio.value())
            else:
                from copy import deepcopy
                from weldstudio.core.project_io import validate_project
                candidate = deepcopy(win.project)
                for pg in candidate.programs:
                    for seg in pg.segments:
                        if seg.weld_id == weld.id and seg.positioner_motion:
                            seg.positioner_motion = None
                            spec = proc.passes[seg.pass_index] if seg.pass_index is not None else None
                            seg.speed_mm_s = spec and spec.speed_mm_s or proc.speed_mm_s
                validate_project(candidate)
                win.project.programs = candidate.programs
            win.modified()
            win.station.edited()
            win.refresh_tree()
            win.summary.setText("联动设置已更改，请按 F8 重新全检")
        enable = button("应用联动", lambda: win.guard(lambda: apply(True)), "primary")
        self.fields.update(coord_start=start, coord_end=end, coord_ratio=ratio, coord_apply=enable,
                           coord_axis=axes, coord_smooth=easing)
        self._row(enable, button("关闭联动", lambda: win.guard(lambda: apply(False))))

    def _weld(self, w):
        win = self.window
        report = win.reports.get(w.id)
        if not w.enabled:
            self.status = badge("已禁用", "#586573", "#ebeff4")
        elif win.station.kin:
            self.status = badge("整机模式", "#096757", "#dcf8eb")
        elif report and report.conflicts:
            self.status = badge("碰撞  COLLISION", "#bc2439", "#ffe6e9")
        elif report:
            self.status = badge("安全  CLEAR", "#097450", "#dcf8eb")
        else:
            self.status = badge("待检测", "#3a6d9e", "#e9f2ff")
        self._row(label(f"{w.name}  /  焊缝", "title"), self.status)
        self.column.addWidget(label(f"长度  {w.length:.2f} mm    ·    坡口角  {w.points[0].groove_angle_deg:.1f}°"))
        check = QCheckBox("参与规划与焊接（启用）")
        check.setChecked(w.enabled)
        if win.project.setups:
            owner = next(s for s in win.project.setups if w.id in s.weld_ids)
            self.column.addWidget(label(f"{owner.id}    ·    {owner.name}", "label"))
            check.setEnabled(owner.id == win.project.active_setup_id)
        check.toggled.connect(lambda enabled: win.set_weld_enabled(w, enabled))
        self.fields["enabled"] = check
        self.column.addWidget(check)
        if win.station.dual_assignment:
            self._ownership(w)
        if w.enabled and win.station.kin and not win.station.is_dual:
            self._coordination(w)
        info = win.classifications[w.id]
        tags = [badge(info.display_label, "#11518e", "#e6f1ff")]
        if info.end_wrap:
            tags.append(badge("端面包角", "#99551c", "#fff0dc"))
        if info.travel_vertical:
            tags.append(badge("向上行走" if info.travel_vertical == "up" else "向下行走", "#395377", "#edf2fa"))
        self._row(*tags)
        values = info.plate_thickness_mm
        caption = f"估算板厚    {values[0]:g} mm  /  {values[1]:g} mm" if values else "板厚未唯一判定"
        self.column.addWidget(label(caption, "label"))
        self.fields["focus_weld"] = button("聚焦焊缝", lambda: win.focus_weld(w))
        self.fields["apply_process_to_same_position"] = button(
            "应用工艺至同位置焊缝", lambda: win.guard(lambda: win.apply_process_to_same_position(w)))
        self._row(self.fields["focus_weld"], self.fields["apply_process_to_same_position"])
        same_type = win.similar_welds(w, mode="same_size_and_type")
        same_len = win.similar_welds(w, mode="same_length")
        self.column.addWidget(label("同类候选批量筛选（非真实焊缝一键排除）", "label"))
        if w.enabled:
            self.fields["toggle_similar_welds"] = button(
                f"一键取消同尺寸同类（{len(same_type)} 条）",
                lambda: win.guard(lambda: win.set_similar_welds_enabled(w, False, mode="same_size_and_type")),
            )
        else:
            self.fields["toggle_similar_welds"] = button(
                f"恢复启用同尺寸同类（{len(same_type)} 条）",
                lambda: win.guard(lambda: win.set_similar_welds_enabled(w, True, mode="same_size_and_type")),
            )
        self.fields["delete_similar_welds"] = button(
            f"删除同尺寸同类（{len(same_type)} 条）",
            lambda: win.guard(lambda: win.remove_similar_welds(w, mode="same_size_and_type")),
            "danger", "trash",
        )
        self._row(self.fields["toggle_similar_welds"], self.fields["delete_similar_welds"])
        self.fields["disable_same_length"] = button(
            f"取消同尺寸全部（{len(same_len)} 条）",
            lambda: win.guard(lambda: win.set_similar_welds_enabled(w, False, mode="same_length")),
        )
        self.fields["disable_same_length"].setEnabled(any(s.enabled for s in same_len))
        self.fields["select_similar_welds"] = button(
            f"在列表全选同类（{len(same_type)} 条）",
            lambda: win.guard(lambda: win.select_similar_welds(w, mode="same_size_and_type")),
        )
        self._row(self.fields["disable_same_length"], self.fields["select_similar_welds"])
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
        if win.station.is_dual:
            self.column.addWidget(button("查看全站分配与负载", lambda: win.select("welds_root", None), "primary"))
            return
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
            if self.window.station.has_coordination([w]):
                with QSignalBlocker(self.fields[k]):
                    self.fields[k].setCurrentText(w.settings[k])
                self.window.summary.setText("请先关闭联动再更换工艺")
                return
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
        _, angles = matrix_to_xyz_wpr(matrix)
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
        self.fields["auto_lay_flat"] = button(
            "一键自动放平贴台（消除自带倾角）",
            partial(win.guard, partial(win.auto_lay_flat, [p])),
            "primary", "fit",
        )
        self.fields["auto_lay_flat"].setToolTip("自动识别底面倾角与平面斜置，使工件严丝合缝贴合载物台且长边沿 X 摆正")
        self.column.addWidget(self.fields["auto_lay_flat"])
        self.fields["align_picked_face"] = button(
            "以 3D 选中平面作为底面贴台",
            partial(win.guard, partial(win.align_selected_face_to_table, parts=[p])),
        )
        self.fields["align_picked_face"].setToolTip("请先在视口顶部切换到「拾取面」并单击目标底面")
        self.column.addWidget(self.fields["align_picked_face"])
        for controls in (
            (("center_on_table", "居中落台", partial(win.center_on_table, [p])),
             ("snap_to_table", "贴合台面", partial(win.snap_to_table, [p]))),
            tuple(("rotate_"+axis, f"绕{axis.upper()} 90°", partial(win.rotate_part_90, p, axis))
                  for axis in "zxy"),
        ):
            row = QHBoxLayout()
            row.setSpacing(5)
            for key, title, callback in controls:
                control = button(title, partial(win.guard, callback))
                control.setToolTip("只移动当前工件，按当前支撑面高度贴合。跨件焊缝可能需重新识别。")
                self.fields[key] = control
                row.addWidget(control)
            self.column.addLayout(row)
        if len(win.project.parts) > 1:
            self.column.addWidget(button("全部可见件整体居中贴台", partial(win.guard, win.center_on_table)))
            self.fields["ground_visible"] = button("全部可见件整体落台", partial(win.guard, win.center_and_ground_parts))
            self.column.addWidget(self.fields["ground_visible"])
            self.column.addWidget(label("下方按钮只移动当前件，可能改变装配关系。"))
        self.fields["ground_part"] = button("一键居中落台 (归零原点)",
                                            partial(win.guard, partial(win.center_and_ground_parts, [p])))
        self.column.addWidget(self.fields["ground_part"])
        self.fields["delete_part"] = button(
            "删除此 CAD 部件",
            lambda: win.guard(lambda: win.remove_part([p])),
            "danger", "trash",
        )
        self.column.addWidget(self.fields["delete_part"])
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
            for spec in s.passes:
                if spec.weave or spec.weave is None and s.weave:
                    self.column.addWidget(label(f"{spec.name} · {spec.weave_pattern}  ±{spec.weave_width_mm:g} mm"
                                                f"  {spec.weave_frequency_hz:g} Hz  停留 {spec.weave_dwell_s:g} s"))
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
