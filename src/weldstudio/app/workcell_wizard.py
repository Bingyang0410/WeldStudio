"""New cell assembly. The preview and the installed project use the same draft."""
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QPointF, QRectF, QSignalBlocker
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QScrollArea, QVBoxLayout, QWidget)

from weldstudio import EXAMPLES
from weldstudio.cad.importer import import_part
from weldstudio.collision.scene import build_world, check_world
from weldstudio.core.assets import MAX_COMPONENT_BYTES
from weldstudio.core.models import Project, WeldError
from weldstudio.core.project_io import load_project, validate_project
from weldstudio.robot import load_robot
from weldstudio.robot.kinematics import link_transforms
from weldstudio.robot.layout import DISCLAIMER, center_on_table, place_robot_relative_to_table
from weldstudio.robot.layout import place_gantry_inverted_workcell
from weldstudio.robot.mount import component_station, torch_mount
from weldstudio.robot.platforms import TABLE_LIMITS, table_dimensions
from weldstudio.robot.robot_lib import list_robot_components
from .properties import button, number
from .style import icon


@dataclass(frozen=True)
class WorkcellSpec:
    table_preset: str = "table_compact"
    custom_table_mm: tuple | None = None
    add_risers: bool = False
    robot: str | Path = "weld6_demo"
    side: str = "front"
    clearance_mm: float | None = None
    lateral_offset_mm: float = 0.
    base_z_mm: float | None = None
    auto_base_z: bool = True
    part_mode: str = "empty"
    part_path: str | Path | None = None
    auto_center: bool = True
    torch_length_mm: float | None = None
    torch_nozzle_mm: float | None = None
    torch_body_mm: float | None = None
    torch_stickout_mm: float | None = None
    layout_mode: str = "floor_pedestal"
    gantry_stroke_mm: float | None = None
    gantry_height_mm: float | None = None
    gantry_lateral_mm: float = 0.


def _robot_source(robot):
    p = Project()
    if robot == "weld6_demo":
        template = load_project(EXAMPLES/"demo_mvp2_cell.weldproj")
        p.robots, p.assets = template.robots, template.assets
        # Demo-only long stickout setup. The TCP and nozzle share one datum.
        p.cell.stickout_clearance_mm = 28.
        p.cell.tcp_matrix = torch_mount(p.cell)
        kin = load_robot(p.robots[0], p.assets)
        p.cell.work_angle_deg, p.cell.travel_angle_deg = 78., 5.
    else:
        path = Path(robot)
        with path.open("rb") as stream:
            data = stream.read(MAX_COMPONENT_BYTES+1)
        if len(data) > MAX_COMPONENT_BYTES:
            raise WeldError("ERR_PACKAGE", "组件压缩包过大")
        p, kin = component_station(p, path, data)
        p.cell.work_angle_deg = 70.
    return p, kin


def prepare_workcell(window, spec, cache=None):
    """No mutation of live geometry, station, solver, programs or corrections."""
    cache = {} if cache is None else cache
    if cache.get("robot") != spec.robot:
        cache["source"] = _robot_source(spec.robot)
        cache["robot"] = spec.robot
    source, arm = cache["source"]
    p = deepcopy(source)
    kin = replace(arm, model=p.robots[0])
    geometry = {}
    if spec.part_mode == "current":
        if not window.project.parts:
            raise WeldError("ERR_REFERENCE", "当前工程没有可保留的工件")
        p.parts = deepcopy(window.project.parts)
        p.welds = deepcopy(window.project.welds)
        p.settings = deepcopy(window.project.settings)
        geometry = {part.id: window.geometry[part.id] for part in p.parts}
    elif spec.part_mode == "file":
        if not spec.part_path:
            raise WeldError("ERR_REFERENCE", "请选择 CAD 工件文件")
        if cache.get("path") != spec.part_path:
            cache["part"] = import_part(spec.part_path, gap_mm=window.stitch_gap_mm)
            cache["path"] = spec.part_path
        part, geo = cache["part"]
        p.parts = [deepcopy(part)]
        geometry[part.id] = geo
    elif spec.part_mode != "empty":
        raise WeldError("ERR_REFERENCE", "初始工件选项无效")
    p.name = ("焊接工作站" if p.parts else "空工作站模板")+" · "+kin.model.name
    torch_changed = False
    for attr, val in (("length_mm", spec.torch_length_mm), ("nozzle_radius_mm", spec.torch_nozzle_mm),
                      ("body_radius_mm", spec.torch_body_mm), ("stickout_clearance_mm", spec.torch_stickout_mm)):
        if val is not None:
            setattr(p.cell, attr, float(val))
            torch_changed = True
    if torch_changed:
        p.cell.tcp_matrix = torch_mount(p.cell)
    if p.parts and spec.auto_center:
        center_on_table(p, geometry)
    options = dict(table_preset=spec.table_preset, custom_table_mm=spec.custom_table_mm,
                   add_risers=spec.add_risers, anchor=(0., 0., 0.))
    if spec.layout_mode == "gantry_inverted":
        layout = place_gantry_inverted_workcell(
            p, geometry, kin, gantry_stroke_mm=spec.gantry_stroke_mm, gantry_height_mm=spec.gantry_height_mm,
            gantry_lateral_mm=spec.gantry_lateral_mm, **options)
        p.cell.work_angle_deg = 70. if spec.robot == "weld6_demo" else 45.
    elif spec.layout_mode == "floor_pedestal":
        layout = place_robot_relative_to_table(
            p, geometry, kin, side=spec.side, clearance_mm=spec.clearance_mm,
            lateral_offset_mm=spec.lateral_offset_mm, base_z_mm=spec.base_z_mm, auto_base_z=spec.auto_base_z,
            **options)
    else:
        raise WeldError("ERR_REFERENCE", "未知工作站构型")
    q_home = kin.model.joint_zeros or (0.,)*kin.dof
    base = np.reshape(kin.model.base_matrix, (4, 4))
    links = {k: base @ m for k, m in link_transforms(kin, q_home).items()}
    flange = links["tool_flange"]
    tcp = flange @ np.reshape(p.cell.tcp_matrix, (4, 4))
    world = build_world(p, kin.model, kin, q_home, geometry=geometry)
    hits = check_world(world)
    torch_hits = [h for h in hits if any(k.startswith("torch:") for k in h.pair)]
    layout["home_torch"] = dict(
        flange_xyz=tuple(float(v) for v in flange[:3, 3]),
        tcp_xyz=tuple(float(v) for v in tcp[:3, 3]),
        torch_dir=tuple(float(v) for v in tcp[:3, 2]),
        link_xy=[tuple(float(v) for v in links[k][:2, 3]) for k in kin.links if k in links],
        status="COLLISION" if hits else "CLEAR",
        torch_collision=bool(torch_hits),
        hit_count=len(hits),
    )
    return p, geometry, kin, layout


def install_workcell(window, draft):
    p, geometry, kin, result = draft
    validate_project(p)
    window.set_project(p, prepared_kin=kin, prepared_geometry=geometry)
    window.modified()
    if p.parts:
        window.select("part", p.parts[0], reset=True)
    window.viewport.orient()
    ht = result.get("home_torch")
    tcp_note = (f" · 焊枪已挂载 Home TCP ({ht['tcp_xyz'][0]:.1f}, {ht['tcp_xyz'][1]:.1f}, {ht['tcp_xyz'][2]:.1f}) mm [{ht['status']}]"
                if ht else "")
    mode = (f"龙门倒挂 · 行程 {result['gantry_stroke_mm']:g} mm · 净高 {result['gantry_height_mm']:g} mm"
            if result.get("gantry") else f"台缘至基座中心 {result['clearance_mm']:.1f} mm")
    window.log(f"新建工作站 · {kin.model.name} · {result['table'].name} · "
               f"{mode} · 车间地面 Z {result['floor_z']:.1f} mm{tcp_note}")
    window.log(f"焊枪长 {p.cell.length_mm:g} mm · 干伸余量 {p.cell.stickout_clearance_mm:g} mm · 新识别焊缝初始工作角 {p.cell.work_angle_deg:g}°，行进角 {p.cell.travel_angle_deg:g}°。"
               +result["assessment"]["status"]+"。"+DISCLAIMER)
    return result


class PlanView(QWidget):
    """Dimensioned top view, using the same base matrix and circles as the scene."""
    draft = None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#eef4fa"))
        if self.draft is None:
            return
        p, geometry, kin, r = self.draft
        w, h, _ = r["table_dims_mm"]
        base = np.reshape(r["base_matrix"], (4, 4))
        envelope = r["assessment"]["envelope"]
        radius = envelope.max_radius_mm
        x, y = base[:2, 3]
        gantry = r.get("gantry")
        foot = 620. if gantry else r["pedestal"]["foot_width_mm"]
        shoulder = np.array(envelope.shoulder_world_mm[:2])
        low = np.minimum([-w/2, -h/2], [x-foot/2, y-foot/2])
        high = np.maximum([w/2, h/2], [x+foot/2, y+foot/2])
        if gantry:
            direction = np.asarray(r["assessment"]["direction"][:2])
            span = abs(direction)*r["half_span_mm"]
            band = abs(direction)*r["gantry_stroke_mm"]/2+radius
            low = np.minimum(low, np.minimum([x, y]-span-340, shoulder-band))
            high = np.maximum(high, np.maximum([x, y]+span+340, shoulder+band))
        elif self.height() >= 380:
            low, high = np.minimum(low, shoulder-radius), np.maximum(high, shoulder+radius)
        cx, cy = (low+high)/2
        scale = min((self.width()-68)/(high[0]-low[0]), (self.height()-58)/(high[1]-low[1]))

        def point(a, b):
            return QPointF(self.width()/2+(a-cx)*scale, self.height()/2-(b-cy)*scale)

        def box(a, b, width, height):
            return QRectF(point(a-width/2, b+height/2), point(a+width/2, b-height/2))

        painter.setPen(QPen(QColor("#dce6f0"), 1))
        for i in range(0, self.width(), 28):
            painter.drawLine(i, 0, i, self.height())
        for j in range(0, self.height(), 28):
            painter.drawLine(0, j, self.width(), j)
        painter.setPen(QPen(QColor("#315778"), 2))
        painter.setBrush(QColor("#c2d5e5"))
        painter.drawRoundedRect(box(0, 0, w, h), 5, 5)
        if r["risers"]:
            length, pad_width = r["riser_dims_mm"]
            for offset in (-.28*pad_width, .28*pad_width):
                painter.fillRect(box(0, offset, length, min(80., .23*pad_width)), QColor("#91aac1"))
        if not gantry:
            painter.setBrush(QColor("#deebf6"))
            painter.drawRoundedRect(box(x, y, foot, foot), 4, 4)
        for part in p.parts:
            if part.visible:
                lo, hi = geometry[part.id].world_mesh(part).bounds
                painter.fillRect(QRectF(point(lo[0], hi[1]), point(hi[0], lo[1])), QColor("#de9045"))
        if gantry:
            painter.setBrush(QColor(51, 82, 109, 100))
            painter.drawRect(box(x, y, *(2*span+200+200*(1-abs(direction)))))
            for sign in (-1, 1):
                painter.fillRect(box(*([x, y]+sign*span), 420, 420), QColor("#345b78"))
            painter.fillRect(box(x, y, *(540+80*abs(direction))), QColor("#f0a042"))
            painter.setBrush(Qt.NoBrush)
            for rad, color in ((radius, "#2772ba"), (envelope.sweet_outer_mm, "#008984")):
                painter.setPen(QPen(QColor(color), 2, Qt.DashLine))
                size = abs(direction)*r["gantry_stroke_mm"]+2*rad
                painter.drawRoundedRect(box(*shoulder, *size), rad*scale, rad*scale)
        painter.setBrush(Qt.NoBrush)
        for rad, color in ((radius, "#2772ba"), (envelope.sweet_outer_mm, "#008984"),
                           (envelope.sweet_inner_mm, "#008984"), (envelope.dead_radius_mm, "#b17736")):
            painter.setPen(QPen(QColor(color), 2, Qt.DashLine))
            painter.drawEllipse(point(*envelope.shoulder_world_mm[:2]), scale*rad, scale*rad)
        painter.setPen(QPen(QColor("#1f4976"), 2))
        painter.setBrush(QColor("#f8fafc"))
        origin = point(x, y)
        if not gantry:
            painter.drawEllipse(origin, 21, 21)
            painter.setPen(QPen(QColor("#136bca"), 5, Qt.SolidLine, Qt.RoundCap))
            tip = origin+QPointF(base[0, 0], -base[1, 0])*39
            painter.drawLine(origin, tip)
            for sign in (-1, 1):
                painter.drawLine(tip, tip+(origin-tip)*.27+QPointF(base[1, 0], base[0, 0])*sign*7)
        ht = r.get("home_torch")
        if ht:
            pts = [point(px, py) for px, py in ht["link_xy"]]
            if len(pts) >= 2:
                painter.setPen(QPen(QColor("#2c5a82"), 3, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                for a, b in zip(pts, pts[1:]):
                    painter.drawLine(a, b)
                if gantry:
                    painter.setPen(QPen(QColor("#173e69"), 1.6))
                    for joint in pts:
                        painter.drawEllipse(joint, 3, 3)
            flange_pt = point(ht["flange_xyz"][0], ht["flange_xyz"][1])
            tcp_pt = point(ht["tcp_xyz"][0], ht["tcp_xyz"][1])
            tcolor = QColor("#d12740" if ht["status"] == "COLLISION" else "#e67e22")
            painter.setPen(QPen(tcolor, 4, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(flange_pt, tcp_pt)
            painter.setBrush(QColor("#f59f00" if ht["status"] == "CLEAR" else "#d12740"))
            painter.setPen(QPen(QColor("#7d3b00"), 1.5))
            painter.drawEllipse(tcp_pt, 5.5, 5.5)
            painter.setPen(QColor("#9a4700" if ht["status"] == "CLEAR" else "#bc1e36"))
            tag = QRectF(tcp_pt.x()+8, tcp_pt.y()-29 if gantry else tcp_pt.y()-10, 36, 20)
            if gantry:
                painter.fillRect(tag, QColor("#ffeed6"))
            painter.drawText(tag, Qt.AlignCenter, "TCP")
        painter.setPen(QColor("#244969"))
        if not gantry and not p.parts and w*scale >= 124 and h*scale >= 65:
            painter.drawText(QRectF(point(0, 0)-QPointF(100, 12), point(0, 0)+QPointF(100, 12)),
                             Qt.AlignCenter, f"{w:g} × {h:g} mm")
        heading = QRectF(7, 5, 144, 24)
        painter.fillRect(heading, QColor("#eef4fa"))
        painter.drawText(heading, Qt.AlignCenter, "俯视   +Y ↑     +X →")


def _row(*items):
    row = QHBoxLayout()
    row.setSpacing(10)
    for item in items:
        row.addWidget(item)
    return row


def _heading(text, name):
    title = QLabel(text)
    title.setObjectName(name)
    return title


def _card(title):
    panel = QFrame()
    panel.setObjectName("card")
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(20, 16, 20, 18)
    layout.setSpacing(12)
    layout.addWidget(_heading(title, "cardtitle"))
    return panel, layout


class WorkcellWizardDialog(QDialog):
    def __init__(self, window, *, component_root=None):
        super().__init__(window)
        self.window = window
        self.cache = {}
        self.draft = None
        self.setWindowTitle("新建工作站向导")
        self.setWindowIcon(icon("robot"))
        self.resize(1220, 865)
        self.setStyleSheet("""
            QDialog, QWidget#page {background:#edf2f8;}
            QScrollArea {background:transparent; border:0;}
            QFrame#card {background:white; border:1px solid #d7e2ed; border-radius:12px;}
            QLabel#headline {font-size:25px; font-weight:700; color:#102f56;}
            QLabel#cardtitle {font-size:17px; font-weight:600; color:#184777;}
            QLabel#muted {color:#536f8a;}
            QLabel#metric {font-weight:600; color:#133d67;}
            QLabel#status {background:#e4f5f2; color:#17635b; padding:10px; border-radius:6px;}
            QPushButton#primary {font-size:16px; padding:12px 32px;}
            QComboBox, QDoubleSpinBox, QLineEdit {padding:7px; background:#f8fbff;}
        """)
        root = QVBoxLayout(self)
        root.setContentsMargins(26, 20, 26, 20)
        root.setSpacing(14)
        root.addWidget(_heading("新建工作站向导", "headline"))
        root.addWidget(_heading("设置工作台、机器人和工件。创建后可将空站保存为 .weldproj 模板。", "muted"))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        page = QWidget()
        page.setObjectName("page")
        scroll.setWidget(page)
        root.addWidget(scroll, 1)
        content = QHBoxLayout(page)
        content.setContentsMargins(0, 0, 0, 0)
        content.setSpacing(18)
        left = QVBoxLayout()
        left.setSpacing(12)
        content.addLayout(left, 11)
        panel, table = _card("01    工作台与支撑")
        left.addWidget(panel, 3)
        self.table_combo = QComboBox()
        for ident, name in (("compact", "紧凑焊接工作台"), ("standard", "标准重型焊接工作台"),
                            ("heavy", "大型钢构焊接平台"), ("adaptive", "自适应工件尺寸"), ("custom", "自定义尺寸")):
            self.table_combo.addItem(name, "table_"+ident)
        self.risers = QCheckBox("加装 60 mm 平行工件垫块")
        self.layout_mode = QComboBox()
        self.layout_mode.addItem("地面立柱工作站", "floor_pedestal")
        self.layout_mode.addItem("悬臂龙门倒挂工作站（超大件推荐）", "gantry_inverted")
        table.addWidget(self.layout_mode)
        table.addLayout(_row(self.table_combo, self.risers))
        self.dimensions = [number(d, *bounds, " mm", 1) for d, bounds in zip((900, 700, 750), TABLE_LIMITS)]
        table.addLayout(self._fields(("长度 X", "宽度 Y", "高度 Z"), self.dimensions))
        panel, arm = _card("02    机械臂与相对摆放")
        left.addWidget(panel, 5)
        self.robot_search = QLineEdit()
        self.robot_search.setPlaceholderText("搜索品牌或型号")
        self.robot_combo = QComboBox()
        self.robot_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.robot_combo.setMinimumContentsLength(21)
        self.robots = [("weld6_demo  ·  内置六轴", "weld6_demo")]
        for brand, files in list_robot_components(component_root).items():
            self.robots.extend((f"{brand}  /  {f.stem}", str(f)) for f in files)
        self._filter()
        arm.addLayout(_row(self.robot_search, self.robot_combo))
        arm.addLayout(_row(button("从磁盘浏览 .hecz / .hemz…", self._browse_robot),
                           _heading("组件将随工程一起保存", "muted")))
        self.side = QComboBox()
        for name, key in (("前侧  −Y", "front"), ("后侧  +Y", "back"), ("左侧  −X", "left"), ("右侧  +X", "right")):
            self.side.addItem(name, key)
        self.auto = QCheckBox("自动推荐距离与标高")
        self.auto.setChecked(True)
        arm.addLayout(_row(self.side, self.auto))
        self.clearance = number(180., 1., 20000., " mm")
        self.lateral = number(0., -20000., 20000., " mm")
        self.base_z = number(0., -2000., 10000., " mm")
        self.floor_fields = self._fields(("基座中心距台缘", "沿台边偏置", "相对承载面标高"),
                                         (self.clearance, self.lateral, self.base_z))
        arm.addLayout(self.floor_fields)
        self.gantry_stroke = number(3000., 100., 100000., " mm")
        self.gantry_height = number(1800., 300., 15000., " mm")
        self.gantry_lateral = number(-260., -20000., 20000., " mm")
        self.gantry_fields = self._fields(("导轨行程", "横梁净高", "横向偏置"),
                                          (self.gantry_stroke, self.gantry_height, self.gantry_lateral))
        arm.addLayout(self.gantry_fields)
        note = _heading("前后侧沿世界 X 偏置，左右侧沿世界 Y 偏置。基座 +X 始终朝向台心。", "muted")
        note.setWordWrap(True)
        self.layout_note = note
        self.floor_note = note.text()
        arm.addWidget(note)
        self.torch_custom = QCheckBox("自定义焊枪尺寸（取消勾选使用所选机器人默认配置）")
        arm.addWidget(self.torch_custom)
        self.torch_length = number(148., 40., 2000., " mm")
        self.torch_stickout = number(28., 0., 300., " mm")
        self.torch_nozzle = number(7., .1, 200., " mm")
        self.torch_body = number(16., .1, 300., " mm")
        arm.addLayout(self._fields(("焊枪长度", "干伸余量", "喷嘴半径", "枪体半径"),
                                   (self.torch_length, self.torch_stickout, self.torch_nozzle, self.torch_body)))
        panel, part = _card("03    初始工件")
        left.addWidget(panel, 2)
        self.part_mode = QComboBox()
        self.part_mode.addItem("暂不导入（创建空工作站模板）", "empty")
        self.part_mode.addItem("保留当前工程工件与焊缝", "current")
        self.part_mode.addItem("从文件导入 CAD…", "file")
        self.auto_center = QCheckBox("自动居中并贴合台面")
        self.auto_center.setChecked(True)
        part.addLayout(_row(self.part_mode, self.auto_center))
        self.part_path = QLineEdit()
        self.part_path.setPlaceholderText("STEP / IGES / STL")
        self.browse_part = button("选择工件…", self._browse_part)
        part.addLayout(_row(self.part_path, self.browse_part))

        panel, summary = _card("实时布局    /    世界坐标 · mm")
        content.addWidget(panel, 10)
        self.plan = PlanView()
        self.plan.setMinimumSize(375, 192)
        summary.addWidget(self.plan, 1)
        summary.addWidget(_heading("蓝色 最大截圆 · 青色 推荐环 · 琥珀 内死区 · 橙线+TCP 焊枪初始态", "muted"))
        metrics = QGridLayout()
        self.values = []
        self.metric_labels = []
        for i, name in enumerate(("工作台尺寸", "承载面 / 地面", "基座 XYZ", "朝向台心", "立柱底座高度",
                                  "最大截圆半径", "推荐作业半径", "焊枪挂载与初始状态", "Home 位 TCP (mm)",
                                  "焊枪规格 (长/干伸)", "初始工作角 / 行进角")):
            value = _heading("—", "metric")
            value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.values.append(value)
            self.metric_labels.append(_heading(name, "muted"))
            metrics.addWidget(self.metric_labels[-1], i, 0)
            metrics.addWidget(value, i, 1)
        summary.addLayout(metrics)
        self.summary = _heading("", "status")
        self.summary.setWordWrap(True)
        summary.addWidget(self.summary)
        hint = _heading(DISCLAIMER, "muted")
        hint.setWordWrap(True)
        summary.addWidget(hint)
        footer = QHBoxLayout()
        self.error = _heading("", "muted")
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color:#b23b35")
        footer.addWidget(self.error, 1)
        footer.addWidget(button("取消", self.reject))
        self.create_button = button("一键创建工作站", self.create, "primary")
        footer.addWidget(self.create_button)
        root.addLayout(footer)
        for box in (self.table_combo, self.side, self.robot_combo, self.part_mode):
            box.currentIndexChanged.connect(self.refresh)
        self.layout_mode.currentIndexChanged.connect(self._layout_changed)
        for box in (*self.dimensions, self.clearance, self.lateral, self.base_z,
                    self.gantry_stroke, self.gantry_height, self.gantry_lateral,
                    self.torch_length, self.torch_stickout, self.torch_nozzle, self.torch_body):
            box.valueChanged.connect(self.refresh)
        for box in (self.auto, self.risers, self.auto_center, self.torch_custom):
            box.toggled.connect(self.refresh)
        self.robot_search.textChanged.connect(self._filter)
        self.part_path.textChanged.connect(self.refresh)
        self.refresh()

    @staticmethod
    def _fields(titles, boxes):
        grid = QGridLayout()
        for i, (title, box) in enumerate(zip(titles, boxes)):
            grid.addWidget(_heading(title, "muted"), 0, i)
            grid.addWidget(box, 1, i)
        return grid

    def _filter(self):
        keyword = self.robot_search.text().casefold().strip()
        old = self.robot_combo.currentData()
        with QSignalBlocker(self.robot_combo):
            self.robot_combo.clear()
            for name, value in self.robots:
                if keyword in name.casefold():
                    self.robot_combo.addItem(name, value)
            if self.robot_combo.findData(old) >= 0:
                self.robot_combo.setCurrentIndex(self.robot_combo.findData(old))
        if hasattr(self, "create_button"):
            self.refresh()

    def _browse_robot(self):
        path = QFileDialog.getOpenFileName(self, "加载机器人", "", "机器人 (*.hecz *.hemz)")[0]
        if path:
            self.robots.insert(0, (Path(path).name, path))
            self.robot_search.clear()
            self._filter()
            self.robot_combo.setCurrentIndex(0)

    def _browse_part(self):
        path = QFileDialog.getOpenFileName(self, "选择 CAD 工件", "", "CAD (*.step *.stp *.igs *.iges *.stl)")[0]
        if path:
            self.part_path.setText(path)

    def _layout_changed(self):
        if self.layout_mode.currentData() == "gantry_inverted":
            if self.table_combo.currentData() == "table_compact":
                self.table_combo.setCurrentIndex(self.table_combo.findData("table_adaptive"))
        self.refresh()

    def spec(self):
        custom_torch = self.torch_custom.isChecked()
        return WorkcellSpec(self.table_combo.currentData(), tuple(b.value() for b in self.dimensions),
                            self.risers.isChecked(), self.robot_combo.currentData(), self.side.currentData(),
                            None if self.auto.isChecked() else self.clearance.value(), self.lateral.value(),
                            self.base_z.value(), self.auto.isChecked(), self.part_mode.currentData(),
                            self.part_path.text().strip(), self.auto_center.isChecked(),
                            self.torch_length.value() if custom_torch else None,
                            self.torch_nozzle.value() if custom_torch else None,
                            self.torch_body.value() if custom_torch else None,
                            self.torch_stickout.value() if custom_torch else None,
                            self.layout_mode.currentData(), None if self.auto.isChecked() else self.gantry_stroke.value(),
                            None if self.auto.isChecked() else self.gantry_height.value(), self.gantry_lateral.value())

    def refresh(self):
        spec = self.spec()
        gantry = spec.layout_mode == "gantry_inverted"
        self.side.setVisible(not gantry)
        self.auto.setText("自动推荐行程与净高" if gantry else "自动推荐距离与标高")
        self.layout_note.setText("沿工作台长轴滑行。净高从承载面量至导轨下缘，F8 按焊缝自动分区。"
                                 if gantry else self.floor_note)
        for grid, visible in ((self.gantry_fields, gantry), (self.floor_fields, not gantry)):
            for i in range(grid.count()):
                grid.itemAt(i).widget().setVisible(visible)
        self.gantry_stroke.setEnabled(not spec.auto_base_z)
        self.gantry_height.setEnabled(not spec.auto_base_z)
        self.metric_labels[3].setText("倒挂导轨行程" if gantry else "朝向台心")
        self.metric_labels[4].setText("横梁净高" if gantry else "立柱底座高度")
        self.draft = None
        self.error.clear()
        self.clearance.setEnabled(not spec.auto_base_z)
        self.base_z.setEnabled(not spec.auto_base_z)
        for box in (self.torch_length, self.torch_stickout, self.torch_nozzle, self.torch_body):
            box.setEnabled(self.torch_custom.isChecked())
        self.part_path.setEnabled(spec.part_mode == "file")
        self.browse_part.setEnabled(spec.part_mode == "file")
        self.auto_center.setEnabled(spec.part_mode != "empty")
        for box, dim in zip(self.dimensions, table_dimensions(spec.table_preset, custom_table_mm=spec.custom_table_mm)):
            box.setEnabled(spec.table_preset == "table_custom")
            with QSignalBlocker(box):
                box.setValue(dim)
        try:
            if not spec.robot:
                raise WeldError("ERR_REFERENCE", "没有匹配的机器人，请调整搜索词或从磁盘选择")
            self.draft = prepare_workcell(self.window, spec, self.cache)
            p, _, _, r = self.draft
            if not self.torch_custom.isChecked():
                for box, val in ((self.torch_length, p.cell.length_mm),
                                 (self.torch_stickout, p.cell.stickout_clearance_mm),
                                 (self.torch_nozzle, p.cell.nozzle_radius_mm),
                                 (self.torch_body, p.cell.body_radius_mm)):
                    with QSignalBlocker(box):
                        box.setValue(val)
            if spec.auto_base_z:
                fields = (((self.gantry_stroke, "gantry_stroke_mm"), (self.gantry_height, "gantry_height_mm"))
                          if gantry else ((self.clearance, "clearance_mm"), (self.base_z, "base_z_mm")))
                for box, key in fields:
                    with QSignalBlocker(box):
                        box.setValue(r[key])
            if spec.table_preset == "table_adaptive":
                for box, value in zip(self.dimensions, r["table_dims_mm"]):
                    with QSignalBlocker(box):
                        box.setValue(value)
            base = np.reshape(r["base_matrix"], (4, 4))
            env = r["assessment"]["envelope"]
            ht = r["home_torch"]
            torch_state = ("已挂载法兰 · Home 位安全 (CLEAR)" if ht["status"] == "CLEAR"
                           else f"已挂载法兰 · Home 位干涉 ({ht['hit_count']} 处 COLLISION)")
            values = (" × ".join(f"{d:g}" for d in r["table_dims_mm"]),
                      f"Z {r['bearing_z']:g}   /   Z {r['floor_z']:g}",
                      "   /   ".join(f"{x:.1f}" for x in base[:3, 3]),
                      (f"{r['gantry_stroke_mm']:.1f}" if gantry else f"+X → ({base[0, 0]:z.3f}, {base[1, 0]:z.3f}, 0)"),
                      (f"{r['gantry_height_mm']:.1f}" if gantry else f"{r['pedestal']['height_mm']:.1f}"),
                      f"{env.max_radius_mm:.1f}",
                      f"{env.sweet_inner_mm:.1f} – {env.sweet_outer_mm:.1f}",
                      torch_state,
                      "   /   ".join(f"{x:.1f}" for x in ht["tcp_xyz"]),
                      f"长 {p.cell.length_mm:g} · 干伸 {p.cell.stickout_clearance_mm:g} mm",
                      f"{p.cell.work_angle_deg:g}°   /   {p.cell.travel_angle_deg:g}°")
            for field, text in zip(self.values, values):
                field.setText(text)
            lines = r["assessment"]["status"].splitlines()
            self.summary.setText(lines[0] if len(lines) == 1 else f"共 {len(lines)} 件 · 详情见提示")
            self.summary.setToolTip("\n".join(lines))
            if np.linalg.norm(env.shoulder_world_mm[:2]) > env.max_radius_mm:
                self.error.setText("台心超出参考圈，建议缩小台面或更换长臂机器人。")
        except (OSError, ValueError, RuntimeError) as exc:
            self.error.setText(str(exc))
            self.summary.setText("请调整左侧参数")
            for field in self.values:
                field.setText("—")
        self.plan.draft = self.draft
        self.plan.update()
        self.create_button.setEnabled(self.draft is not None)

    def create(self):
        if self.draft and self.window.confirm():
            try:
                install_workcell(self.window, self.draft)
            except (ValueError, RuntimeError, OSError) as exc:
                self.error.setText(str(exc))
                return
            self.accept()
