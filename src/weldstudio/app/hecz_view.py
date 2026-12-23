"""Transient CAD articulation. The project and scanned station never receive demo poses."""
import numpy as np
import pyvista as pv
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QSlider, QVBoxLayout, QWidget

from weldstudio.core.models import WeldError
from weldstudio.export.ir import matrix_to_xyz_wpr
from weldstudio.robot.hecz_kin import build_robot_kin
from weldstudio.robot.kinematics import joint_vector, link_transforms
from weldstudio.trajectory.hecz_demo import generate_demo
from .properties import button, label, number
from .style import badge
from .viewport import line, poly


class JointPanel(QWidget):
    def __init__(self, preview):
        super().__init__()
        self.preview = preview
        info = preview.info
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(6)
        header = QHBoxLayout()
        header.addWidget(label("关节姿态", "title"))
        header.addStretch()
        header.addWidget(badge(f"{info.dof} 自由度", "#075cae", "#e5f1ff"))
        col.addLayout(header)
        model = label(f"{info.name}    /    {info.robot_type}")
        model.setTextFormat(Qt.PlainText)
        model.setWordWrap(True)
        col.addWidget(model)
        self.sliders, self.boxes = [], []
        for i, j in enumerate(info.active):
            unit = "°" if j.kind == "revolute" else " mm"
            title = QHBoxLayout()
            name = label(j.name, "label")
            name.setTextFormat(Qt.PlainText)
            title.addWidget(name)
            title.addStretch()
            title.addWidget(label(f"[{j.lower:g}, {j.upper:g}]{unit}    ·    最高 {j.max_velocity:g}{unit}/s"))
            col.addLayout(title)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(round(j.lower*100), round(j.upper*100))
            slider.setSingleStep(10)
            slider.setPageStep(500)
            slider.setStyleSheet("""
                QSlider::groove:horizontal {height:5px; background:#dae5f0; border-radius:2px;}
                QSlider::sub-page:horizontal {background:#2677ce; border-radius:2px;}
                QSlider::handle:horizontal {width:14px; margin:-5px 0; border-radius:7px; background:#104f99;}
            """)
            box = number(preview.q[i], j.lower, j.upper, unit, 2)
            box.setFixedWidth(112)
            row = QHBoxLayout()
            row.addWidget(slider, 1)
            row.addWidget(box)
            col.addLayout(row)
            self.sliders.append(slider)
            self.boxes.append(box)
            slider.valueChanged.connect(lambda v, idx=i: preview.edit(idx, v/100))
            box.valueChanged.connect(lambda v, idx=i: preview.edit(idx, v))

        row = QHBoxLayout()
        row.addWidget(label("世界 TCP    /    mm · deg", "label"))
        row.addStretch()
        self.reset = button("回零位", lambda: preview.set_joints(info.reset_joints))
        row.addWidget(self.reset)
        col.addLayout(row)
        grid = QGridLayout()
        self.values = []
        for i, key in enumerate("XYZWPR"):
            field = label("")
            field.setStyleSheet("background:#edf4fc; color:#124c85; padding:6px 4px;"
                                "font:bold 13px Consolas; border-radius:4px;")
            grid.addWidget(field, i//3, i % 3)
            self.values.append(field)
        col.addLayout(grid)
        self.joint_demo = button("生成关节演示轨迹", lambda: preview.request("joint"), "primary")
        self.ik_demo = button("生成 IK 示教演示轨迹", lambda: preview.request("ik"))
        col.addWidget(self.joint_demo)
        col.addWidget(self.ik_demo)
        note = label("仅供预览，未做碰撞检测。切换部件后恢复文件姿态。")
        note.setWordWrap(True)
        col.addWidget(note)
        self.refresh()

    def refresh(self):
        for slider, box, v in zip(self.sliders, self.boxes, self.preview.q):
            with QSignalBlocker(slider), QSignalBlocker(box):
                slider.setValue(round(100*v))
                box.setValue(v)
        xyz, wpr = matrix_to_xyz_wpr(self.preview.tcp)
        for field, key, value in zip(self.values, "XYZWPR", (*xyz, *wpr)):
            field.setText(f"{key} {value: .2f}")


class HeczPreview:
    def __init__(self, window):
        self.w = window
        self.v = window.viewport
        self.timeline_panel = window.timeline_panel
        self.timeline_panel.timeline.posed.connect(self.pose)
        self.part = self.info = self.kin = self.panel = self.solved = None
        self.actors = {}
        self.marker = self.path = None

    def select(self, part):
        info = self.w.geometry[part.id].kinematics if part and part.visible else None
        part = part if info and info.dof else None
        if self.part is part:
            return
        try:
            kin = build_robot_kin(info) if part else None
        except WeldError as exc:
            # Preserve safe, already decoded static geometry if a joint record
            # disagrees with the saved pose. Never animate the inconsistent rig.
            self.w.log(f"{exc} · 仅显示文件中的静态姿态")
            part = info = kin = None
        self.panel = self.solved = self.marker = self.path = None
        self.actors.clear()
        self.part, self.info, self.kin = part, info, kin
        station = self.w.station
        if part:
            self.timeline_panel.load(None, None, preview=True)
            self.base = np.reshape(part.matrix, (4, 4))
            self.q = info.joint_values
            self.tcp = self._links()["tool_flange"] @ info.tool_frame
            for message in info.warnings:
                self.w.log(message)
        elif station.kin:
            station.rebuild()
            solved = station.solved
            if solved and not solved.cancelled:
                station.view.set_path(solved)
            else:
                solved = None
            self.timeline_panel.load(station.program, solved)
        else:
            self.timeline_panel.load(None, None)
        self.timeline_panel.setVisible(bool(part or station.kin))
        for step in self.w.steps:
            step.setVisible(not part and not station.kin)

    def _links(self):
        return {name: self.base @ t for name, t in link_transforms(self.kin, self.q).items()}

    def attach(self, part):
        """Called only for scene construction. One persistent actor per visible link."""
        self.base = np.reshape(part.matrix, (4, 4))
        links = self._links()
        self.actors.clear()
        for name, meshes in self.kin.collision_meshes.items():
            if not meshes:
                continue
            groups = []
            for mesh in meshes:
                data = poly(mesh)
                data.cell_data["material"] = mesh.visual.face_colors[:, :3]
                groups.append(data)
            data = groups[0] if len(groups) == 1 else pv.merge(groups, merge_points=False)
            actor = self.v.add_mesh(data, scalars="material", rgb=True, preference="cell",
                                    ambient=.37, diffuse=.68, specular=.15, pickable=False,
                                    render=False, reset_camera=False)
            actor.user_matrix = links[name]
            self.actors[name] = actor
        self.tcp = links["tool_flange"] @ self.info.tool_frame
        if self.panel:
            self.panel.refresh()
        return next(iter(self.actors.values()))

    def annotate(self):
        self.marker = self.v._annotation(pv.Sphere(radius=self.v.span*.012), "#dd2666")
        self.marker.SetPosition(*self.tcp[:3, 3])
        self.path = None
        self._draw_path()

    def _draw_path(self):
        self.v.motion_points = None
        if self.path:
            self.v.overlay.RemoveActor(self.path)
            self.path = None
        if self.solved:
            pts = np.array([f.tcp_matrix[:3, 3] for f in self.solved.frames])
            self.v.motion_points = pts
            keep = np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-7]
            if self.v.show_paths and keep.sum() >= 2:
                tube = line(pts[keep]).tube(radius=self.v.span*.0037, n_sides=12)
                self.path = self.v._annotation(tube, "#0064df")

    def clear_demo(self):
        if self.solved:
            self.solved = None
            self.timeline_panel.load(None, None, preview=True)
            self._draw_path()

    def edit(self, index, value):
        q = list(self.q)
        q[index] = value
        self.set_joints(q)

    def set_joints(self, values):
        if not self.kin:
            raise WeldError("ERR_JOINT_VECTOR", "请先选择机器人组件")
        q = joint_vector(self.kin, values)
        self.clear_demo()
        self.q = tuple(float(np.clip(x, j.lower, j.upper)) for j, x in zip(self.kin.active, q))
        links = self._links()
        self._update(links, links["tool_flange"] @ self.info.tool_frame)
        return self.q

    def pose(self, frame):
        if self.solved and self.timeline_panel.timeline.solved is self.solved:
            self.q = frame.joints_deg
            self._update(frame.link_matrices, frame.tcp_matrix)

    def _update(self, links, tcp):
        self.tcp = tcp
        for name, actor in self.actors.items():
            actor.user_matrix = links[name]
        if self.marker:
            self.marker.SetPosition(*tcp[:3, 3])
        self.panel.refresh()
        self.v.renderer.ResetCameraClippingRange()
        self.v.render()

    def request(self, mode):
        self.w.guard(lambda: self.generate(mode))

    def generate(self, mode):
        if not self.kin:
            raise WeldError("ERR_PROGRAM", "请先选择机器人组件")
        self.timeline_panel.timeline.pause()
        self.solved = generate_demo(self.kin, self.info, self.base, self.q, mode)
        self._draw_path()
        self.v.fit_motion()
        self.timeline_panel.load(self.solved.program, self.solved, preview=True)
        title = "IK 示教" if mode == "ik" else "关节"
        self.w.log(f"{title}演示轨迹    /    {len(self.solved.frames)} 帧    ·    "
                   f"{self.solved.duration_s:.2f} s    /    蓝线为 TCP 路径，红点为当前 TCP。未做碰撞检测。")
        self.w.tabs.setCurrentWidget(self.w.log_box)
        return self.solved
