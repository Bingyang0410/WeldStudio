"""Local virtual jog. Only explicit recording changes program intent."""
from copy import deepcopy
import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSignalBlocker, QThreadPool, Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDockWidget, QGridLayout, QLabel, QListWidget,
                               QPushButton, QSlider, QVBoxLayout, QWidget)
from weldstudio.robot.jog import joint_jog, jog_checked, limit_margin, record_pose, singularity_index
from weldstudio.robot.kinematics import link_transforms


class _Result(QObject):
    done = Signal(object)


class _Check(QRunnable):
    def __init__(self, inputs, options):
        super().__init__()
        self.inputs, self.options = inputs, options
        self.signals = _Result()

    def run(self):
        try:
            result = jog_checked(*self.inputs, **self.options)
        except Exception as exc:
            result = exc
        self.signals.done.emit(result)


class TeachPendant(QDockWidget):
    def __init__(self, window):
        super().__init__("虚拟示教器", window)
        self.w = window
        self.setObjectName("teachPendant")
        self.busy = False
        self.revision = 0
        self.current_joints = ()
        self.kin = None
        self.checked = False
        self.points = []
        self.visibilityChanged.connect(self.on_visibility)

    def on_visibility(self, visible):
        if visible and not self.busy:
            if self.kin is not self.w.station.kin:
                self.bind()
            if self.kin and not self.w.station.is_dual:
                self.request(goal=self.current_joints)

    def bind(self):
        self.revision += 1
        self.checked = False
        st = self.w.station
        self.kin = st.kin
        self.current_joints = tuple(st.program.home_joints if st.program else
                                    (self.kin.model.joint_zeros or (0.,)*self.kin.dof) if self.kin else ())
        body = QWidget()
        old = self.widget()
        self.setWidget(body)
        if old:
            old.deleteLater()
        layout = QVBoxLayout(body)
        self.state_label, self.pose = QLabel("待检查"), QLabel()
        self.state_label.setWordWrap(True)
        layout.addWidget(self.state_label)
        layout.addWidget(self.pose)
        self.speed = QComboBox()
        self.speed.addItems(["0.1", "1", "5"])
        self.speed.setCurrentIndex(1)
        layout.addWidget(QLabel("点动步长 · mm / °"))
        layout.addWidget(self.speed)
        grid = QGridLayout()
        layout.addLayout(grid)
        self.sliders, self.numbers = [], []
        for i, q in enumerate(self.current_joints):
            grid.addWidget(QLabel(f"J{i+1}"), i, 0)
            slider = QSlider(Qt.Horizontal)
            slider.setRange(-36000, 36000)
            slider.setValue(round(q*100))
            slider.valueChanged.connect(lambda v, axis=i: self.jog_joint(axis, v/100-self.current_joints[axis]))
            self.sliders.append(slider)
            self.numbers.append(QLabel(f"{q:.2f}"))
            grid.addWidget(slider, i, 1)
            grid.addWidget(self.numbers[-1], i, 2)
            for col, sign in enumerate((-1, 1), 3):
                btn = QPushButton("−" if sign < 0 else "+")
                btn.setFixedWidth(32)
                btn.clicked.connect(lambda _, axis=i, k=sign: self.jog_joint(axis, k*float(self.speed.currentText())))
                grid.addWidget(btn, i, col)
        self.frame = QComboBox()
        for text, key in (("世界坐标 WCS", "world"), ("工具坐标 TCP", "tool"), ("基座坐标", "base")):
            self.frame.addItem(text, key)
        layout.addWidget(self.frame)
        cart = QGridLayout()
        layout.addLayout(cart)
        for i, axis in enumerate(("X", "Y", "Z", "Rx", "Ry", "Rz")):
            for j, sign in enumerate((-1, 1)):
                btn = QPushButton(axis+(" −" if sign < 0 else " +"))
                btn.clicked.connect(lambda _, a=i, k=sign: self.jog_cartesian(a, k*float(self.speed.currentText())))
                cart.addWidget(btn, 2*(i//3)+j, i%3)
        self.home_button, self.point_button = QPushButton("记录为 Home"), QPushButton("记录为过渡点")
        self.home_button.clicked.connect(lambda: self.record_home())
        self.point_button.clicked.connect(lambda: self.record_point())
        layout.addWidget(self.home_button)
        layout.addWidget(self.point_button)
        self.list = QListWidget()
        self.points = [s.joints for s in st.program.segments if s.phase == "transition" and
                       s.joint_mode == "explicit"] if st.program else []
        for i, q in enumerate(self.points, 1):
            self.list.addItem(f"过渡点 {i}  ·  "+self.values(q))
        self.list.itemDoubleClicked.connect(lambda item: self.request(goal=self.points[self.list.row(item)]))
        layout.addWidget(self.list)
        if not self.kin or st.is_dual:
            self.state_label.setText("请加载单臂工作站")
            body.setEnabled(False)

    @staticmethod
    def values(q):
        return "  ".join(f"{v:.1f}" for v in q)

    def fail(self, reason):
        self.checked = False
        self.state_label.setText("红色 · ERR_PENDANT · "+str(reason))
        self.state_label.setStyleSheet("color:#b52d1f;background:#fff0ed;padding:10px")
        self.w.diagnostic_bar.message("示教受阻", str(reason), "已保留原位姿，请检查限位、奇异点和碰撞。", "error")
        self.reset_sliders()
        return False

    def reset_sliders(self):
        for slider, text, q in zip(self.sliders, self.numbers, self.current_joints):
            with QSignalBlocker(slider):
                slider.setValue(round(q*100))
            text.setText(f"{q:.2f}")

    def limits(self):
        return [self.w.station.limits.get(j.name, (j.lower, j.upper)) for j in self.kin.active]

    def jog_joint(self, axis, delta):
        if not self.kin or self.busy:
            self.reset_sliders()
            return False
        result = joint_jog(self.current_joints, axis, delta, self.limits())
        if not result.ok:
            return self.fail(result.diagnostics[0]["reason"])
        return self.request(goal=result.joints)

    def jog_cartesian(self, axis, delta, frame=None):
        vec = [0.]*6
        vec[axis] = delta
        return self.request(frame=frame or self.frame.currentData(), xyz=vec[:3], rpy=vec[3:])

    def request(self, *, record=None, **options):
        st = self.w.station
        if self.busy:
            return False
        if (not self.kin or st.kin is not self.kin or st.is_dual or st.busy or st.timer.isActive()
                or self.w.correction or self.w.agent_workspace.worker):
            return self.fail("需要空闲单臂工作站，请先结束回放、工单或临时纠偏")
        self.busy = True
        self.revision += 1
        self.pending = (self.revision, deepcopy(self.w.project), deepcopy(st.axes), deepcopy(st.limits), record)
        _, project, axes, limits, _ = self.pending
        self.active_job = job = _Check((project, self.kin, self.current_joints, axes, limits), options)
        job.signals.done.connect(self.finish, Qt.QueuedConnection)
        self.widget().setEnabled(False)
        self.state_label.setText("检查沿途碰撞、限位与奇异点…")
        QThreadPool.globalInstance().start(job)
        return True

    def finish(self, result):
        self.active_job = None
        self.busy = False
        st = self.w.station
        revision, project, axes, limits, record = self.pending
        if revision != self.revision:
            return
        self.widget().setEnabled(True)
        if (self.w.project != project or st.axes != axes or st.limits != limits or st.busy or
                st.timer.isActive() or self.w.correction or self.w.agent_workspace.worker or st.kin is not self.kin):
            return self.fail("工作站已变化，请重新示教")
        if isinstance(result, Exception):
            return self.fail(result)
        if not result.ok:
            return self.fail(result.diagnostics[0]["reason"])
        self.current_joints = q = result.joints
        self.reset_sliders()
        margin, ratio = min(limit_margin(q, self.limits())), singularity_index(q, self.kin)
        tone, color, lamp = (("error", "#b52d1f", "红色") if margin < .05 else
                             ("warning", "#945605", "黄色") if margin <= .2 else ("clear", "#087755", "绿色"))
        self.checked = True
        self.state_label.setText(f"{lamp} · 最小余量 {margin:.1%} · 可操作度 {ratio:.4f}")
        self.state_label.setStyleSheet(f"color:{color};background:#eef3f9;padding:10px;font-weight:bold")
        if record:
            try:
                p = record_pose(project, self.kin.model.id, q, record[0])
            except ValueError as exc:
                return self.fail(exc)
            self.w.project.programs = p.programs
            self.w.invalidate()
            self.w.modified()
            self.w.refresh_tree()
            st.clear()
            if record[0] == "point":
                self.points.append(q)
                self.list.addItem(record[1]+" · "+self.values(q))
        base = np.reshape(self.kin.model.base_matrix, (4, 4))
        carrier = st.view.carriers[self.kin.model.id]
        if carrier:
            base = carrier.delta(axes) @ base
        links = {k: base @ m for k, m in link_transforms(self.kin, q).items()}
        tcp = links["tool_flange"] @ np.reshape(project.cell.tcp_matrix, (4, 4))
        st.view.update(links, tcp, axes, (), None)
        self.pose.setText("TCP  ·  "+self.values(tcp[:3, 3])+" mm")
        self.w.diagnostic_bar.message("虚拟示教", self.state_label.text(),
                                      "已记录，请重新执行 F8" if record else "仅预览，工程未改动", tone)

    def record_home(self):
        return self.request(record=("home", "Home"), goal=self.current_joints)

    def record_point(self, name=None):
        return self.request(record=("point", name or f"过渡点 {len(self.points)+1}"), goal=self.current_joints)

    def pendant_state(self):
        return dict(joints=self.current_joints, pose=self.pose.text(), status=self.state_label.text(),
                    checked=self.checked and not self.busy)
