"""Interactive sensor simulation. The source project stays in nominal coordinates."""
from copy import deepcopy
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSignalBlocker, QThreadPool, Qt, Signal
from PySide6.QtWidgets import (
    QWidget, QTabWidget, QComboBox, QDialog, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QVBoxLayout,
)

from weldstudio.cad.importer import Geometry
from weldstudio.correction import (
    load_offsets_csv, load_point_cloud, manual_correction, plan_touch_points, sample_cad_point_cloud, save_offsets_csv,
    simulate_touch_probe, solve_icp_correction, solve_touch_correction,
)
from weldstudio.correction.common import parameters
from weldstudio.core.models import WeldError
from weldstudio.sensing.probe_plan import bound_plan, plan_weld_probe
from weldstudio.sensing import sensing_block, import_measurements, run_sensing_loop
from .properties import button, label, number


class _Result(QObject):
    done = Signal(object)


class _Simulation(QRunnable):
    def __init__(self, mode, part, geometry, offset, noise, outliers, cloud=None):
        super().__init__()
        self.mode, self.part, self.offset = mode, deepcopy(part), offset
        self.geometry = Geometry(geometry.mesh.copy(), geometry.face_ids.copy())
        self.noise, self.outliers = noise, outliers
        self.cloud = cloud
        self.signals = _Result()

    def run(self):
        p, g = self.part, self.geometry
        try:
            if self.mode == "touch":
                plan = plan_touch_points(p, g)
                measured = simulate_touch_probe(p, g, self.offset, plan, noise_mm=self.noise)
                detail = solve_touch_correction(plan, measured, mode="rigid")
            elif self.mode == "icp_file":
                detail = solve_icp_correction(p, g, self.cloud)
            else:
                cloud = sample_cad_point_cloud(p, g, true_offset_matrix=self.offset,
                                               noise_mm=self.noise, outlier_ratio=self.outliers)
                detail = solve_icp_correction(p, g, cloud)
        except Exception as exc:
            detail = exc
        self.signals.done.emit(detail)


class CorrectionDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.w = window
        self.offsets = {}
        self.cloud = self.cloud_path = None
        self.sensing_plan = None
        self.revision = 0
        self.preview_result = self.detail = None
        self.setWindowTitle("传感纠偏  ·  离线工作站")
        self.setMinimumWidth(560)
        outer = QVBoxLayout(self)
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs)
        base, panel = QWidget(), QWidget()
        self.tabs.addTab(base, "传感纠偏")
        self.tabs.addTab(panel, "寻位闭环")
        layout = QVBoxLayout(base)
        sensing_layout = QVBoxLayout(panel)
        self.seam = QComboBox()
        for weld in window.project.welds:
            if weld.enabled and weld.part_id:
                self.seam.addItem(weld.name, weld.id)
        sensing_layout.addWidget(label("焊缝 · 测量坐标采用世界系 mm", "title"))
        sensing_layout.addWidget(self.seam)
        self.sense_mode = QComboBox()
        self.sense_mode.addItem("自动 (6-DOF 刚体 / 退化时平移)", "auto")
        self.sense_mode.addItem("贴台面平面约束 (仅 XY + 偏航角，防沉台穿透)", "planar")
        self.sense_mode.addItem("仅三维平移 (XYZ)", "translation")
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("求解约束"))
        mode_row.addWidget(self.sense_mode, 1)
        sensing_layout.addLayout(mode_row)
        layout.setSpacing(12)
        layout.addWidget(label("传感纠偏", "title"))
        form = QGridLayout()
        self.mode, self.target, self.part = QComboBox(), QComboBox(), QComboBox()
        for text, mode in (("手动偏置", "manual"), ("触测寻位仿真", "touch"), ("ICP 点云配准仿真", "icp")):
            self.mode.addItem(text, mode)
        self.mode.addItem("ICP 外部点云文件 (.ply/.pcd/.xyz)", "icp_file")
        self.target.addItem("全局工件与焊缝", "*")
        for weld in window.project.welds:
            self.target.addItem(weld.name, weld.name)
        for part in window.project.parts:
            self.part.addItem(part.name, part.id)
        form.addWidget(QLabel("纠偏方式"), 0, 0)
        form.addWidget(self.mode, 0, 1)
        form.addWidget(QLabel("应用范围"), 0, 2)
        form.addWidget(self.target, 0, 3)
        form.addWidget(QLabel("测量工件"), 1, 0)
        form.addWidget(self.part, 1, 1, 1, 3)
        layout.addLayout(form)
        self.caption = label("", "label")
        layout.addWidget(self.caption)
        files = QHBoxLayout()
        self.cloud_button = button("选择点云文件…", lambda: window.guard(self.choose_cloud))
        self.cloud_unit = QComboBox()
        self.cloud_unit.addItems(["mm", "m"])
        self.cloud_unit.currentTextChanged.connect(self.change_unit)
        self.unit_label = label("文件单位")
        self.cloud_info = label("请选择点云文件")
        self.cloud_info.setWordWrap(True)
        self.cloud_info.setTextFormat(Qt.PlainText)
        self.cloud_info.setStyleSheet("background:#e6f1ff;color:#105593;padding:10px;border-radius:5px;")
        files.addWidget(self.cloud_button, 1)
        files.addWidget(self.unit_label)
        files.addWidget(self.cloud_unit)
        layout.addLayout(files)
        layout.addWidget(self.cloud_info)
        grid = QGridLayout()
        self.inputs = []
        for i, axis in enumerate(("X", "Y", "Z", "Rx", "Ry", "Rz")):
            value = number(0, -1e6, 1e6, " mm" if i < 3 else " °", 5)
            self.inputs.append(value)
            grid.addWidget(QLabel("Δ"+axis), i//3, 2*(i % 3))
            grid.addWidget(value, i//3, 2*(i % 3)+1)
            value.valueChanged.connect(self.invalidate)
        self.noise = number(0., 0., 100., " mm", 3)
        self.outliers = number(0., 0., 100., " %")
        grid.addWidget(QLabel("测量噪声"), 2, 0, 1, 2)
        grid.addWidget(self.noise, 2, 2, 1, 1)
        grid.addWidget(QLabel("离群点"), 2, 3, 1, 2)
        grid.addWidget(self.outliers, 2, 5)
        layout.addLayout(grid)
        actions = QHBoxLayout()
        self.read = button("导入偏置 CSV", lambda: window.guard(self.read_csv))
        self.write = button("导出偏置 CSV", lambda: window.guard(self.write_csv))
        self.preview_button = button("求解与预览", lambda: window.guard(self.preview), "primary")
        for b in (self.read, self.write, self.preview_button):
            actions.addWidget(b)
        layout.addLayout(actions)
        sensing = QHBoxLayout()
        self.sensing_button = button("生成焊缝寻位序列", lambda: window.guard(self.plan_sensing))
        self.laser_button = button("生成激光标定点", lambda: window.guard(self.plan_laser))
        sensing.addWidget(self.sensing_button)
        sensing.addWidget(self.laser_button)
        sensing_layout.addLayout(sensing)
        self.sense_info = label("生成计划后导入测量点，或使用模拟触测验证拟合。")
        self.sense_info.setWordWrap(True)
        self.sense_info.setTextFormat(Qt.PlainText)
        self.sense_info.setStyleSheet("background:#e5f2ff;color:#12466b;padding:14px")
        sensing_layout.addWidget(self.sense_info)
        sensing_layout.addWidget(button("导入测量 CSV / XYZ / PLY…", lambda: window.guard(self.read_sensing)))
        sensing_layout.addWidget(button("模拟触测 · 8 mm / 2°", lambda: window.guard(lambda: self.solve_sensing())))
        self.apply_sense = button("应用并重规划", lambda: window.guard(self.apply_sensing), "primary")
        sensing_layout.addWidget(self.apply_sense)
        self.apply_sense.setEnabled(False)
        sensing_layout.addWidget(label("红色为目标点，绿色为安全点。低命中或退化时请返回手动偏置。"))
        sensing_layout.addStretch()
        self.seam.currentIndexChanged.connect(self.clear_sensing)
        self.finished.connect(lambda: window.viewport.show_probe(None))
        self.sense_result = None
        self.matrix = QLabel()
        self.matrix.setTextFormat(Qt.PlainText)
        self.matrix.setMinimumHeight(130)
        self.matrix.setStyleSheet("background:#142f47;color:#b7f3ec;font:15px Consolas;padding:12px")
        layout.addWidget(self.matrix)
        self.metrics = QLabel()
        self.metrics.setWordWrap(True)
        layout.addWidget(self.metrics)
        layout.addWidget(label("偏置在世界系左乘。共用工件的焊缝一起移动，夹具不动。仅本次仿真有效。"))
        footer = QHBoxLayout()
        self.apply_button = button("应用纠偏并重算规划", lambda: window.guard(self.apply), "primary")
        footer.addWidget(button("清除纠偏", lambda: window.guard(self.clear)))
        footer.addStretch()
        footer.addWidget(button("关闭", self.reject))
        footer.addWidget(self.apply_button)
        layout.addLayout(footer)
        self.mode.currentIndexChanged.connect(self.change_mode)
        self.target.currentIndexChanged.connect(self.select_target)
        self.part.currentIndexChanged.connect(self.invalidate)
        self.noise.valueChanged.connect(self.invalidate)
        self.outliers.valueChanged.connect(self.invalidate)
        self.busy = False
        self.change_mode()

    def invalidate(self):
        self.revision += 1
        self.preview_result = self.detail = None
        self.apply_button.setEnabled(False)
        self.matrix.setText("—")
        self.metrics.setText("请先预览世界系 4 × 4 偏移矩阵")

    def change_mode(self):
        mode = self.mode.currentData()
        manual = mode == "manual"
        external = mode == "icp_file"
        for widget in (self.cloud_button, self.cloud_info, self.unit_label, self.cloud_unit):
            widget.setVisible(external)
        self.caption.setText("手动偏置  ·  世界系" if manual else "仿真真值  ·  仅生成测量数据，求解器从标称位姿开始")
        if external:
            self.caption.setText("实测点云  /  世界坐标系    ·    由标称位姿开始配准")
        self.read.setEnabled(manual)
        self.write.setEnabled(manual)
        self.part.setEnabled(not manual)
        self.noise.setEnabled(not manual and not external)
        self.outliers.setEnabled(mode == "icp")
        self.noise.setValue(.15 if mode == "icp" else 0.)
        self.outliers.setValue(10. if mode == "icp" else 0.)
        for box in self.inputs:
            box.setEnabled(not external)
            box.setValue(0)
        self.select_target()

    def choose_cloud(self):
        path = QFileDialog.getOpenFileName(self, "载入外部点云", "", "点云 (*.ply *.pcd *.xyz)")[0]
        if path:
            self.load_cloud_file(path, self.cloud_unit.currentText())

    def clear_sensing(self):
        self.sense_result = self.sensing_plan = None
        self.apply_sense.setEnabled(False)
        self.w.viewport.show_probe(None)

    def sense_target(self):
        weld = next((w for w in self.w.project.welds if w.id == self.seam.currentData()), None)
        if not weld or not weld.part_id or weld.needs_recompute:
            raise WeldError("ERR_SENSE", "先选择有效的工件焊缝")
        part = next(p for p in self.w.project.parts if p.id == weld.part_id)
        return weld, part, self.w.geometry[part.id]

    def plan_sensing(self, mode="contact"):
        self.clear_sensing()
        weld, part, geo = self.sense_target()
        plan = plan_weld_probe(weld, mode=mode, count=32, part=part, geometry=geo)
        self.sensing_plan = plan
        self.sense_source = deepcopy(self.w.project)
        self.w.viewport.show_probe(plan)
        self.sense_info.setText(f"{weld.name}  ·  {'激光标定' if mode == 'laser' else '触测'}  "
                                f"{len(plan.contact_points)} 点  /  退距 {plan.backoff_mm:g} mm"
                                "  ·  待测量及全检")
        return plan

    def plan_laser(self):
        return self.plan_sensing("laser")

    def read_sensing(self):
        path = QFileDialog.getOpenFileName(self, "导入测量", "", "测量 (*.csv *.ply *.xyz *.pcd)")[0]
        if path:
            self.solve_sensing(path)

    def solve_sensing(self, path=None):
        if self.busy:
            return
        weld, part, geo = self.sense_target()
        plan = self.sensing_plan or self.plan_sensing()
        if self.sense_source != self.w.project:
            raise WeldError("ERR_SENSE", "工程已变化，请重新制定触测计划")
        self.sense_result = None
        self.apply_sense.setEnabled(False)
        self.sense_info.setText("正在导入测量并拟合…")
        self.busy = True
        self.tabs.setEnabled(False)
        self.active_probe = job = _ProbeJob(deepcopy(self.w.project), deepcopy(weld), deepcopy(part),
                        Geometry(geo.mesh.copy(), geo.face_ids.copy()), plan, path,
                        self.sense_mode.currentData())
        job.signals.done.connect(self.sensing_finished, Qt.QueuedConnection)
        QThreadPool.globalInstance().start(job)

    def sensing_finished(self, outcome):
        self.active_probe = None
        self.busy = False
        self.tabs.setEnabled(True)
        if isinstance(outcome, Exception) or self.w.project != self.sense_source:
            self.sense_info.setText(f"寻位未闭环 · {outcome if isinstance(outcome, Exception) else '工程已变化'}")
            return
        self.sense_result = outcome
        d = outcome.detail
        existing = bound_plan(self.sense_target()[0])
        targets = existing or self.sensing_plan
        origin = "保留原程序" if existing else "采用测量计划"
        max_rank = 3 if d.mode in ("planar", "translation") else 6
        mode_note = " · 平面贴台约束" if d.mode == "planar" else ""
        self.sense_info.setText(f"拟合 {len(outcome.measurements)} 点  ·  {origin} {len(targets.contact_points)} 个寻位目标，待全检{mode_note}\n"
                                f"RMS  {d.rms_mm:.4f} mm    最大残差 {d.max_residual_mm:.4f} mm\n"
                                f"命中率 {d.hit_count/len(outcome.measurements):.1%}    "
                                f"置信度 {d.result.confidence:.1%}    约束秩 {d.rank}/{max_rank}")
        self.apply_sense.setEnabled(True)

    def apply_sensing(self):
        weld, _, _ = self.sense_target()
        if (not self.sense_result or self.w.project != self.sense_source or self.w.station.busy
                or self.w.station.timer.isActive() or self.w.teach_pendant.busy
                or self.w.agent_workspace.worker or not self.w.station.kin or self.w.station.is_dual):
            raise WeldError("ERR_SENSE", "请先在空闲单臂工作站完成当前工程的测量求解")
        if weld.name == "*" or sum(w.name == weld.name for w in self.w.project.welds) != 1:
            raise WeldError("ERR_SENSE", "目标焊缝名称须唯一，且不能为 *")
        # Metrology observations and controller searches may differ. Never
        # replace an explicitly configured sequence with the fit cloud.
        original = weld.sensing
        if not bound_plan(weld):
            weld.sensing = sensing_block(self.sensing_plan)
        old = self.w.correction, self.w.correction_weld_ids
        try:
            self.w.apply_sensor_correction(self.sense_result.correction, target=weld.name)
        except Exception:
            weld.sensing = original
            self.w.correction, self.w.correction_weld_ids = old
            raise
        if original != weld.sensing:
            self.w.modified()
        self.w.diagnostic_bar.message("寻位未闭环", "偏移已应用，正在全程复验", "仅全检通过后允许导出")
        self.accept()

    def change_unit(self, unit):
        self.invalidate()
        if self.cloud_path:
            self.w.guard(lambda: self.load_cloud_file(self.cloud_path, unit))

    def load_cloud_file(self, path, unit="mm"):
        self.mode.setCurrentIndex(self.mode.findData("icp_file"))
        self.invalidate()
        self.cloud = self.cloud_path = None
        self.cloud_info.setText("请选择有效的点云文件")
        cloud = load_point_cloud(path, unit=unit)
        with QSignalBlocker(self.cloud_unit):
            self.cloud_unit.setCurrentText(unit)
        self.cloud_path = Path(path)
        self.cloud = cloud
        size = " × ".join(f"{value:.2f}" for value in np.ptp(cloud, axis=0))
        self.cloud_info.setText(f"{self.cloud_path.name}    ·    {len(cloud):,} 个有效点\n"
                                f"包围盒 XYZ    {size} mm")
        self.cloud_info.setToolTip(str(path))
        return cloud

    def select_target(self):
        self.invalidate()
        target = self.target.currentData()
        if self.mode.currentData() == "manual":
            for box, v in zip(self.inputs, parameters(self.offsets.get(target, manual_correction()))):
                box.setValue(v)
        elif target != "*":
            weld = next(w for w in self.w.project.welds if w.name == target)
            if weld.part_id:
                self.part.setCurrentIndex(self.part.findData(weld.part_id))

    def current_offset(self):
        target = self.target.currentData()
        confidence = self.offsets[target].confidence if target in self.offsets else 1.
        return manual_correction(*(b.value() for b in self.inputs), confidence=confidence)

    def read_csv(self):
        path = QFileDialog.getOpenFileName(self, "导入偏置 CSV", "", "CSV (*.csv)")[0]
        if path:
            offsets = load_offsets_csv(path)
            if any(self.target.findData(k) < 0 for k in offsets):
                raise WeldError("ERR_REFERENCE", "偏置表包含未知焊缝名")
            self.offsets = offsets
            self.target.setCurrentIndex(self.target.findData(next(iter(offsets))))
            self.select_target()
            self.metrics.setText(f"已载入 {len(offsets)} 行，选择应用范围预览对应偏置，每次应用一行。")

    def write_csv(self):
        path = QFileDialog.getSaveFileName(self, "导出偏置 CSV", "offsets.csv", "CSV (*.csv)")[0]
        if path:
            self.offsets[self.target.currentData()] = self.current_offset()
            save_offsets_csv(self.offsets, path)
            self.metrics.setText(f"已导出 {len(self.offsets)} 行偏置")

    def preview(self):
        if self.busy:
            return
        self.invalidate()
        mode = self.mode.currentData()
        if mode == "icp_file" and self.cloud is None:
            raise WeldError("ERR_ICP", "请先选择点云文件")
        offset = self.current_offset()
        if mode == "manual":
            self.offsets[self.target.currentData()] = offset
            self.show_result(offset)
            return
        pid = self.part.currentData()
        if not pid:
            raise WeldError("ERR_CORRECTION", "请先导入测量工件")
        part = next(p for p in self.w.project.parts if p.id == pid)
        job = _Simulation(mode, part, self.w.geometry[pid], offset.offset_matrix,
                          self.noise.value(), self.outliers.value()/100, self.cloud if mode == "icp_file" else None)
        job.signals.done.connect(self.finished_preview, Qt.QueuedConnection)
        self.job_revision = self.revision
        self.busy = True
        self.setEnabled(False)
        self.metrics.setText("正在配准实测点云…" if mode == "icp_file" else "正在生成测量并拟合偏移…")
        QThreadPool.globalInstance().start(job)

    def finished_preview(self, detail):
        self.busy = False
        self.setEnabled(True)
        if self.job_revision != self.revision:
            return
        if isinstance(detail, Exception):
            self.metrics.setText(str(detail))
            return
        self.detail = detail
        if not detail.converged:
            self.metrics.setText("求解未收敛，请核对工件与测量条件。")
            return
        self.show_result(detail.result)

    def show_result(self, correction):
        self.preview_result = correction
        m = np.reshape(correction.offset_matrix, (4, 4))
        self.matrix.setText("\n".join("  ".join(f"{x:10.5f}" for x in row) for row in m))
        rms = f"{self.detail.rms_mm:.5f} mm" if self.detail else "手动输入，无测量残差"
        self.metrics.setText(f"{correction.method.upper()}    ·    RMS  {rms}    ·    置信度  {correction.confidence:.1%}")
        if self.mode.currentData() == "icp_file":
            self.metrics.setText(self.metrics.text()+f"    ·    内点率  {self.detail.inlier_ratio:.1%}")
        self.apply_button.setEnabled(correction.confidence > 0)

    def apply(self):
        if self.preview_result is not None:
            if self.detail:
                source = self.cloud_path.name if self.mode.currentData() == "icp_file" else "传感器仿真"
                self.w.log(source+"    "+self.metrics.text())
            self.w.apply_sensor_correction(self.preview_result, target=self.target.currentData())
            if self.mode.currentData() == "icp_file":
                self.w.modified()
            self.accept()

    def clear(self):
        self.w.clear_sensor_correction()
        self.accept()


class _ProbeJob(QRunnable):
    def __init__(self, project, weld, part, geometry, plan, path, correction_mode="auto"):
        super().__init__()
        self.inputs = project, weld, part, geometry
        self.plan, self.path, self.correction_mode = plan, path, correction_mode
        self.signals = _Result()

    def run(self):
        try:
            options = (dict(cloud=import_measurements(self.path)) if self.path else
                       dict(true_offset_matrix=manual_correction(8, 0, 0, 0, 0, 2).offset_matrix, noise_mm=.1))
            outcome = run_sensing_loop(*self.inputs, plan=self.plan, correction_mode=self.correction_mode, **options)
        except Exception as exc:
            outcome = exc
        self.signals.done.emit(outcome)
