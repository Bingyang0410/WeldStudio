"""Pull-driven offline acquisition and individual review. Workers never touch widgets."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from functools import partial
from time import monotonic_ns, perf_counter, perf_counter_ns

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFrame, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QProgressBar, QPushButton, QScrollArea, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from weldstudio.core.models import PassSpec
from weldstudio.core.project_io import verify_project_daq_links
from weldstudio.daq.align import compute_wps_snapshot_sha256
from weldstudio.daq.closed_loop import (analyze_run, close_run, confirm_and_apply_suggestion,
                                        defer_suggestion, refresh_review, reject_suggestion, snapshot_matches)
from weldstudio.daq.contracts import DAQ_SIMULATION_DISCLAIMER, SegmentAnchor
from weldstudio.daq.dashboard import disk_state, health_color, pull_live, replay_frame, split_hint
from weldstudio.daq.pipeline import IngestPipeline
from weldstudio.daq.sim_sources import DEFAULT_CONFIGS, SimulatedTelemetrySource
from weldstudio.daq.store import RunStore
from weldstudio.trajectory.program import process_for


_SOURCES = {"molten_pool": "熔池相机", "thermal": "热成像", "sensors": "电弧传感器"}
_COLORS = {"green": "#078363", "yellow": "#ad6403", "red": "#c52e44", "gray": "#71869b"}
_STATES = {"proposed": "待确认", "confirmed": "复验中", "applied": "已应用", "blocked": "已拦截",
           "stale": "已过期", "deferred": "已延后", "rejected": "已拒绝"}
_STYLE = """
QWidget#daq {background:#eef3f8;}
QFrame#card {background:white; border:1px solid #d8e3ee; border-radius:9px;}
QLabel {color:#213a55; font:14px 'Microsoft YaHei UI'; background:transparent;}
QLabel#title {font-size:22px; font-weight:700; color:#102d49;}
QLabel#heading {font-size:16px; font-weight:650; color:#163d60;}
QLabel#minor {color:#4b6681; font-size:13px;}
QLabel#safe {background:#d9f2ed; color:#075d53; padding:9px 16px; border-radius:5px; font-weight:600;}
QPushButton {min-height:20px; padding:6px 11px; background:white; border-radius:5px; border:1px solid #c5d5e6;}
QPushButton:hover {background:#e5f0ff; color:#165eba;}
QPushButton#primary {background:#1563c4; color:white; font-weight:600; border:none;}
QPushButton:disabled, QPushButton#primary:disabled {background:#f1f4f8; color:#8191a4;}
QPushButton#danger:enabled {color:#b32c3b;}
QTableWidget {font-size:13px; gridline-color:#e4edf5; background:white; border:none;}
QHeaderView::section {background:#edf4fa; color:#335374; font-weight:600; padding:7px; border:0;}
QComboBox {padding:6px; min-height:19px; border:1px solid #ceddec; background:white; border-radius:5px;}
"""


def _label(text, name=""):
    widget = QLabel(text)
    widget.setTextFormat(Qt.PlainText)
    widget.setObjectName(name)
    return widget


def _button(text, fn, kind=""):
    b = QPushButton(text)
    b.setObjectName(kind)
    b.clicked.connect(lambda checked=False: fn())
    return b


def _layout(parent, horizontal=True, margin=0):
    box = QHBoxLayout(parent) if horizontal else QVBoxLayout(parent)
    box.setContentsMargins(margin, margin, margin, margin)
    box.setSpacing(10)
    return box


def _card(layout, *, horizontal=False, stretch=0):
    box = QFrame()
    box.setObjectName("card")
    layout.addWidget(box, stretch)
    return _layout(box, horizontal, 14)


class _Image(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(204)
        self.image = QImage()

    def display(self, data):
        if "rgb8_hex" in data:
            h, w, _ = data["shape"]
            raw = bytes.fromhex(data["rgb8_hex"])
            self.image = QImage(raw, w, h, w*3, QImage.Format_RGB888).copy()
        else:
            self.image = QImage()
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0d192b"))
        if self.image.isNull():
            painter.setPen(QColor("#afc7e1"))
            painter.drawText(self.rect(), Qt.AlignCenter, "等待图像")
        else:
            painter.setRenderHint(QPainter.SmoothPixmapTransform)
            size = self.image.size().scaled(self.size(), Qt.KeepAspectRatio)
            painter.drawImage(QRectF((self.width()-size.width())/2, (self.height()-size.height())/2,
                                     size.width(), size.height()), self.image)
        painter.end()


class EnvelopePlot(QWidget):
    """One column per second. Blue bars retain single-sample peaks, green band marks arc-on."""
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(204)
        self.channel = 0
        self.rows = ()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor("#f5f9fd"))
        if not self.rows:
            p.drawText(self.rect(), Qt.AlignCenter, "等待电弧信号")
            p.end()
            return
        values = [row[3][self.channel] for row in self.rows]
        low = min(v[0] for v in values)
        high = max(v[1] for v in values)
        pad = max((high-low)*.18, .1)
        low, high = low-pad, high+pad
        top, bottom, left = 23., self.height()-32., 65.
        first = self.rows[0][0]
        span = (self.rows[-1][0]-first)/1e9+1
        width = (self.width()-left-16)/span

        def y(v):
            return top+(bottom-top)*(high-v)/(high-low)

        for i in range(5):
            v = low+i*(high-low)/4
            p.setPen(QColor("#dce7f3"))
            p.drawLine(QPointF(left, y(v)), QPointF(self.width()-10, y(v)))
            p.setPen(QColor("#465f7b"))
            p.drawText(QRectF(0, y(v)-10, left-8, 20), Qt.AlignRight | Qt.AlignVCenter, f"{v:.1f}")
        path = QPainterPath()
        for i, (row, (a, b, mean)) in enumerate(zip(self.rows, values)):
            sec = (row[0]-first)/1e9
            x = left+width*(sec+.5)
            if row[2]:
                p.fillRect(QRectF(x-width/2, 4, width, 8), QColor("#21ae89"))
            p.setPen(QPen(QColor("#83bafb"), min(10., width*.5), Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(x, y(a)), QPointF(x, y(b)))
            p.setPen(QColor("#416581"))
            if i % max(1, (len(values)+6)//7) == 0:
                p.drawText(QRectF(x-30, bottom+6, 60, 22), Qt.AlignCenter, f"{sec:g} s")
            if i and row[0]-self.rows[i-1][0] <= 10**9:
                path.lineTo(x, y(mean))
            else:
                path.moveTo(x, y(mean))
            p.setBrush(QColor("#155fc3"))
            p.drawEllipse(QPointF(x, y(mean)), 3., 3.)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor("#155fc3"), 2.5))
        p.drawPath(path)
        p.end()


class DaqPanel(QScrollArea):
    changed = Signal(bool)
    exit_requested = Signal()

    def __init__(self, project, *, store=None, guard=None, configs=DEFAULT_CONFIGS, parent=None):
        super().__init__(parent)
        self.setWindowTitle("WeldStudio · 过程数采 (DAQ)")
        self.setWidgetResizable(True)
        self.setStyleSheet(_STYLE)
        self.project = project
        self.store = store if store is not None else RunStore()
        self.pipeline = IngestPipeline(self.store, guard=guard)
        # On Windows Python 3.12, monotonic_ns can tick at 15.625 ms. Two
        # ticks look shorter than 1/30 s even when the Qt period is 40 ms.
        # Refine only the feed throttle, preserving the acquisition timebase.
        origin = monotonic_ns()-perf_counter_ns()
        self.pipeline.feed.clock = lambda: origin+perf_counter_ns()
        self.configs = configs
        self.worker = self.job = self.pending_frame = None
        self.feed_id = self.result = self.frame = None
        self.live = False
        self._fps = None
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self.tick)
        body = QWidget()
        body.setObjectName("daq")
        body.setMinimumWidth(1300)
        self.setWidget(body)
        layout = _layout(body, False, 18)
        header = _layout(None)
        header.addWidget(_label("过程数采  /  DAQ", "title"))
        self.badge = _label("离线仿真 · simulated=True     "+DAQ_SIMULATION_DISCLAIMER, "safe")
        header.addWidget(self.badge)
        header.addStretch()
        self.back = _button("返回工作台", self.close)
        header.addWidget(self.back)
        layout.addLayout(header)
        controls = _card(layout, horizontal=True)
        controls.addWidget(_label("焊缝 / 道次", "heading"))
        self.target = QComboBox()
        controls.addWidget(self.target, 3)
        self.scenario = QComboBox()
        self.scenario.addItems(["正常波动", "偏差演示 · 电流 +6% / 电压 −4% / 焊速 +4%"])
        controls.addWidget(self.scenario, 3)
        self.start_button = _button("启动仿真采集", self.start, "primary")
        self.stop_button = _button("停止并封存", self.stop)
        controls.addWidget(self.start_button)
        controls.addWidget(self.stop_button)
        self.runs = QComboBox()
        self.runs.setMinimumWidth(290)
        self.runs.currentIndexChanged.connect(self.history)
        controls.addWidget(self.runs, 2)
        self.analyze_button = _button("离线分析", lambda: self.review(analyze_run), "primary")
        controls.addWidget(self.analyze_button)
        self.status = _label("", "heading")
        layout.addWidget(self.status)
        visuals = _layout(None)
        layout.addLayout(visuals, 3)
        self.lights, self.graphics, self.readings, self.details = {}, {}, {}, {}
        self.channel = QComboBox()
        self.channel.addItems(["电流  A", "电压  V"])
        self.channel.currentIndexChanged.connect(self.switch_channel)
        for j, (sid, name) in enumerate(_SOURCES.items()):
            tile = _card(visuals, stretch=5 if j == 2 else 4)
            row = _layout(None)
            row.addWidget(_label(f"0{j+1}    {name}", "heading"))
            row.addStretch()
            if j == 2:
                row.addWidget(self.channel)
            self.lights[sid] = _label("●  等待")
            row.addWidget(self.lights[sid])
            tile.addLayout(row)
            self.graphics[sid] = EnvelopePlot() if j == 2 else _Image()
            tile.addWidget(self.graphics[sid], 1)
            self.readings[sid] = _label("等待采集")
            self.details[sid] = _label("—", "minor")
            tile.addWidget(self.readings[sid])
            tile.addWidget(self.details[sid])
        disk = _card(layout, horizontal=True)
        self.disk_label = _label("磁盘守卫", "heading")
        self.quota = QProgressBar()
        self.quota.setTextVisible(False)
        self.quota.setFixedHeight(12)
        self.free = _label("")
        self.resume_button = _button("确认恢复采集", self.resume)
        self.delete_check = QCheckBox("选中当前记录")
        self.delete_button = _button("删除此 Run", self.delete_run, "danger")
        self.delete_check.toggled.connect(self.controls)
        for widget in (self.disk_label, self.quota, self.free, self.resume_button,
                       self.delete_check, self.delete_button):
            disk.addWidget(widget, 1 if widget is self.quota else 0)
        review = _card(layout, stretch=2)
        cap = _layout(None)
        self.review_heading = _label("单条工艺复核", "heading")
        cap.addWidget(self.review_heading)
        self.stats = _label("停止并封存后，选择一条历史记录进行离线分析。", "minor")
        cap.addWidget(self.stats, 1)
        self.close_run_button = _button("结束复核", lambda: self.review(close_run))
        cap.addWidget(self.close_run_button)
        review.addLayout(cap)
        self.table = QTableWidget(0, 6)
        self.columns = ["参数路径", "计划值 → 建议值", "偏差依据", "采集证据 · 字节区间", "状态", "单条操作"]
        self.table.setHorizontalHeaderLabels(self.columns)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(61)
        self.table.setMinimumHeight(226)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for col, width in enumerate((182, 209, 0, 202, 140, 310)):
            if width:
                self.table.setColumnWidth(col, width)
            else:
                self.table.horizontalHeader().setSectionResizeMode(col, QHeaderView.Stretch)
        review.addWidget(self.table, 1)
        self.notice = _label("仅处理离线仿真记录。", "minor")
        self.notice.setWordWrap(True)
        review.addWidget(self.notice)
        self.refresh()

    @property
    def run_id(self):
        return self.runs.currentData()

    @property
    def busy(self):
        return self.job is not None

    def refresh(self):
        if self.worker is None:
            self.worker = ThreadPoolExecutor(1, thread_name_prefix="daq-panel")
        self._targets()
        self._load_runs()
        self._guard(self.pipeline.guard.check())
        self.controls()
        self.timer.start()

    def _targets(self):
        selected = self.target.currentData()
        self.target.clear()
        for w in self.project.welds:
            if not w.enabled:
                continue
            if self.project.active_setup_id and not any(
                    s.id == self.project.active_setup_id and w.id in s.weld_ids for s in self.project.setups):
                continue
            proc = process_for(self.project, w)
            for i in range(max(1, len(proc.passes))):
                self.target.addItem(f"{w.name}  ·  第 {i+1} 道  /  {proc.name}", (w.id, i))
        for i in range(self.target.count()):
            if self.target.itemData(i) == selected:
                self.target.setCurrentIndex(i)
                break

    def _load_runs(self, selected=None):
        with QSignalBlocker(self.runs):
            self.runs.clear()
            if self.project.project_id:
                for m in self.store.find_runs(project_id=self.project.project_id):
                    self.runs.addItem(m.run_id, m.run_id)
            if selected:
                self.runs.setCurrentIndex(self.runs.findData(selected))
        self.history()

    def _notify(self, text, color="#225b8d"):
        self.notice.setText(text)
        self.notice.setStyleSheet(f"color:{color}; background:#eff5fb; padding:9px; font-weight:600;")

    def _guard(self, status):
        color = "#cf3f4f" if status.stopped else "#e0941c" if status.warning else "#18a786"
        self.resume_button.setEnabled(status.stopped and not self.busy)
        if getattr(self, "_last_status", None) == status:
            return
        self._last_status = status
        self.quota.setValue(min(100, round(status.disk_used_pct)))
        self.quota.setStyleSheet("QProgressBar {background:#dbe7f1; border:0; border-radius:5px;}"
                                 "QProgressBar::chunk {background:"+color+"; border-radius:5px;}")
        self.disk_label.setText(f"磁盘守卫  ·  {disk_state(status)}    {status.disk_used_pct:.2f}%")
        self.disk_label.setStyleSheet(f"color:{color}")
        self.free.setText(f"可用 {status.free_bytes/1e9:.1f} GB   /   配额 {self.pipeline.guard.quota_bytes/1e9:g} GB"
                          +("   "+status.reason if status.reason else ""))

    def controls(self):
        idle = not self.busy and not self.live
        self.start_button.setEnabled(idle and bool(self.target.count()) and not self.pipeline.guard.stopped)
        self.stop_button.setEnabled(self.live and not self.busy)
        for widget in (self.target, self.scenario, self.runs, self.delete_check):
            widget.setEnabled(idle)
        self.delete_button.setEnabled(bool(idle and self.run_id and self.delete_check.isChecked()))
        self.analyze_button.setEnabled(bool(idle and self.run_id and self.result and
                                            self.result.manifest.run_state in ("COLLECTED", "ANALYZED")
                                            and "STALE" not in self.result.manifest.flags))
        self.close_run_button.setEnabled(bool(idle and self.result and self.result.manifest.run_state == "PROPOSED"
                                              and not any(s.state in ("proposed", "confirmed")
                                                          for s in self.result.suggestions)))
        self.table.setEnabled(idle)
        self.back.setEnabled(not self.busy)

    def _submit(self, fn, done, message):
        if self.busy:
            return
        self.job = self.worker.submit(fn)
        self.done = done
        self._notify(message)
        self.controls()

    def _finish(self):
        job, self.job = self.job, None
        try:
            self.done(job.result())
        except Exception as exc:
            if not self.pipeline.run_id and self.run_id:
                self._show_review()
            if isinstance(exc, ValueError) and getattr(exc, "code", None) == "ERR_DAQ_STALE":
                self.changed.emit(False)
            self._notify(str(exc), "#b53443")
        self.controls()

    def start(self):
        if self.busy or self.live or not self.target.currentData():
            return
        wid, index = self.target.currentData()
        w = next(w for w in self.project.welds if w.id == wid)
        proc = deepcopy(process_for(self.project, w))
        spec = proc.passes[index] if proc.passes else PassSpec("单道")
        speed = spec.speed_mm_s or proc.speed_mm_s
        setup = self.project.active_setup_id
        anchor = SegmentAnchor(self.project.ensure_project_id(), setup or "default", wid, index,
                               w.length, speed, monotonic_ns(), setup is None)
        self.plan = (spec.current_a if spec.current_a is not None else proc.current_a,
                     spec.voltage_v if spec.voltage_v is not None else proc.voltage_v, speed)
        if self.scenario.currentIndex():
            spec = replace(spec, current_a=(spec.current_a if spec.current_a is not None else proc.current_a)*1.06,
                           voltage_v=(spec.voltage_v if spec.voltage_v is not None else proc.voltage_v)*.96,
                           speed_mm_s=speed*1.04)
        self.pipeline.sources["sensors"] = SimulatedTelemetrySource(proc, spec, seed=16)
        self.changed.emit(False)
        self._submit(partial(self.pipeline.start_run, self.configs, anchor, compute_wps_snapshot_sha256(proc)),
                     self._started, "正在准备三路仿真源…")

    def _started(self, rid):
        self.feed_id = self.pipeline.feed.subscribe(rid, tuple(self.pipeline.channels))
        self.live = True
        self._counter, self._epoch, self._fps = 0, perf_counter(), None
        self._reset()
        with QSignalBlocker(self.runs):
            self.runs.insertItem(0, rid, rid)
            self.runs.setCurrentIndex(0)
        self.review_heading.setText("实时工艺对照")
        self.stats.setText("最新一秒窗口    /    蓝色竖线为极值范围，深蓝折线为均值    /    仅供观察")
        self.table.setHorizontalHeaderLabels(["工艺参数", "计划值", "窗口范围", "窗口均值", "实采偏差", "测量来源"])
        self.table.setRowCount(3)
        for row in range(3):
            self.table.setRowHeight(row, 60)
            for col in range(6):
                self.table.setItem(row, col, QTableWidgetItem("—"))
        self._notify("采集中。停止后自动封存至外置目录并挂接工程，保存工程后保留引用。")
        self.status.setText("采集中  ·  "+rid)

    def stop(self):
        if self.live and not self.busy:
            self.live = False
            self.pending_frame = None
            self._submit(self.pipeline.stop_run, self._stopped, "正在封存尾块并校验清单…")

    def _stopped(self, seal):
        self.pipeline.feed.unsubscribe(self.feed_id)
        self.feed_id = None
        self.project.attach_daq_run(seal)
        self.changed.emit(False)
        self._load_runs(seal.manifest.run_id)

    def resume(self):
        try:
            self.pipeline.resume()
            self._notify("磁盘水位已恢复，停采期间不会补造数据。")
        except RuntimeError as exc:
            self._notify(str(exc), "#b53443")
        self._guard(self.pipeline.guard.status)
        self.controls()

    def tick(self):
        if self.job is not None and self.job.done():
            self._finish()
        if not self.live:
            if (not self.busy and self.result and self.result.manifest.run_state == "PROPOSED"
                    and not snapshot_matches(self.project, self.result.manifest)):
                self._show_review()
                self.controls()
            return
        if self.pending_frame is not None and self.pending_frame.done():
            try:
                frame = self.pending_frame.result()
                if frame:
                    self._counter += 1
                    self.display(frame)
            except Exception as exc:
                self._notify(str(exc), "#b53443")
            self.pending_frame = None
        if self.pending_frame is None:
            self.pending_frame = self.worker.submit(pull_live, self.pipeline, self.feed_id, 30)
        elapsed = perf_counter()-self._epoch
        if elapsed >= 1:
            self._fps = self._counter/elapsed
            self._counter, self._epoch = 0, perf_counter()
        self._guard(self.pipeline.guard.status)

    def _reset(self):
        self.frame = self.result = None
        self.review_heading.setText("单条工艺复核")
        self.table.setRowCount(0)
        self.table.setHorizontalHeaderLabels(self.columns)
        self.delete_check.setChecked(False)
        self.stats.setText("停止并封存后，选择一条历史记录进行离线分析。")
        for sid, view in self.graphics.items():
            if sid == "sensors":
                view.rows = ()
                view.update()
            else:
                view.display({})
            self.readings[sid].setText("等待数据")
            self.lights[sid].setText("●  等待")
            self.details[sid].setText("—")

    def history(self):
        if self.busy or self.live:
            return
        self._reset()
        issues = verify_project_daq_links(self.project, self.store.base_dir)
        self.status.setText("待采集  ·  "+self.project.name)
        self._notify("请选择焊缝与道次。" if self.target.count() else "当前工程没有可采集的启用焊缝。")
        if self.run_id:
            self._show_review()
            if self.run_id not in issues:
                try:
                    self.display(replay_frame(self.store, self.run_id))
                except Exception as exc:
                    self._notify(f"回放失败  ·  {exc}", "#b53443")
        if issues:
            self._notify("   ".join(f"{k} · {v}" for k, v in issues.items()), "#b53443")
        self.controls()

    def display(self, frame):
        previous, self.frame = self.frame, frame
        for health in frame.health:
            sid = health.source_id
            data = frame.sources[sid]
            light = self.lights[sid]
            color = _COLORS[health_color(health.state)]
            if light.property("lamp") != color:
                light.setStyleSheet("font-weight:600; color:"+color)
                light.setProperty("lamp", color)
            light.setText("●  "+{"running": "运行", "idle": "历史", "degraded": "降级",
                                  "error": "异常", "stopped": "停止"}[health.state])
            source = data.get("clock_source", "—")
            detail = (f"队列 {health.flush_queue_depth}   ·   丢帧 {health.drop_count}   ·   {source}"
                      if self.live else f"历史快照   ·   {source}")
            self.details[sid].setText(detail)
            self.details[sid].setToolTip(health.last_error or "")
            if sid == "sensors":
                self.graphics[sid].rows = data.get("envelope", ())
                self.switch_channel()
                if self.live and self.graphics[sid].rows:
                    latest = self.graphics[sid].rows[-1][3]
                    for i, (name, unit) in enumerate((("焊接电流", "A"), ("电弧电压", "V"), ("焊接速度", "mm/s"))):
                        lo, hi, mean = latest[i]
                        values = (name, f"{self.plan[i]:g} {unit}", f"{lo:.2f} – {hi:.2f} {unit}",
                                  f"{mean:.2f} {unit}", f"{mean-self.plan[i]:+.2f} {unit}",
                                  f"传感器   /   CH {i+1:02}   ·   单调时钟")
                        for col, text in enumerate(values):
                            self.table.item(i, col).setText(text)
                continue
            if (self.live and previous and data.get("t_mono_ns") is not None and
                    previous.sources[sid].get("t_mono_ns") == data["t_mono_ns"]):
                continue
            self.graphics[sid].display(data)
            if "max_c" in data:
                self.readings[sid].setText(f"最小 {data['min_c']:.1f}   /   均值 {data['mean_c']:.1f}"
                                           f"   /   峰值 {data['max_c']:.1f} °C")
            elif data:
                arc = data.get("s_arc_mm")
                self.readings[sid].setText("RGB8  ·  名义弧长 "+(f"{arc:.2f} mm" if arc is not None else "未对齐"))
        if self.live:
            rate = max((d.get("drop_rate", 0.) for d in frame.sources.values()), default=0.)
            hint = split_hint(rate, self._fps)
            fps = f"{self._fps:.1f} fps" if self._fps else "刷新预热"
            self.status.setText(f"采集中   ·   {frame.run_id}    /    {fps}    /    丢帧率 {rate:.2%}     {hint}")

    def switch_channel(self):
        chart = self.graphics["sensors"]
        chart.channel = self.channel.currentIndex()
        chart.update()
        if chart.rows:
            a, b, mean = chart.rows[-1][3][chart.channel]
            self.readings["sensors"].setText(f"范围 {a:.2f} – {b:.2f}   ·   均值 {mean:.2f}   ·   绿色为起收弧区间")

    def review(self, fn, sid=None):
        if self.live or self.busy or not self.run_id:
            return
        args = () if sid is None else (sid,)
        self._submit(partial(fn, self.project, self.store, self.run_id, *args), self._reviewed,
                     "正在重规划并复验物理安全门禁…" if fn is confirm_and_apply_suggestion else "正在校验快照与采集证据…")

    def _reviewed(self, result):
        applied = bool(result.audit and result.audit[-1]["event"] == "applied")
        self.changed.emit(applied)
        if applied:
            self._targets()
        self._show_review()

    def _show_review(self):
        try:
            previous = list(self.project.daq_runs)
            self.result = refresh_review(self.project, self.store, self.run_id)
            if previous != self.project.daq_runs:
                self.changed.emit(False)
        except Exception as exc:
            self.result = None
            self._notify(str(exc), "#b53443")
            return
        a = self.result
        m = a.manifest
        dirty = self.run_id in verify_project_daq_links(self.project, self.store.base_dir)
        locked = dirty or "STALE" in m.flags or "NEEDS_REVIEW" in m.flags or m.run_state != "PROPOSED"
        w = next((w for w in self.project.welds if w.id == m.primary_key["weld_id"]), None)
        label = w.name if w else "焊缝已移除"
        flags = "   ·   ".join(m.flags)
        self.status.setText(f"历史回放    /    {label}  ·  第 {m.primary_key['pass_index']+1} 道"
                            f"    /    {m.run_state}    {flags}")
        if a.metrics:
            self.stats.setText(f"传感器 {a.metrics['samples']:,} 组   /   熔池 {a.metrics['molten_pool_frames']} 帧"
                               f"   /   热像 {a.metrics['thermal_frames']} 帧   /   置信度 {a.metrics['confidence']}")
        self.table.setRowCount(len(a.suggestions))
        for i, s in enumerate(a.suggestions):
            ref = s.evidence_refs[0]
            evidence = f"{ref.source_id} #{ref.chunk_seq:06d}"
            if ref.offset_range:
                evidence += f"\n[{ref.offset_range[0]}, {ref.offset_range[1]})"
            for col, text in enumerate((s.param_path, f"{s.current_value:.10g} → {s.proposed_value:.10g} {s.unit}",
                                        s.rationale, evidence, f"{_STATES[s.state]} · {s.state}")):
                item = QTableWidgetItem(text)
                item.setToolTip(text if col != 3 else "\n".join(map(str, s.evidence_refs)))
                if col == 4:
                    item.setForeground(QColor({"blocked": "#be293d", "applied": "#078363",
                                               "stale": "#a3620d"}.get(s.state, "#2161aa")))
                self.table.setItem(i, col, item)
            buttons = QWidget()
            row = _layout(buttons, margin=4)
            for text, fn in (("确认并复验回写", confirm_and_apply_suggestion),
                             ("拒绝", reject_suggestion), ("延后", defer_suggestion)):
                confirm = fn is confirm_and_apply_suggestion
                b = _button(text, partial(self.review, fn, s.suggestion_id), "primary" if confirm else "")
                b.setEnabled(not dirty and s.state in ("proposed", "deferred") and not (confirm and locked)
                             and not (s.state == "deferred" and fn is defer_suggestion))
                row.addWidget(b)
            self.table.setCellWidget(i, 5, buttons)
        self.table.resizeRowsToContents()
        for i in range(self.table.rowCount()):
            self.table.setRowHeight(i, max(60, self.table.rowHeight(i)))
        event = next((r for r in reversed(a.audit) if r["event"] in ("applied", "blocked")), None)
        if "NEEDS_REVIEW" in m.flags:
            error = event.get("error", "") if event else ""
            self._notify("blocked · NEEDS_REVIEW   门禁未通过，已从不可变快照自动回滚，主工程未被污染。"
                         "本次回写已冻结。 "+error, "#bc293f")
        elif event and event["event"] == "applied":
            stale = "  其余建议快照已过期，禁止豁免。" if "STALE" in m.flags else ""
            self._notify(f"applied · {event['status']}   {event['process']}   /   {event['frames']} 帧复验通过"
                         f"   /   {event['gate']}。"+stale, "#087554")
        elif "STALE" in m.flags or any(s.state == "stale" for s in a.suggestions):
            self._notify("快照已过期，禁止豁免。请重新采集。", "#ac560b")
        elif not a.metrics:
            self._notify("已封存。点击「离线分析」比较计划值、实采包络与物理温度峰值。")
        else:
            self._notify("每次仅能确认一条。通过后派生新命名工艺，其他基于原快照的建议会失效。"
                         if a.suggestions else "没有满足偏差规则的调整建议。")

    def delete_run(self):
        rid = self.run_id
        if not rid or not self.delete_check.isChecked() or self.busy or self.live:
            return
        choice = QMessageBox.question(self, "二次确认删除", f"永久删除 {rid} 的全部块、复核档案与回滚快照？",
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if choice != QMessageBox.Yes or self.run_id != rid:
            return
        try:
            self.store.delete_run(rid, confirm_run_id=rid)
        except (OSError, ValueError) as exc:
            self._notify(str(exc), "#b53443")
            return
        self.project.daq_runs = [r for r in self.project.daq_runs if r["run_ref"] != rid]
        self.changed.emit(False)
        self._load_runs()
        self._guard(self.pipeline.guard.check())

    def shutdown(self):
        self.timer.stop()
        if self.worker is None:
            return
        self.worker.shutdown(wait=True, cancel_futures=False)
        self.worker = self.pending_frame = None
        if self.busy:
            self._finish()
        if self.pipeline.run_id:
            self.live = False
            self._stopped(self.pipeline.stop_run())

    def closeEvent(self, event):
        self.shutdown()
        self.exit_requested.emit()
        event.accept()
