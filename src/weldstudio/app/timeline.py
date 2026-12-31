from bisect import bisect_right
from time import monotonic

from PySide6.QtCore import QObject, QTimer, Qt, Signal, QSignalBlocker
from PySide6.QtGui import QColor, QPainter, QLinearGradient
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QSlider, QVBoxLayout, QWidget

from weldstudio.trajectory.dual_plan import DualSolvedTrajectory, evaluate_dual_timeline
from weldstudio.trajectory.playback import evaluate_timeline
from .properties import button, label

PHASE = {"sync_wait": "同步等待", "home": "原点", "transition": "空移", "approach": "趋近",
         "weld": "焊接", "retract": "退枪", "park": "归位"}
COLORS = {"sync_wait": "#ffc36a", "home": "#52657e", "transition": "#7652bc", "approach": "#1275ac",
          "weld": "#00816c", "retract": "#bb600e", "park": "#52657e"}


class TimelineController(QObject):
    posed = Signal(object)
    playing = Signal(bool)

    def __init__(self, parent):
        super().__init__(parent)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.tick)
        self.loop = False
        self.load(None)

    def load(self, solved):
        self.pause()
        self.solved = solved
        self.frame = None
        if solved is not None:
            self.seek(0.)

    def seek(self, seconds):
        if self.solved is None:
            return
        evaluate = evaluate_dual_timeline if isinstance(self.solved, DualSolvedTrajectory) else evaluate_timeline
        self.frame = evaluate(self.solved, seconds)
        self.origin = monotonic()-self.frame.t_s
        self.posed.emit(self.frame)

    def play(self):
        if not self.solved:
            return
        if self.frame.t_s >= self.solved.duration_s:
            self.seek(0.)
        self.origin = monotonic()-self.frame.t_s
        self.timer.start()
        self.playing.emit(True)

    def tick(self):
        if not self.timer.isActive():
            return
        t = monotonic()-self.origin
        if t >= self.solved.duration_s:
            if self.loop and self.solved.duration_s:
                t %= self.solved.duration_s
            else:
                self.pause()
        if isinstance(self.solved, DualSolvedTrajectory) and self.solved.conflicts:
            # A wall-clock timer almost never coincides with a verified contact.
            # Display exact sampled poses on unsafe runs, without resetting elapsed time.
            origin = self.origin
            self.seek(self.sample_time(t))
            self.origin = origin
        else:
            self.seek(t)

    def sample_time(self, seconds):
        if not isinstance(self.solved, DualSolvedTrajectory) or not self.solved.conflicts:
            return seconds
        times = self.solved.sample_times_s
        i = bisect_right(times, seconds)
        return min(times[max(0, i-1):i+1], key=lambda x: abs(x-seconds))

    def pause(self):
        self.timer.stop()
        self.playing.emit(False)

    def stop(self):
        self.pause()
        self.seek(0.)

    def step(self):
        self.pause()
        if self.solved:
            if isinstance(self.solved, DualSolvedTrajectory):
                times = self.solved.sample_times_s
                self.seek(times[min(bisect_right(times, self.frame.t_s), len(times)-1)])
                return
            frames = self.solved.frames
            i = bisect_right(frames, self.frame.t_s, key=lambda f: f.t_s)
            self.seek(frames[min(i, len(frames)-1)].t_s)


class PhaseStrip(QWidget):
    """Time-proportional phase bar aligned 1:1 with the linear time slider below."""
    _PAD = 7  # Half of the 14 px slider handle so strip x matches the slider thumb center.

    def __init__(self, timeline):
        super().__init__()
        self.timeline = timeline
        self.setFixedHeight(25)
        self.program = None
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)

    def segment_spans(self):
        """Return [(index, seg, start_s, end_s, x0, x1)] in exact timeline coordinates."""
        if not self.program:
            return []
        segments = self.program.segments
        solved = self.timeline.solved
        pad = self._PAD
        usable = max(1, self.width() - 2 * pad)
        if solved is None or isinstance(solved, DualSolvedTrajectory) or not getattr(solved, "duration_s", 0.):
            count = max(1, len(segments))
            return [
                (i, seg, 0., 0., pad + i * usable // count, pad + (i + 1) * usable // count)
                for i, seg in enumerate(segments)
            ]
        duration = max(.001, float(solved.duration_s))
        end_by_seg = {}
        for f in solved.frames:
            end_by_seg[f.segment_index] = float(f.t_s)
        spans = []
        prev_t = 0.
        for i, seg in enumerate(segments):
            start_s = prev_t
            end_s = max(start_s, end_by_seg.get(i, start_s))
            prev_t = end_s
            x0 = pad + round(start_s / duration * usable)
            x1 = pad + round(end_s / duration * usable)
            spans.append((i, seg, start_s, end_s, x0, x1))
        return spans

    def _x_for_time(self, t_s: float) -> int:
        solved = self.timeline.solved
        pad = self._PAD
        usable = max(1, self.width() - 2 * pad)
        duration = max(.001, float(solved.duration_s)) if solved else 1.
        ratio = max(0., min(1., float(t_s) / duration))
        return pad + round(ratio * usable)

    def _time_for_x(self, px: float) -> float:
        solved = self.timeline.solved
        if not solved or not solved.duration_s:
            return 0.
        pad = self._PAD
        usable = max(1, self.width() - 2 * pad)
        ratio = max(0., min(1., (float(px) - pad) / usable))
        return ratio * float(solved.duration_s)

    def paint_dual(self, solved):
        painter = QPainter(self)
        width = self.width()-64
        scale = width/max(.001, solved.duration_s)
        for slot, arm in enumerate(solved.arm_trajectories.values(), 1):
            y = (slot-1)*25
            painter.fillRect(0, y, 62, 23, QColor("#1763b8" if slot == 1 else "#0b8272"))
            painter.setPen(Qt.white)
            painter.drawText(0, y, 62, 23, Qt.AlignCenter, f"Arm-{slot}")
            painter.fillRect(64, y, width, 23, QColor("#e1e9f1"))
            ends = {f.segment_index: f.t_s for f in arm.frames}
            x = 64
            for i, seg in enumerate(arm.program.segments):
                end = 64+round(ends[i]*scale)
                painter.fillRect(x, y, max(0, end-x-1), 23, QColor(COLORS[seg.phase]))
                painter.setPen(QColor("#653900") if seg.phase == "sync_wait" else Qt.white)
                if end-x > painter.fontMetrics().horizontalAdvance(PHASE[seg.phase])+10:
                    painter.drawText(x, y, end-x, 23, Qt.AlignCenter, PHASE[seg.phase])
                x = end
        for x in {round(c.t_s*scale) for c in solved.conflicts}:
            for y in (19, 44):
                painter.fillRect(62+x, y, 5, 4, QColor("#ff324e"))
        x = 64+round(self.timeline.frame.t_s*scale)
        painter.fillRect(x-2, 0, 4, 48, QColor("#0a213b"))
        painter.fillRect(x-1, 0, 2, 48, QColor("#ffffff"))
        painter.end()

    def paintEvent(self, event):
        if isinstance(self.timeline.solved, DualSolvedTrajectory):
            self.paint_dual(self.timeline.solved)
            return
        if not self.program:
            return
        painter = QPainter(self)
        solved = self.timeline.solved
        frame = self.timeline.frame
        pad = self._PAD
        usable = max(1, self.width() - 2 * pad)
        painter.fillRect(pad, 0, usable, 24, QColor("#e1e9f1"))
        spans = self.segment_spans()
        fm = painter.fontMetrics()
        for i, seg, start_s, end_s, x0, x1 in spans:
            raw_w = x1 - x0
            # Keep short segments visibly color-coded at their exact start position without shifting later segments.
            draw_w = max(2, raw_w - 1) if raw_w > 0 else (3 if i == 0 else 0)
            if draw_w <= 0:
                continue
            active = frame is not None and frame.segment_index == i
            color = QColor(COLORS[seg.phase]).lighter(110 if active else 100)
            if getattr(seg, "positioner_motion", None):
                color = QLinearGradient(x0, 0, x0+draw_w, 0)
                color.setColorAt(0., QColor("#007e86"))
                color.setColorAt(1., QColor("#5f38be"))
            painter.fillRect(x0, 0, draw_w, 24, color)
            if active:
                painter.fillRect(x0, 21, draw_w, 3, QColor("#ffcc5e"))
            painter.setPen(Qt.white)
            dur = end_s - start_s
            candidates = (
                f"{i+1:02} {PHASE[seg.phase]} ({dur:.1f}s)",
                f"{i+1:02} {PHASE[seg.phase]}",
                PHASE[seg.phase],
            ) if solved and dur > 0 else (f"{i+1:02} {PHASE[seg.phase]}", PHASE[seg.phase])
            for text in candidates:
                if raw_w > fm.horizontalAdvance(text) + 10:
                    painter.drawText(x0, 0, raw_w, 22, Qt.AlignCenter, text)
                    break
        if solved is not None and solved.duration_s > 0:
            for f in solved.frames:
                if f.status not in ("CLEAR", "OK"):
                    cx = self._x_for_time(f.t_s)
                    painter.fillRect(cx - 2, 20, 4, 4, QColor("#ff324e"))
            if frame is not None:
                px = self._x_for_time(frame.t_s)
                painter.fillRect(px - 2, 0, 4, 24, QColor("#0a213b"))
                painter.fillRect(px - 1, 0, 2, 24, QColor("#ffffff"))
        painter.end()

    def mouseMoveEvent(self, event):
        solved = self.timeline.solved
        if isinstance(solved, DualSolvedTrajectory):
            x = max(0., min(1., (event.position().x() - 64) / max(1, self.width() - 64)))
            self.setToolTip(f"联合时刻 {x * solved.duration_s:.2f} / {solved.duration_s:.2f} s")
            return
        if solved is None or not self.program or solved.duration_s <= 0:
            self.setToolTip("")
            return
        t = self._time_for_x(event.position().x())
        for i, seg, start_s, end_s, _, _ in self.segment_spans():
            if start_s <= t < end_s or (start_s < t == end_s == solved.duration_s):
                self.setToolTip(
                    f"{i+1:02} {PHASE[seg.phase]}  ·  {start_s:.2f} s ～ {end_s:.2f} s"
                    f"（本段时长 {end_s - start_s:.2f} s / 总时长 {solved.duration_s:.2f} s）"
                )
                return

    def mousePressEvent(self, event):
        if self.timeline.solved:
            if isinstance(self.timeline.solved, DualSolvedTrajectory):
                self.timeline.pause()
                x = (event.position().x()-64)/max(1, self.width()-64)
                self.timeline.seek(self.timeline.sample_time(x*self.timeline.solved.duration_s))
                return
            self.timeline.pause()
            self.timeline.seek(self._time_for_x(event.position().x()))


class TimelinePanel(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.timeline = t = TimelineController(self)
        self.strip = PhaseStrip(t)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 100000)
        self.slider.setStyleSheet("""
            QSlider::groove:horizontal {height:5px; background:#dbe6f1; border-radius:2px;}
            QSlider::sub-page:horizontal {background:#1472d6; border-radius:2px;}
            QSlider::handle:horizontal {background:#1157ac; width:14px; margin:-5px 0; border-radius:7px;}
        """)
        self.slider.sliderPressed.connect(t.pause)
        self.slider.valueChanged.connect(self.scrub)
        self.play = button("播放", t.play, "primary", "play")
        self.pause = button("暂停", t.pause)
        self.stop = button("停止", t.stop)
        self.step = button("单步", t.step)
        self.loop = QCheckBox("循环")
        self.loop.toggled.connect(lambda x: setattr(t, "loop", x))
        self.clock = label("等待规划", "label")
        self.joints = label("—")
        self.joints.setStyleSheet("font: bold 13px Consolas; color:#284b6d;")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 7, 14, 2)
        layout.setSpacing(3)
        row = QHBoxLayout()
        for widget in (self.play, self.pause, self.stop, self.step, self.loop, self.clock):
            row.addWidget(widget)
        row.addStretch()
        row.addWidget(self.joints)
        self.controls = row
        layout.addLayout(row)
        layout.addWidget(self.strip)
        layout.addWidget(self.slider)
        t.posed.connect(self.update_frame)
        t.playing.connect(lambda playing: self.play.setText("播放中" if playing else "播放"))
        self.load(None, None)

    def set_compact(self, compact):
        # Keep the same controller, phase strip and clock, including current playback time.
        for i, widget in enumerate((self.clock, self.joints)):
            if compact:
                self.layout().insertWidget(i+1, widget)
            else:
                self.controls.insertWidget(5 if not i else self.controls.count(), widget)
            widget.setWordWrap(compact)
            widget.show()

    def load(self, program, solved, *, preview=False):
        self.preview = preview
        self.strip.setFixedHeight(49 if isinstance(solved, DualSolvedTrajectory) else 25)
        self.strip.setToolTip("")
        self.strip.program = program
        self.timeline.load(solved)
        self.strip.update()
        for control in (self.play, self.stop, self.pause, self.step, self.slider):
            control.setEnabled(solved is not None)
        if not solved:
            self.joints.setText("—")
            self.clock.setText("请在右侧生成演示轨迹" if preview else "等待规划")
            self.slider.setValue(0)

    def scrub(self, value):
        solved = self.timeline.solved
        if solved:
            seconds = value/self.slider.maximum()*solved.duration_s
            self.timeline.seek(self.timeline.sample_time(seconds))

    def update_frame(self, frame):
        duration = self.timeline.solved.duration_s
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(frame.t_s/max(duration, .001)*self.slider.maximum()))
        self.strip.update()
        solved = self.timeline.solved
        if isinstance(solved, DualSolvedTrajectory):
            metric = "双臂提效" if solved.status == "CLEAR" else "未通过 · 试算倍率"
            self.clock.setText(f"  {frame.t_s:06.2f} / {duration:.2f} s    {metric} {solved.speedup_ratio:.2f}×"
                               f"（对比单臂 {solved.single_arm_reference_s:.1f} s）")
            labels = []
            for i, (rid, f) in enumerate(frame.arm_frames.items(), 1):
                carrier = solved.arm_trajectories[rid].carrier
                rail = f"  {frame.positioner_joints[carrier.pos.id][0]:+.1f} mm" if carrier else ""
                labels.append(f"Arm-{i}  {PHASE[f.phase]}{rail}")
            self.joints.setText("     /     ".join(labels))
            return
        state = "演示 · 未做碰撞检测" if self.preview else frame.status
        carrier = getattr(self.timeline.solved, "carrier", None)
        if carrier and carrier.pos.kind == "linear_track":
            label = "地轨" if carrier.pos.id in ("zhongke_floor_rail", "boom_rail_track") else "龙门"
            state += f"    ·    E1 {label} {frame.positioner_joints[carrier.pos.id][0]:+.2f} mm"
        if not self.preview:
            for key in {key for seg in solved.program.segments for key in seg.positioner_targets}:
                values = frame.positioner_joints[key]
                state += "    ·    变位机 " + " / ".join(f"A{i} {q:+.2f}°" for i, q in enumerate(values, 1))
        self.clock.setText(f"  {frame.t_s:06.2f} / {duration:.2f} s     {PHASE[frame.phase]}   ·   {state}")
        joints = self.timeline.solved.kin.active
        self.joints.setText("    ".join(f"J{i} {v:+6.1f}{' mm' if joints[i-1].kind == 'prismatic' else '°'}"
                                        for i, v in enumerate(frame.joints_deg or (), 1))
                            or "无有效关节解")
