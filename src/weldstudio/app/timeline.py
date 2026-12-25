from bisect import bisect_right
from time import monotonic

from PySide6.QtCore import QObject, QTimer, Qt, Signal, QSignalBlocker
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QSlider, QVBoxLayout, QWidget

from weldstudio.trajectory.playback import evaluate_timeline
from .properties import button, label

PHASE = {"home": "Home", "transition": "Transition", "approach": "Approach",
         "weld": "Weld", "retract": "Retract", "park": "Park"}
COLORS = {"home": "#52657e", "transition": "#7652bc", "approach": "#1275ac",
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
        self.frame = evaluate_timeline(self.solved, seconds)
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
            if self.loop:
                t %= self.solved.duration_s
            else:
                self.pause()
        self.seek(t)

    def pause(self):
        self.timer.stop()
        self.playing.emit(False)

    def stop(self):
        self.pause()
        self.seek(0.)

    def step(self):
        self.pause()
        if self.solved:
            frames = self.solved.frames
            i = bisect_right(frames, self.frame.t_s, key=lambda f: f.t_s)
            self.seek(frames[min(i, len(frames)-1)].t_s)


class PhaseStrip(QWidget):
    """Index of phases. The separate time ruler below is linear in seconds."""
    def __init__(self, timeline):
        super().__init__()
        self.timeline = timeline
        self.setFixedHeight(25)
        self.program = None
        self.setCursor(Qt.PointingHandCursor)

    def paintEvent(self, event):
        if not self.program:
            return
        painter = QPainter(self)
        segments = self.program.segments
        frame = self.timeline.frame
        for i, seg in enumerate(segments):
            x, right = i*self.width()//len(segments), (i+1)*self.width()//len(segments)
            width = right-x-2
            active = frame is not None and frame.segment_index == i
            painter.fillRect(x, 0, width, 24, QColor(COLORS[seg.phase]).lighter(105 if active else 100))
            painter.setPen(Qt.white)
            if width > 78:
                painter.drawText(x, 0, width, 22, Qt.AlignCenter, f"{i+1:02}   {PHASE[seg.phase]}")
            if active:
                painter.fillRect(x, 21, width, 3, QColor("#ffcc5e"))
        painter.end()

    def mousePressEvent(self, event):
        if self.timeline.solved:
            count = len(self.program.segments)
            i = max(0, min(count-1, int(event.position().x()*count/self.width())))
            self.timeline.pause()
            self.timeline.seek(next(f.t_s for f in self.timeline.solved.frames if f.segment_index == i))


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
        layout.addLayout(row)
        layout.addWidget(self.strip)
        layout.addWidget(self.slider)
        t.posed.connect(self.update_frame)
        t.playing.connect(lambda playing: self.play.setText("播放中" if playing else "播放"))
        self.load(None, None)

    def load(self, program, solved, *, preview=False):
        self.preview = preview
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
            self.timeline.seek(value/self.slider.maximum()*solved.duration_s)

    def update_frame(self, frame):
        duration = self.timeline.solved.duration_s
        state = "演示 · 未做碰撞检测" if self.preview else frame.status
        carrier = getattr(self.timeline.solved, "carrier", None)
        if carrier and carrier.pos.kind == "linear_track":
            state += f"    ·    龙门 {frame.positioner_joints[carrier.pos.id][0]:+.2f} mm"
        self.clock.setText(f"  {frame.t_s:06.2f} / {duration:.2f} s     {PHASE[frame.phase]}   ·   {state}")
        joints = self.timeline.solved.kin.active
        self.joints.setText("    ".join(f"J{i} {v:+6.1f}{' mm' if joints[i-1].kind == 'prismatic' else '°'}"
                                        for i, v in enumerate(frame.joints_deg or (), 1))
                            or "无有效关节解")
        with QSignalBlocker(self.slider):
            self.slider.setValue(round(frame.t_s/duration*self.slider.maximum()))
        self.strip.update()
