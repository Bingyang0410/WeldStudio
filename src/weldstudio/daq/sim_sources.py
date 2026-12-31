"""Deterministic offline sources. A caller may inject a monotonic test clock."""
from array import array
from math import exp, sin, cos, pi
from random import Random
from struct import Struct
from time import monotonic_ns

from .align import NS, arc_length_mm
from .chunk_codec import encode_rgb8_zlib, encode_thermal_u16_zlib
from .contracts import FrameRecord, HealthSnapshot, SourceConfig


MB = 1_000_000
DEFAULT_CONFIGS = (
    SourceConfig("molten_pool", "video", 30., 16*MB, 10., 32*MB, "zlib_rgb8"),
    SourceConfig("thermal", "thermal_field", 8.5, 16*MB, 30., 20*MB, "zlib_u16_temp", (.05, -50.)),
    SourceConfig("sensors", "telemetry", 1000., 4*MB, 60., 5*MB, "raw_binary"),
)
CHANNELS = ("current_a", "voltage_v", "speed_mm_s", "wire_m_min", "gas_l_min",
            "torch_temp_c", "ambient_c", "power_w", "wire_current_a", "arc_flag")
_ROW = Struct("<10d")


class _Source:
    shape = None

    def __init__(self, *, seed=0, clock=monotonic_ns, wall_clock=None, shape=None):
        self.seed, self.clock, self.wall_clock = seed, clock, wall_clock
        if shape is not None:
            if len(shape) != 2 or not all(type(v) is int and 0 < v <= 4096 for v in shape):
                raise ValueError("仿真分辨率须为 (高, 宽)")
            self.shape = tuple(shape)+((3,) if self.source_id == "molten_pool" else ())
        self.state = "idle"
        self.configure(next(c for c in DEFAULT_CONFIGS if c.source_id == self.source_id))

    def configure(self, cfg):
        if self.state == "running" or cfg.source_id != self.source_id or cfg.simulated is not True:
            raise ValueError("仿真源配置无效或正在运行")
        self.cfg = cfg

    def start(self, anchor):
        if self.state == "running":
            raise RuntimeError("源已启动")
        self.anchor = anchor
        self.started = self.clock()
        self.origin = anchor.arc_on_mono_ns if anchor.arc_on_mono_ns is not None else self.started
        self.cursor = 0
        self.random = Random(self.seed)
        self.state = "running"

    def skip_to_now(self):
        """Resume at the next live sample, without synthesizing the stopped interval."""
        self.cursor = max(self.cursor, int((self.clock()-self.started)*self.cfg.rate_hz/NS))

    def poll(self):
        if self.state != "running":
            return ()
        due = int((self.clock()-self.started)*self.cfg.rate_hz/NS)+1-self.cursor
        if due <= 0:
            return ()
        # Bound both the size of a single telemetry batch and producer catch-up work.
        n = min(due, 256) if self.source_id == "sensors" else 1
        stamp = self.origin+round(self.cursor*NS/self.cfg.rate_hz)
        payload = self._payload(self.cursor, n)
        self.cursor += n
        return (FrameRecord(self.source_id, stamp, self.wall_clock() if self.wall_clock else None,
                            arc_length_mm(self.anchor, stamp, start_ns=self.origin),
                            "arc_anchor" if self.anchor.arc_on_mono_ns is not None else "mono_rel",
                            self.cfg.encoding, payload),)

    def health(self):
        return HealthSnapshot(self.source_id, self.state, 0, 0, 0, 0., None, self.clock())

    def stop(self):
        self.state = "stopped"
        return self.health()


class SimulatedMoltenPoolSource(_Source):
    source_id = "molten_pool"
    shape = (1080, 1920, 3)

    def start(self, anchor):
        # Pre-render a short periodic animation before the simulation clock starts.
        # Cache only compressed RGB frames, bounded independently of resolution.
        if self.state == "running":
            raise RuntimeError("源已启动")
        self.random = Random(self.seed)
        self.frames = []
        used = 0
        for i in range(12):
            payload = self._render(i)
            used += len(payload)
            if used > 2*MB:
                self.frames.clear()
                break
            self.frames.append(payload)
        super().start(anchor)

    def _payload(self, index, n):
        return self.frames[index % len(self.frames)] if self.frames else self._render(index)

    def _render(self, index):
        h, w, _ = self.shape
        # Rasterise the bright core and trailing pool using bounded scanlines.
        phase = index*pi/6
        cx, cy = .52+.015*sin(phase), .5+.018*cos(phase)
        dx, dy = max(1, w//160), max(1, h//90)
        xs = [((x/w-cx)/.21)**2 for x in range(0, w, dx)]
        raw = bytearray()
        for y in range(0, h, dy):
            yy = ((y/h-cy)/.16)**2
            row = bytearray()
            for xx in xs:
                heat = exp(-xx-yy)
                base = self.random.randrange(10, 16)
                row.extend(bytes((min(255, base+int(400*heat)), min(255, base+int(300*heat)),
                                  base+int(220*heat**3)))*dx)
            raw.extend(row[:3*w]*min(dy, h-y))
        for _ in range(max(1, h*w//24000)):
            p = self.random.randrange(h*w)*3
            raw[p:p+3] = b"\xff\xcd\x55"
        return encode_rgb8_zlib(memoryview(raw).cast("B", shape=self.shape))


class SimulatedThermalSource(_Source):
    source_id = "thermal"
    shape = (512, 640)

    def _payload(self, index, n):
        h, w = self.shape
        cx = .5+.02*sin(index*.25)
        # Separable, vertically symmetric Gaussians for core and heat affected zone.
        xs = [((x+.5)/w-cx)**2 for x in range(w)]
        factors = [(exp(-80*x), exp(-12*x)) for x in xs]
        raw = array("d", [0.])*(w*h)
        for y in range((h+1)//2):
            yy = ((y+.5)/h-.5)**2
            high, low = 1350.*exp(-80*yy), 350.*exp(-12*yy)
            row = array("d", (25.+high*a+low*b for a, b in factors))
            raw[y*w:(y+1)*w] = raw[(h-y-1)*w:(h-y)*w] = row
        return encode_thermal_u16_zlib(memoryview(raw).cast("B").cast("d", shape=self.shape),
                                       *self.cfg.scale_offset)


class SimulatedTelemetrySource(_Source):
    source_id = "sensors"

    def __init__(self, process=None, pass_spec=None, *, noise=.01, spikes=None,
                 arc_on_sample=0, arc_off_sample=None, **options):
        super().__init__(**options)
        self.process, self.pass_spec = process, pass_spec
        self.noise = noise
        # Absolute replacement at {sample_index: {channel_index: value}}.
        self.spikes = spikes or {}
        self.arc_on_sample, self.arc_off_sample = arc_on_sample, arc_off_sample

    def start(self, anchor):
        passes = getattr(self.process, "passes", ())
        spec = self.pass_spec or (passes[anchor.pass_index] if passes else None)

        def effective(name, default):
            override = getattr(spec, name, None)
            return float(override if override is not None else getattr(self.process, name, default))

        self.targets = (effective("current_a", 160.), effective("voltage_v", 22.),
                        effective("speed_mm_s", anchor.nominal_speed_mm_s),
                        effective("wire_m_min", 6.), effective("gas_l_min", 15.))
        super().start(anchor)

    def _payload(self, index, n):
        data = bytearray()
        for i in range(index, index+n):
            active = i >= self.arc_on_sample and (self.arc_off_sample is None or i < self.arc_off_sample)
            row = [x*(1+self.random.uniform(-self.noise, self.noise)) if active else 0.
                   for x in self.targets]
            row.extend((25.+min(i/self.cfg.rate_hz, 60.)*2, 23., row[0]*row[1], .98*row[0], float(active)))
            for channel, value in self.spikes.get(i, {}).items():
                row[channel] = value
            data.extend(_ROW.pack(*row))
        return bytes(data)


def simulated_sources(*, clock=monotonic_ns):
    return (SimulatedMoltenPoolSource(clock=clock), SimulatedThermalSource(clock=clock),
            SimulatedTelemetrySource(clock=clock))
