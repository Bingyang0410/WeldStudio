"""Independent source lanes, bounded buffering and pull-only live snapshots."""
from collections import deque
from dataclasses import replace
from threading import Condition, Event, Lock, Thread
from time import monotonic_ns
from uuid import uuid4

from .align import ClockAligner, NS, arc_length_mm
from .chunk_codec import MAX_CHUNK_BYTES, record_bytes
from .contracts import (DAQ_SIMULATION_DISCLAIMER, SPLIT_DROP_RATE_THRESHOLD, DashboardFrame,
                        HealthSnapshot, RunSeal, new_run_id, require_digest)
from .envelope import Envelope, thumbnail
from .guard import DiskGuard
from .sim_sources import DEFAULT_CONFIGS, MB, simulated_sources
from .store import RunStore


QUEUE_DEPTHS = {"molten_pool": 1, "thermal": 1, "sensors": 2}
BUFFER_LIMIT = 128*MB
DASHBOARD_BYTES = 4*MB


def validate_budget(cfgs=DEFAULT_CONFIGS):
    total = DASHBOARD_BYTES
    seen = set()
    for cfg in cfgs:
        if cfg.source_id in seen:
            raise ValueError("重复数据源")
        seen.add(cfg.source_id)
        total += cfg.ring_bytes+QUEUE_DEPTHS[cfg.source_id]*cfg.byte_seal
    if not seen or total >= BUFFER_LIMIT:
        raise ValueError("需配置至少一个源且缓冲预算必须小于 128 MB")
    return total


class _Channel:
    """Only hold the condition while exchanging references, never during file I/O."""

    def __init__(self, cfg, source, anchor, store, run_id, clock, sensor_rate):
        self.cfg, self.source, self.anchor = cfg, source, anchor
        self.store, self.run_id, self.clock = store, run_id, clock
        self.shape = getattr(source, "shape", None)
        self.sensor_rate = sensor_rate
        self.aligner = ClockAligner(anchor, max_jump_ns=max(5*NS, round(3*NS/cfg.rate_hz)))
        self.telemetry = cfg.kind == "telemetry"
        self.policy = "DROP_NEWEST" if self.telemetry else "DROP_OLDEST"
        self.condition = Condition()
        self.source_lock = Lock()
        self.interrupted = False
        self.depth = QUEUE_DEPTHS[cfg.source_id]
        self.pending = deque()
        self.queue = deque()
        self.size = self.wire = self.in_flight = self.queued = self.peak = 0
        self.count = self.dropped = self.failures = 0
        self.fault = self.last_error = self.poll_error = None
        self.warning = self.paused = self.closing = False
        self.stopping = Event()
        self.started_at = None
        self.worker = Thread(target=self._write, name="daq-write-"+cfg.source_id)
        self.producer = Thread(target=self._poll, name="daq-poll-"+cfg.source_id)
        self.version = 0
        self.latest = None
        self.envelope = Envelope()
        self.windows = deque(maxlen=60)

    def _drop(self, n):
        self.dropped += n
        self.last_error = self.policy

    def _discard_oldest_block(self):
        removed, size = self.queue.popleft()
        self.queued -= size
        self._drop(len(removed))

    def _enqueue(self):
        if not self.pending:
            return
        if len(self.queue) == self.depth:
            if self.telemetry:
                return  # Preserve older samples until the writer frees a slot.
            self._discard_oldest_block()
        self.queue.append((self.pending, self.size))
        self.queued += self.size
        self.pending = deque()
        self.size = self.wire = 0
        self.started_at = None
        self.condition.notify_all()

    def _expired(self, now):
        return self.pending and now-self.started_at >= self.cfg.time_seal_s*NS

    def _align(self, frame):
        point = self.aligner.attach(frame)
        if (not self.telemetry and self.sensor_rate and point.clock_source == "arc_anchor"):
            # Nearest sample on the common simulated telemetry grid. Never snap
            # a wall-only or degraded reading, or use the grid as a pose trace.
            origin = self.anchor.arc_on_mono_ns
            sample = round((point.t_mono_ns-origin)*self.sensor_rate/NS)
            t = origin+round(sample*NS/self.sensor_rate)
            point = replace(point, s_arc_mm=arc_length_mm(self.anchor, t))
        return point

    def ingest(self, frame):
        if frame.source_id != self.cfg.source_id or frame.encoding != self.cfg.encoding:
            raise ValueError("帧来源不符")
        if self.paused or self.stopping.is_set():
            return False
        frame = self._align(frame)
        n, wire = len(frame.payload), record_bytes(frame)
        now = self.clock()
        with self.condition:
            if self.paused or self.stopping.is_set():
                return False
            units = n//80 if self.telemetry else 1
            if self.telemetry and n % 80:
                raise ValueError("传感器帧长度不是十通道样本的整数倍")
            self.count += units
            if (n > self.cfg.byte_seal or wire+1024 > MAX_CHUNK_BYTES
                    or self.telemetry and len(self.queue) >= self.depth):
                self._drop(units)
                return False
            if (self._expired(now) or self.size+n > self.cfg.byte_seal or
                    self.wire+wire+1024 > MAX_CHUNK_BYTES):
                self._enqueue()
            # The writer still owns its payload. Charge it once to the lane's
            # combined budget, without shrinking the ring while queue slots are free.
            capacity = self.cfg.ring_bytes+self.depth*self.cfg.byte_seal
            while self.size+n > self.cfg.ring_bytes or self.size+n+self.queued+self.in_flight > capacity:
                if self.telemetry or n > self.cfg.ring_bytes:
                    self._drop(units)
                    return False
                if self.queue and self.size+n <= self.cfg.ring_bytes:
                    self._discard_oldest_block()
                    continue
                if not self.pending:
                    self._drop(units)
                    return False
                removed = self.pending.popleft()
                self.size -= len(removed.payload)
                self.wire -= record_bytes(removed)
                self._drop(1)
            if not self.pending:
                self.started_at = now
            self.pending.append(frame)
            self.size += n
            self.wire += wire
            self.peak = max(self.peak, self.size+self.queued+self.in_flight)
            if self.size >= self.cfg.byte_seal:
                self._enqueue()
            if frame.clock_source in ("degraded", "wall"):
                self.last_error = "时钟降级"
            if not self.telemetry:
                self.latest = frame
                self.version += 1
        if self.telemetry:
            for t, s, flag, values in self.envelope.add(frame, self.cfg.rate_hz, self.anchor.motion):
                with self.condition:
                    if self.windows and self.windows[-1][0] == t:
                        self.windows.pop()
                    self.windows.append((t, s, flag, values))
                    self.version += 1
        return True

    def cycle(self):
        if self.paused or self.stopping.is_set():
            return
        try:
            with self.source_lock:
                if self.paused or self.stopping.is_set():
                    return
                for frame in self.source.poll():
                    self.ingest(frame)
                self.poll_error = None
        except Exception as exc:
            self.poll_error = str(exc) or type(exc).__name__
        with self.condition:
            if self._expired(self.clock()):
                self._enqueue()

    def _poll(self):
        interval = min(.05, (.01 if self.telemetry else .5/self.cfg.rate_hz), self.cfg.time_seal_s)
        while not self.stopping.is_set():
            start = monotonic_ns()
            self.cycle()
            self.stopping.wait(max(.0005, interval-(monotonic_ns()-start)/NS))

    def _write(self):
        seq = 0
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.queue or self.closing or self.paused and self.pending)
                if self.queue:
                    records, size = self.queue.popleft()
                    self.queued -= size
                elif self.pending:
                    records, size = self.pending, self.size
                    self.pending = deque()
                    self.size = self.wire = 0
                    self.started_at = None
                else:
                    return
                self.in_flight = size
            try:
                self.store.write_chunk(self.run_id, self.cfg, seq, records, shape=self.shape, anchor=self.anchor)
                seq += 1
            except Exception as exc:
                with self.condition:
                    self.fault = f"写盘失败 {exc}"
                    self.stopping.set()
                return
            finally:
                del records
                with self.condition:
                    self.in_flight = 0
                    self.condition.notify_all()

    def pause(self):
        with self.condition:
            self.paused = self.interrupted = True
            # An existing tail can drain after queued blocks, without dropping either.
            self.condition.notify_all()

    def resume(self):
        with self.source_lock, self.condition:
            if self.paused and not self.stopping.is_set():
                self.condition.wait_for(lambda: not self.pending or self.fault)
                if self.fault:
                    return
                if hasattr(self.source, "skip_to_now"):
                    self.source.skip_to_now()
                self.aligner.last = None  # Explicitly acknowledged gap, not a clock jump.
                self.paused = False

    def shutdown(self):
        self.stopping.set()
        if self.producer.is_alive():
            self.producer.join()
        if not self.closing:
            try:
                self.source.stop()
            except Exception as exc:
                self.fault = self.fault or f"停止失败 {exc}"
            with self.condition:
                self.closing = True
                self.condition.notify_all()
        self.worker.join()

    def supervise(self):
        if self.fault:
            self.shutdown()
            return
        if self.paused or self.stopping.is_set():
            return
        try:
            snapshot = self.source.health()
            if (snapshot.source_id != self.cfg.source_id or snapshot.state not in ("running", "degraded")
                    or self.poll_error):
                raise RuntimeError(self.poll_error or snapshot.last_error or "源未运行")
            if self.failures and (self.last_error or "").startswith("探活异常"):
                self.last_error = None
            self.failures = 0
            self.warning = (snapshot.state == "degraded" or self.dropped > SPLIT_DROP_RATE_THRESHOLD*self.count
                            or self.size > .8*self.cfg.ring_bytes or len(self.queue) > .8*self.depth)
        except Exception as exc:
            self.failures += 1
            self.last_error = f"探活异常 {exc}"
            if self.failures >= 3:
                self.fault = self.last_error
                self.shutdown()

    def health(self, status):
        with self.condition:
            state = ("error" if self.fault else "stopped" if self.closing or self.paused else
                     "degraded" if self.warning or self.last_error or status.warning else "running")
            return HealthSnapshot(self.cfg.source_id, state, self.size, len(self.queue), self.dropped,
                                  status.disk_used_pct, self.fault or status.reason or self.last_error, self.clock())

    def preview(self):
        with self.condition:
            version, latest = self.version, self.latest
            if self.telemetry:
                return version, {"envelope": tuple(self.windows)}
        if latest is None:
            return version, {}
        data = thumbnail(latest, self.cfg, self.shape)
        data.update(t_mono_ns=latest.t_mono_ns, clock_source=latest.clock_source, s_arc_mm=latest.s_arc_mm)
        return version, data


class IngestPipeline:
    """Set threaded=False for deterministic replay driven by poll_once/supervise_once."""

    def __init__(self, store=None, sources=None, *, guard=None, clock=monotonic_ns, threaded=True):
        self.store = store if store is not None else RunStore()
        sources = simulated_sources(clock=clock) if sources is None else sources
        self.sources = dict(sources) if isinstance(sources, dict) else {s.source_id: s for s in sources}
        self.guard = guard if guard is not None else DiskGuard(self.store.base_dir)
        self.clock, self.threaded = clock, threaded
        self.run_id = None
        self.channels = {}
        self._stop = Event()
        self._control = Lock()
        self._lifecycle = Lock()
        self.feed = DashboardFeed(self, clock=clock)

    def start_run(self, cfgs, anchor, wps_snapshot_sha256):
        cfgs = tuple(cfgs)
        validate_budget(cfgs)
        require_digest(wps_snapshot_sha256)
        with self._lifecycle:
            if self.run_id or self.guard.check().stopped:
                raise RuntimeError("已有活动 Run 或磁盘停写")
            for cfg in cfgs:
                self.sources[cfg.source_id].configure(cfg)
            run_id = new_run_id()
            self.store.open_run(run_id, anchor.primary_key(run_id), active_setup_id_null=anchor.active_setup_id_null,
                                wps_snapshot_sha256=wps_snapshot_sha256, simulated=True)
            self.run_id = run_id
            self._stop.clear()
            self.channels = {}
            rate = next((c.rate_hz for c in cfgs if c.kind == "telemetry"), None)
            try:
                for cfg in cfgs:
                    source = self.sources[cfg.source_id]
                    lane = _Channel(cfg, source, anchor, self.store, run_id, self.clock, rate)
                    source.start(anchor)
                    lane.worker.start()
                    self.channels[cfg.source_id] = lane
                if self.threaded:
                    for lane in self.channels.values():
                        lane.producer.start()
                    self._supervisor = Thread(target=self._watch, name="daq-supervisor")
                    self._supervisor.start()
            except Exception:
                self._stop.set()
                for lane in self.channels.values():
                    lane.shutdown()
                self.store.finalize(run_id, flags=("PARTIAL",))
                self.run_id = None
                raise
            return run_id

    def _watch(self):
        while not self._stop.wait(1.):
            self.supervise_once()

    def ingest(self, frame):
        if not self.run_id or self.threaded:
            raise RuntimeError("仅手动回放模式接受外部帧")
        return self.channels[frame.source_id].ingest(frame)

    def poll_once(self):
        if not self.run_id or self.threaded:
            raise RuntimeError("需手动回放模式")
        for lane in self.channels.values():
            lane.cycle()

    def supervise_once(self):
        with self._control:
            if self.run_id and not self._stop.is_set():
                if self.guard.check().stopped:
                    for lane in self.channels.values():
                        lane.pause()
                for lane in self.channels.values():
                    lane.supervise()
        return self.health()

    def resume(self):
        with self._control:
            self.guard.resume()
            for lane in self.channels.values():
                lane.resume()

    def health(self):
        return tuple(lane.health(self.guard.status) for lane in self.channels.values())

    def stop_run(self):
        with self._lifecycle:
            if not self.run_id:
                raise RuntimeError("没有活动 Run")
            self._stop.set()
            if self.threaded:
                self._supervisor.join()
            with self._control:
                for lane in self.channels.values():
                    lane.stopping.set()
                for lane in self.channels.values():
                    lane.shutdown()
                partial = any(c.fault or c.interrupted or c.dropped or c.failures or c.poll_error
                              for c in self.channels.values())
                manifest, digest = self.store.finalize(self.run_id, flags=("PARTIAL",) if partial else ())
                self.run_id = None
                return RunSeal(manifest, digest)


class DashboardFeed:
    """Latest-only polling. No disk access and no callbacks into UI code."""

    def __init__(self, pipeline, *, clock=monotonic_ns):
        self.pipeline, self.clock = pipeline, clock
        self.subscriptions = {}

    def subscribe(self, run_id, source_ids):
        ids = tuple(dict.fromkeys(source_ids))
        if not run_id or self.pipeline.run_id != run_id or not ids or not set(ids) <= self.pipeline.channels.keys():
            raise ValueError("Run 或数据源未激活")
        key = uuid4().hex
        self.subscriptions[key] = run_id, ids, None, None
        return key

    def pull(self, feed_id, max_hz=30):
        if not 0 < max_hz <= 30:
            raise ValueError("看板拉取频率应在 0–30 Hz 内")
        rid, ids, last, seen = self.subscriptions[feed_id]
        now = self.clock()
        if self.pipeline.run_id != rid or last is not None and now-last < NS/max_hz:
            return None
        channels = self.pipeline.channels
        health = tuple(h for h in self.pipeline.health() if h.source_id in ids)
        states = tuple((h.state, h.last_error, h.drop_count, h.disk_used_pct) for h in health)
        versions = tuple(channels[s].version for s in ids)
        if (versions, states) == seen or not any(versions) and all(h.state == "running" for h in health):
            return None
        sources = {sid: channels[sid].preview()[1] for sid in ids}
        self.subscriptions[feed_id] = rid, ids, now, (versions, states)
        return DashboardFrame(feed_id, rid, now, True, DAQ_SIMULATION_DISCLAIMER, sources, health)

    def unsubscribe(self, feed_id):
        self.subscriptions.pop(feed_id, None)
