"""Self-contained M16a contract, corruption, backpressure and offline integration tests."""
from dataclasses import asdict, fields, FrozenInstanceError, replace
from hashlib import sha256
import json
from pathlib import Path
import pickle
import sqlite3
import subprocess
import sys
from threading import Event
import time
from types import SimpleNamespace
from typing import get_args, get_type_hints
from zipfile import ZipFile

import numpy as np
import pytest

from weldstudio import EXAMPLES
from weldstudio.core.models import PassSpec, Project, WeldError, WeldProcess
from weldstudio.core.project_io import load_project, save_project, verify_project_daq_links
from weldstudio.daq import contracts as c
from weldstudio.daq.align import (NS, ArcScanner, ClockAligner, arc_length_mm,
                                  compute_wps_snapshot_sha256, nearest_anchor)
from weldstudio.daq.chunk_codec import (
    FOOTER, MAGIC, decode_rgb8_zlib, decode_telemetry_block, decode_thermal_u16_zlib,
    encode_rgb8_zlib, encode_telemetry_block, encode_thermal_u16_zlib, iter_chunk_records,
    read_chunk_header, read_chunk_index, read_chunk_slice, verify_chunk_footer, write_chunk,
)
from weldstudio.daq.guard import DiskGuard, MIN_FREE_BYTES
from weldstudio.daq.pipeline import DEFAULT_CONFIGS, IngestPipeline, validate_budget
from weldstudio.daq.sim_sources import (
    SimulatedMoltenPoolSource, SimulatedTelemetrySource, SimulatedThermalSource,
)
from weldstudio.daq.store import RunQuery, RunStore


VIDEO, THERMAL, SENSOR = DEFAULT_CONFIGS
ANCHOR = c.SegmentAnchor("p", "default", "w", 2, 20., 5., 0, True)
HASH = compute_wps_snapshot_sha256(WeldProcess())


class Clock:
    def __init__(self):
        self.now = 0

    def __call__(self):
        return self.now


def frame(cfg=VIDEO, t=0, payload=b"abcd"):
    return c.FrameRecord(cfg.source_id, t, None, None, "arc_anchor", cfg.encoding, payload)


def batch(t, data):
    return frame(SENSOR, t, encode_telemetry_block(data))


def opened(tmp_path, anchor=ANCHOR):
    store, rid = RunStore(tmp_path), c.new_run_id()
    store.open_run(rid, anchor.primary_key(rid), active_setup_id_null=anchor.active_setup_id_null,
                   wps_snapshot_sha256=HASH)
    return store, rid, tmp_path/rid


def wait_for(test):
    deadline = time.monotonic()+5.
    while not test():
        if time.monotonic() > deadline:
            pytest.fail("writer timeout")
        time.sleep(.005)


@pytest.mark.parametrize("contracts_only", [True, False])
def test_import_boundary(contracts_only):
    code = """
import sys, importlib, pkgutil
import weldstudio.daq
import weldstudio.daq.contracts
bad = {"PySide6", "shiboken6", "vtk", "vtkmodules", "pyvista", "OCP"}
if sys.argv[1] == "True":
    bad.add("numpy")
    assert not {name.split(".")[0] for name in sys.modules} - sys.stdlib_module_names - {"weldstudio", "__main__"}
else:
    for sub in pkgutil.walk_packages(weldstudio.daq.__path__, "weldstudio.daq."):
        importlib.import_module(sub.name)
assert not bad.intersection(sys.modules)
print(weldstudio.daq.__file__)
"""
    flags = ["-S"] if contracts_only else []
    import os
    src = Path(__file__).resolve().parents[1]/"src"
    output = subprocess.check_output([sys.executable, *flags, "-c", code, str(contracts_only)],
                                     env={**os.environ, "PYTHONPATH": str(src)}, text=True)
    assert Path(output.strip()).resolve().is_relative_to(src)


def test_frozen_wire_values():
    with pytest.raises(FrozenInstanceError):
        VIDEO.rate_hz = 2
    for invalid in (dict(simulated=False), dict(source_id="thermal"), dict(rate_hz=float("nan")),
                    dict(encoding="h264"), dict(byte_seal=16_000_001)):
        with pytest.raises(ValueError):
            replace(VIDEO, **invalid)
    assert (c.SPLIT_DROP_RATE_THRESHOLD, c.SPLIT_MIN_UI_FPS) == (.01, 20.)
    rid = c.new_run_id()
    ref = c.DaqArtifactRef(rid, "sensors", 0)
    assert set(asdict(ref)) == {"run_id", "source_id", "chunk_seq", "offset_range"}
    suggestion = c.Suggestion("s", rid, "current_a", 160., 165., "A", "仿真", (ref,), HASH, True, "proposed", 1)
    assert pickle.loads(pickle.dumps(suggestion)) == suggestion
    for invalid in (dict(state="NEEDS_REVIEW"), dict(simulated=False), dict(run_id=c.new_run_id())):
        with pytest.raises(ValueError):
            replace(suggestion, **invalid)
    from weldstudio.agents.models import ArtifactRef
    assert set(get_args(get_type_hints(ArtifactRef)["kind"])) == {"json", "report", "program", "chart_data", "log"}
    assert "manifest_sha256" not in {f.name for f in fields(c.RunManifest)}


def test_lossless_codecs():
    rgb = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
    compressed = encode_rgb8_zlib(rgb)
    assert np.array_equal(decode_rgb8_zlib(compressed, rgb.shape), rgb)
    with pytest.raises(ValueError):
        decode_rgb8_zlib(compressed, (1, 1, 3))
    temp = np.linspace(-40, 2000, 5000).reshape(50, 100)
    data = encode_thermal_u16_zlib(temp, .05, -40)
    decoded = decode_thermal_u16_zlib(data, temp.shape, .05, -40)
    assert len(np.unique(decoded)) > 256 and np.max(np.abs(temp-decoded)) <= .05
    with pytest.raises(ValueError):
        encode_thermal_u16_zlib(temp, .001, 0)
    samples = np.arange(100, dtype=float).reshape(-1, 10)/7
    assert np.array_equal(samples, decode_telemetry_block(encode_telemetry_block(samples)))
    with pytest.raises(ValueError):
        decode_telemetry_block(b"x"*79)


def test_single_file_header_index_slice_and_integrity(tmp_path):
    store, rid, root = opened(tmp_path)
    records = (frame(), replace(frame(t=12), s_arc_mm=2.5, t_wall_ns=30))
    meta = store.write_chunk(rid, VIDEO, 1, records, shape=(2, 2, 3))
    path = root/meta.path
    content = path.read_bytes()
    assert content[:11] == MAGIC+b"<\x01\x00" and content[-8:] == MAGIC
    assert sha256(content[:-FOOTER.size]).hexdigest() == meta.sha256
    assert verify_chunk_footer(path) and tuple(iter_chunk_records(path)) == records
    assert read_chunk_header(path)["shape"] == [2, 2, 3]
    first, second = read_chunk_index(path)
    assert first.s_arc_mm is None and second.s_arc_mm == 2.5
    assert first.offset+first.byte_len == second.offset
    assert read_chunk_slice(path, first.payload_range) == b"abcd"
    with pytest.raises(ValueError):
        read_chunk_slice(path, (-1, 1))
    manifest, digest = store.finalize(rid)
    assert not list(root.rglob("*.idx")) and not list(root.rglob("*.part"))
    assert list(root.rglob("manifest.json")) == [root/"manifest.json"]
    assert sha256((root/"manifest.json").read_bytes()).hexdigest() == digest
    assert "manifest_sha256" not in json.loads((root/"manifest.json").read_bytes())
    assert RunQuery(tmp_path).load_manifest(rid) == manifest
    ref = c.DaqArtifactRef(rid, VIDEO.source_id, 1, second.payload_range)
    assert store.read_chunk(ref) == records[1].payload
    assert store.read_chunk(replace(ref, offset_range=None)) == content
    for i in (0, first.offset+1, -50, -48, -17, -1):
        changed = bytearray(content)
        changed[i] ^= 1
        path.write_bytes(changed)
        assert not verify_chunk_footer(path)
        with pytest.raises(ValueError):
            store.read_chunk(ref)


def test_envelope_split_across_chunks_and_spike(tmp_path):
    store, rid, root = opened(tmp_path)
    data = np.arange(30000, dtype=float).reshape(3000, 10)
    data[999, 4] = 999999.
    data[1000, 4] = -5000.
    start = 4321234567
    for seq, (a, b) in enumerate(((0, 777), (777, 1501), (1501, 3000))):
        store.write_chunk(rid, SENSOR, seq, [batch(start+a*10**6, data[a:b])])
    store.finalize(rid)
    expected = tuple((start+i*NS, x.min(), x.max(), x.mean()) for i, x in enumerate(data[:, 4].reshape(3, 1000)))
    assert store.envelope_series(rid, 4, 0, 10*NS) == expected
    with sqlite3.connect(root/"meta.sqlite") as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert db.execute("SELECT COUNT(*) FROM samples_index").fetchone() == (30,)
        assert db.execute("SELECT DISTINCT pass_index,arc_flag FROM samples_index").fetchall() == [(2, 1)]
        assert {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")} == {
            "segments", "samples_index"}
    db.close()


def test_run_recovery_all_open_branches_and_journal_loss(tmp_path):
    store, rid, root = opened(tmp_path)
    good, broken, interrupted, missing = [store.begin_chunk(rid, "molten_pool", i) for i in range(4)]
    meta = write_chunk(good, VIDEO, 0, [frame()])
    broken.write_bytes(b"failed after rename")
    interrupted.with_suffix(".part").write_bytes(b"never published")
    assert not missing.exists()
    store = RunStore(tmp_path)
    assert store.recover(rid) == (meta,)
    assert broken.read_bytes() == b"failed after rename" and not interrupted.with_suffix(".part").exists()
    states = {("molten_pool", i): state for i, state in enumerate(("SEALED", "PARTIAL", "PARTIAL", "MISSING"))}
    assert store.segment_states(rid) == states
    assert store.load_manifest(rid).flags == ("PARTIAL",)
    before = [(root/name).read_bytes() for name in ("manifest.json", "journal.jsonl")]
    assert store.recover(rid) == (meta,) and store.segment_states(rid) == states
    assert before == [(root/name).read_bytes() for name in ("manifest.json", "journal.jsonl")]
    (root/"journal.jsonl").unlink()
    assert store.recover(rid) == (meta,)
    assert store.segment_states(rid) == states


@pytest.mark.parametrize("damage", ["absent", "corrupt"])
def test_rebuild_meta_and_damaged_sealed_block(tmp_path, damage):
    store, rid, root = opened(tmp_path)
    meta = store.write_chunk(rid, SENSOR, 0, [batch(0, np.ones((1000, 10)))])
    seal = store.finalize(rid)
    db = root/"meta.sqlite"
    if damage == "absent":
        db.unlink()
    else:
        db.write_bytes(b"corrupt sqlite")
    store = RunStore(tmp_path)
    assert store.recover(rid) == (meta,)
    assert store.envelope_series(rid, 1, 0, NS) == ((0, 1., 1., 1.),)
    assert store.recover(rid) == (meta,) and store.load_manifest(rid) == seal[0]
    assert sha256((root/"manifest.json").read_bytes()).hexdigest() == seal[1]
    block = root/meta.path
    if damage == "absent":
        block.unlink()
    else:
        block.write_bytes(b"corrupted archive")
    for _ in range(2):
        assert store.recover(rid) == ()
        assert store.segment_states(rid) == {("sensors", 0): "MISSING"}
        assert store.load_manifest(rid).chunks == (meta,) and "PARTIAL" in store.load_manifest(rid).flags
        assert store.envelope_series(rid, 1, 0, NS) == ()
    assert block.exists() == (damage == "corrupt")


def test_path_confinement_and_explicit_deletion(tmp_path):
    store, rid, root = opened(tmp_path)
    for unsafe in ("../a", "a/b", "..", "con", "nul.txt", "RUN-20261229-153012-xyz", "/", rid+"."):
        with pytest.raises(ValueError):
            store.run_dir(unsafe)
    for folder in (tmp_path/".."/"other", tmp_path/"CON", tmp_path/"PRN.txt"):
        with pytest.raises(ValueError):
            RunStore(folder)
    with pytest.raises(ValueError):
        store.begin_chunk(rid, "../x", 0)
    with pytest.raises(ValueError):
        store.delete_run(rid, confirm_run_id=rid)
    store.write_chunk(rid, VIDEO, 0, [frame()])
    store.finalize(rid)
    with pytest.raises(ValueError):
        store.delete_run(rid, confirm_run_id=c.new_run_id())
    assert root.exists()
    store.delete_run(rid, confirm_run_id=rid)
    assert not root.exists()


def manual(tmp_path, cfg, source=None, **kwargs):
    clock = Clock()
    source = source or SimulatedTelemetrySource(clock=clock)
    pipe = IngestPipeline(RunStore(tmp_path), [source], clock=clock, threaded=False, **kwargs)
    rid = pipe.start_run((cfg,), ANCHOR, HASH)
    return pipe, clock, rid


def test_budget_and_dual_seal(tmp_path):
    assert validate_budget() == 101_000_000
    with pytest.raises(ValueError):
        validate_budget((replace(VIDEO, ring_bytes=120_000_000),))
    assert [c.time_seal_s for c in DEFAULT_CONFIGS] == [10., 30., 60.]
    cfg = replace(SENSOR, byte_seal=160, ring_bytes=1024, time_seal_s=2.)
    pipe, clock, rid = manual(tmp_path, cfg)
    try:
        for i in range(3):
            assert pipe.ingest(batch(i, np.full((1, 10), i)))
        wait_for(lambda: len(pipe.store.segment_states(rid)) == 1)
        assert pipe.health()[0].ring_depth_bytes == 80
        clock.now = 2*NS
        pipe.channels["sensors"].source.poll = lambda: ()
        pipe.poll_once()
        wait_for(lambda: list(pipe.store.segment_states(rid).values()) == ["SEALED"]*2)
    finally:
        seal = pipe.stop_run()
    assert len(seal.manifest.chunks) == 2 and not seal.manifest.flags


@pytest.mark.parametrize("cfg", DEFAULT_CONFIGS, ids=lambda cfg: cfg.source_id)
def test_writer_backpressure_never_waits_for_io(tmp_path, cfg):
    entered, release = Event(), Event()
    delayed = RunStore(tmp_path)
    original = delayed.write_chunk

    def stalled(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    delayed.write_chunk = stalled
    cfg = replace(cfg, byte_seal=80, ring_bytes=800)
    pipe = IngestPipeline(delayed, threaded=False)
    rid = pipe.start_run((cfg,), ANCHOR, HASH)
    lane = pipe.channels[cfg.source_id]
    try:
        pipe.ingest(frame(cfg, 0, b"\0"*80))
        assert entered.wait(5)
        start = time.monotonic()
        for i in range(1, 7):
            pipe.ingest(frame(cfg, i, b"\0"*80))
        assert time.monotonic()-start < .5
        snap, = pipe.health()
        assert snap.state == "degraded" and snap.drop_count == 6-lane.depth
        assert snap.flush_queue_depth == lane.depth
        assert snap.last_error == ("DROP_NEWEST" if cfg.kind == "telemetry" else "DROP_OLDEST")
        assert lane.peak <= cfg.ring_bytes+lane.depth*cfg.byte_seal
    finally:
        release.set()
        seal = pipe.stop_run()
    stamps = [meta.t_start_ns for meta in seal.manifest.chunks]
    assert stamps == ([0, 1, 2] if cfg.kind == "telemetry" else [0, 6])
    assert "PARTIAL" in seal.manifest.flags and rid == seal.manifest.run_id


@pytest.mark.parametrize("cfg", DEFAULT_CONFIGS, ids=lambda cfg: cfg.source_id)
def test_ring_policy(tmp_path, cfg):
    cfg = replace(cfg, ring_bytes=160, byte_seal=320)
    pipe = IngestPipeline(RunStore(tmp_path), threaded=False)
    rid = pipe.start_run((cfg,), ANCHOR, HASH)
    try:
        for i in range(3):
            pipe.ingest(frame(cfg, i, b"\0"*80))
        snap, = pipe.health()
        assert snap.ring_depth_bytes == 160 and snap.drop_count == 1
    finally:
        seal = pipe.stop_run()
    path = tmp_path/rid/seal.manifest.chunks[0].path
    assert [e.t_mono_ns for e in read_chunk_index(path)] == ([0, 1] if cfg.kind == "telemetry" else [1, 2])


def test_guard_stops_tail_and_requires_human_resume(tmp_path):
    disk = SimpleNamespace(free=MIN_FREE_BYTES, used=79)
    guard = DiskGuard(tmp_path, quota_bytes=100, used_bytes=lambda _: disk.used, disk_usage=lambda _: disk)
    pipe, clock, rid = manual(tmp_path, SENSOR, guard=guard)
    sample = batch(0, np.ones((1, 10)))
    try:
        assert not guard.status.warning and pipe.ingest(sample)
        disk.used = 80
        health, = pipe.supervise_once()
        assert health.disk_used_pct == 80 and health.state == "degraded"
        assert pipe.ingest(replace(sample, t_mono_ns=1))
        disk.used = 95
        assert pipe.supervise_once()[0].state == "stopped"
        assert guard.stopped and not pipe.ingest(sample)
        wait_for(lambda: pipe.store.segment_states(rid).get(("sensors", 0)) == "SEALED")
        disk.used = 80
        with pytest.raises(RuntimeError):
            pipe.resume()
        disk.used = 10
        pipe.supervise_once()
        assert not pipe.ingest(sample)
        pipe.resume()
        assert pipe.ingest(replace(sample, t_mono_ns=2))
        disk.free -= 1
        pipe.supervise_once()
        assert guard.stopped and not pipe.ingest(sample)
        with pytest.raises(RuntimeError):
            pipe.resume()
        disk.free += 1
        assert pipe.supervise_once()[0].state == "stopped"
        pipe.resume()
        assert pipe.ingest(replace(sample, t_mono_ns=3))
    finally:
        seal = pipe.stop_run()
    assert len(seal.manifest.chunks) == 3
    assert all((tmp_path/rid/m.path).exists() for m in seal.manifest.chunks)


def test_supervisor_error_stops_only_failed_source(tmp_path):
    class Broken(SimulatedTelemetrySource):
        stopped = 0

        def health(self):
            raise TimeoutError("offline")

        def stop(self):
            self.stopped += 1
            self.state = "stopped"

    source = Broken()
    pipe = IngestPipeline(RunStore(tmp_path), [source, SimulatedThermalSource(shape=(8, 10))], threaded=False)
    rid = pipe.start_run((SENSOR, THERMAL), ANCHOR, HASH)
    try:
        pipe.poll_once()
        for _ in range(2):
            assert pipe.supervise_once()[0].state == "degraded"
        for _ in range(3):
            states = pipe.supervise_once()
            assert [h.state for h in states] == ["error", "running"]
        assert source.stopped == 1
        assert pipe.store.segment_states(rid)[("sensors", 0)] == "SEALED"
        assert not pipe.ingest(batch(1, np.ones((1, 10))))
    finally:
        seal = pipe.stop_run()
    assert source.stopped == 1 and seal.manifest.flags == ("PARTIAL",)
    assert {m.source_id for m in seal.manifest.chunks} == {"thermal", "sensors"}


def test_threaded_simulation_feed_and_readback(tmp_path):
    sources = (SimulatedMoltenPoolSource(shape=(32, 48)), SimulatedThermalSource(shape=(24, 36)),
               SimulatedTelemetrySource(WeldProcess(current_a=140), PassSpec("P", current_a=170),
                                        noise=0., spikes={5: {0: 600.}}))
    assert all(isinstance(s, c.DaqSource) for s in sources)
    store = RunStore(tmp_path)
    pipe = IngestPipeline(store, sources)
    assert isinstance(pipe, c.IngestPipeline) and isinstance(store, c.RunStore)
    assert isinstance(store, c.RunQuery) and isinstance(pipe.feed, c.DashboardFeed)
    rid = pipe.start_run(DEFAULT_CONFIGS, ANCHOR, HASH)
    key = pipe.feed.subscribe(rid, tuple(s.source_id for s in sources))
    try:
        wait_for(lambda: all(lane.version >= 2 for lane in pipe.channels.values()))
        live = pipe.feed.pull(key)
        assert live.simulated and live.disclaimer == c.DAQ_SIMULATION_DISCLAIMER
        assert live.sources["thermal"]["max_c"] > 1000
        assert live.sources["molten_pool"]["shape"] == (32, 48, 3)
        assert live.sources["sensors"]["envelope"][0][3][0][1] == 600.
        json.dumps(asdict(live))
        assert pipe.feed.pull(key) is None
        with pytest.raises(ValueError):
            pipe.feed.pull(key, max_hz=31)
        pipe.feed.unsubscribe(key)
    finally:
        seal = pipe.stop_run()
    m = seal.manifest
    assert m.simulated and m.active_setup_id_null and m.wps_snapshot_sha256 == HASH
    assert len(m.chunks) == 3 and not m.flags
    assert not pipe._supervisor.is_alive()
    assert not any(lane.worker.is_alive() or lane.producer.is_alive() for lane in pipe.channels.values())
    query = RunQuery(tmp_path)
    assert query.find_runs("p", "default", "w", 2) == (m,)
    assert query.find_runs("p", pass_index=0) == ()
    assert query.envelope_series(rid, 0, 0, NS)[0][1:3] == (170., 600.)
    for meta in m.chunks:
        first = next(iter_chunk_records(tmp_path/rid/meta.path))
        assert first.clock_source == "arc_anchor" and first.s_arc_mm == 0.
        assert query.read_chunk(c.DaqArtifactRef(rid, meta.source_id, 0)).endswith(MAGIC)


def test_deterministic_simulation_and_feed_clock(tmp_path):
    clock = Clock()
    source = SimulatedTelemetrySource(clock=clock, seed=7, noise=0., arc_on_sample=3, arc_off_sample=8)
    pipe = IngestPipeline(RunStore(tmp_path), [source], threaded=False, clock=clock)
    rid = pipe.start_run((SENSOR,), ANCHOR, HASH)
    key = pipe.feed.subscribe(rid, ("sensors",))
    try:
        assert pipe.feed.pull(key) is None
        clock.now = 10_000_000
        pipe.poll_once()
        assert pipe.feed.pull(key)
        clock.now += 10_000_000
        pipe.poll_once()
        assert pipe.feed.pull(key) is None
        clock.now += 30_000_000
        assert pipe.feed.pull(key)
        clock.now += NS
        assert pipe.feed.pull(key) is None
    finally:
        seal = pipe.stop_run()
    sample = next(iter_chunk_records(tmp_path/rid/seal.manifest.chunks[0].path))
    raw = decode_telemetry_block(sample.payload)
    assert raw[:, 0].tolist() == [0.]*3+[160.]*5+[0.]*3
    for cls in (SimulatedMoltenPoolSource, SimulatedThermalSource):
        def generated():
            src = cls(clock=clock, shape=(12, 16), seed=9)
            src.start(ANCHOR)
            record, = src.poll()
            assert src.poll() == ()
            return record
        assert generated() == generated()


def test_clock_degradation_no_drop_and_nearest_grid(tmp_path):
    aligner = ClockAligner(ANCHOR)
    grid = [aligner.align(0, 50), aligner.align(NS, 1)]
    assert grid[1].clock_source == "arc_anchor" and grid[1].s_arc_mm == 5.
    assert arc_length_mm(ANCHOR, -NS) == 0 and arc_length_mm(ANCHOR, 10*NS) == 20.
    assert nearest_anchor(grid, NS-100) == grid[1]
    assert ClockAligner(ANCHOR).attach(frame(t=NS-100), grid).s_arc_mm == 5.
    rel = ClockAligner(replace(ANCHOR, arc_on_mono_ns=None), segment_start_ns=2*NS)
    p = rel.align(3*NS)
    assert p.clock_source == "mono_rel" and p.s_arc_mm == 5.
    wall = rel.align(None, 50, arrival_ns=4*NS)
    assert wall.clock_source == "wall" and wall.s_arc_mm is None and not wall.can_restore
    assert aligner.align(500*NS).clock_source == "degraded"
    pipe = IngestPipeline(RunStore(tmp_path), threaded=False)
    rid = pipe.start_run((VIDEO,), ANCHOR, HASH)
    for t in (5, 6, 1, 2):
        assert pipe.ingest(frame(t=t))
    assert pipe.health()[0].state == "degraded"
    result = pipe.stop_run()
    frames = list(iter_chunk_records(tmp_path/rid/result.manifest.chunks[0].path))
    assert [f.t_mono_ns for f in frames] == [5, 6, 1, 2]
    assert [f.clock_source for f in frames] == ["arc_anchor"]*2+["degraded"]*2
    assert frames[-1].s_arc_mm is None


def test_bookmarked_arc_pairs():
    class History(list):
        start = 0

        def __getitem__(self, index):
            assert index >= self.start
            return super().__getitem__(index)

    history = History([(0, 0), (1, 140), (2, 150), (3, 0), (4, 0, True)])
    scan = ArcScanner()
    first, = scan.scan(history)
    assert (first.on_ns, first.off_ns, scan.bookmark) == (1, 3, 4)
    history.start = 4
    restart = ArcScanner(bookmark=scan.bookmark, pass_index=1)
    history.append((5, 20, False))
    next_pair, = restart.scan(history)
    assert next_pair == scan.scan(history)[0] and next_pair.pass_index == 1 and next_pair.on_ns == 4
    assert restart.bookmark == 6


def test_project_links_legacy_hash_and_dirty(tmp_path):
    for file in ("demo_project.weldproj", "demo_mvp2_cell.weldproj"):
        p = load_project(EXAMPLES/file)
        assert p.project_id is None and not p.daq_runs
        save_project(p, tmp_path/file)
        with ZipFile(tmp_path/file) as z:
            assert set(json.loads(z.read("project.json"))).isdisjoint({"project_id", "daq_runs"})
    segment = next(s for s in p.programs[0].segments if s.phase == "weld")
    a = c.SegmentAnchor.from_project(p, p.welds[0], segment)
    assert a.active_setup_id_null and a.setup_id == "default" and p.project_id == p.ensure_project_id()
    p.active_setup_id = "default"
    explicit = c.SegmentAnchor.from_project(p, p.welds[0], segment)
    assert not explicit.active_setup_id_null and explicit.setup_id == "default"
    p.active_setup_id = None
    store, rid, root = opened(tmp_path, a)
    seal = c.RunSeal(*store.finalize(rid))
    p.attach_daq_run(seal)
    p.attach_daq_run(seal)
    assert len(p.daq_runs) == 1
    path = tmp_path/"linked.weldproj"
    save_project(p, path)
    q = load_project(path, daq_base_dir=tmp_path)
    assert q.project_id == p.project_id and q.daq_runs == p.daq_runs and not verify_project_daq_links(q, tmp_path)
    assert verify_project_daq_links(p, tmp_path/"missing") == {rid: "UNLINKED"}
    manifest = root/"manifest.json"
    manifest.write_bytes(manifest.read_bytes()+b" ")
    q = load_project(path, daq_base_dir=tmp_path)
    assert verify_project_daq_links(q, tmp_path) == {rid: "RUN_DIRTY"}
    assert q.daq_runs == p.daq_runs


@pytest.mark.parametrize("bad", [{"manifest_sha256": "A"*64}, {"run_ref": "../outside"}, {"path": "raw.bin"}])
def test_closed_link_schema(tmp_path, bad):
    p = Project()
    p.ensure_project_id()
    p.daq_runs.append(dict({"run_ref": c.new_run_id(), "manifest_sha256": HASH}, **bad))
    with pytest.raises(WeldError):
        save_project(p, tmp_path/"invalid.weldproj")


def test_wps_snapshot_all_fields():
    p = WeldProcess(passes=(PassSpec("Root"),))
    assert compute_wps_snapshot_sha256(p) == compute_wps_snapshot_sha256(dict(reversed(list(asdict(p).items()))))
    assert compute_wps_snapshot_sha256(p) != compute_wps_snapshot_sha256(
        replace(p, passes=(replace(p.passes[0], weave_shape_mm=2.),)))


def test_thirty_minute_telemetry_index_size(tmp_path):
    store, rid, root = opened(tmp_path)
    anchor = replace(ANCHOR, seam_length_mm=12000.)
    rows = np.random.default_rng(16).normal(100., 1., (48000, 10))
    rows[321, 0] = 900.
    for seq, offset in enumerate(range(0, 1_800_000, len(rows))):
        part = rows[:1_800_000-offset]
        rec = replace(batch(offset*10**6, part), s_arc_mm=offset*.005)
        meta = store.write_chunk(rid, SENSOR, seq, [rec], anchor=anchor)
        assert meta.byte_len <= 4_000_000
    m, _ = store.finalize(rid)
    db = sqlite3.connect(root/"meta.sqlite")
    try:
        count, = db.execute("SELECT count(*) FROM samples_index").fetchone()
        assert count == 18_000 and len(m.chunks) == 38
        assert db.execute("SELECT MAX(s_arc_mm), MAX(v_max) FROM samples_index").fetchone() == (8995., 900.)
    finally:
        db.close()
    size = sum(p.stat().st_size for p in root.glob("meta.sqlite*"))
    print(f"30min / 1800000 samples / {count} rows / {size} SQLite bytes")
    assert size < 5_000_000


def test_interrupted_publication_and_recovery_guard(tmp_path, monkeypatch):
    import os
    store, rid, root = opened(tmp_path)
    meta = store.write_chunk(rid, VIDEO, 0, [frame()])
    unchanged = (root/meta.path).read_bytes()
    path = store.begin_chunk(rid, VIDEO.source_id, 1)

    def power_loss(part, target):
        assert verify_chunk_footer(part) and not target.exists()
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", power_loss)
        with pytest.raises(OSError, match="interrupted"):
            write_chunk(path, VIDEO, 1, [frame(t=1)])
    disk = SimpleNamespace(free=MIN_FREE_BYTES-1)
    guard = DiskGuard(tmp_path, disk_usage=lambda _: disk)
    recovered = RunStore(tmp_path, recovery_guard=guard)
    with pytest.raises(RuntimeError):
        recovered.recover(rid)
    disk.free += 1
    with pytest.raises(RuntimeError):
        recovered.recover(rid)
    assert not path.exists() and path.with_suffix(".part").exists()
    guard.resume()
    assert recovered.recover(rid) == (meta,)
    assert not path.with_suffix(".part").exists() and (root/meta.path).read_bytes() == unchanged
    assert recovered.load_manifest(rid).flags == ("PARTIAL",)


def test_hardlink_refused_before_recovery_or_deletion(tmp_path):
    store, rid, root = opened(tmp_path)
    meta = store.write_chunk(rid, VIDEO, 0, [frame()])
    store.finalize(rid)
    target = tmp_path/"preserved.bin"
    target.hardlink_to(root/meta.path)
    for operation in (lambda: store.recover(rid), lambda: store.read_chunk(c.DaqArtifactRef(rid, "molten_pool", 0)),
                      lambda: store.delete_run(rid, confirm_run_id=rid)):
        with pytest.raises(ValueError, match="硬链接"):
            operation()
        assert target.exists() and (root/meta.path).exists()


def test_resume_has_real_gap_and_no_clock_upgrade(tmp_path):
    rel = ClockAligner(ANCHOR, segment_start_ns=NS).align(2*NS, source="mono_rel")
    assert rel.clock_source == "mono_rel" and rel.s_arc_mm == 5.
    disk = SimpleNamespace(free=MIN_FREE_BYTES)
    pipe, clock, rid = manual(tmp_path, SENSOR, guard=DiskGuard(tmp_path, disk_usage=lambda _: disk))
    try:
        pipe.poll_once()
        disk.free -= 1
        pipe.supervise_once()
        clock.now += 10*NS
        disk.free += 1
        pipe.resume()
        pipe.poll_once()
    finally:
        seal = pipe.stop_run()
    assert [m.t_start_ns for m in seal.manifest.chunks] == [0, 10*NS]
    assert seal.manifest.flags == ("PARTIAL",)
    last, = iter_chunk_records(tmp_path/rid/seal.manifest.chunks[-1].path)
    assert last.clock_source == "arc_anchor" and len(last.payload) == 80


def test_health_recovers_after_transient_failure_and_io_fault_is_partial(tmp_path):
    cfg = replace(SENSOR, byte_seal=80)
    pipe, _, rid = manual(tmp_path, cfg)
    source = pipe.sources["sensors"]
    original = source.health

    def fail(*args, **kwargs):
        raise OSError("transient")

    try:
        source.health = fail
        assert pipe.supervise_once()[0].state == "degraded"
        source.health = original
        assert pipe.supervise_once()[0].state == "running"
        pipe.store.write_chunk = fail
        pipe.poll_once()
        wait_for(lambda: pipe.health()[0].state == "error")
        assert "transient" in pipe.health()[0].last_error
    finally:
        seal = pipe.stop_run()
    assert seal.manifest.run_id == rid and seal.manifest.flags == ("PARTIAL",)


def test_inflight_does_not_consume_empty_queue_capacity(tmp_path):
    # Scale the default 4 MB block / 5 MB ring down to four / five rows.
    cfg = replace(SENSOR, byte_seal=320, ring_bytes=400)
    pipe, clock, rid = manual(tmp_path, cfg)
    entered, release = Event(), Event()
    write = pipe.store.write_chunk

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return write(*args, **kwargs)

    pipe.store.write_chunk = blocked
    try:
        for i in range(7):
            accepted = pipe.ingest(batch(i*2_000_000, np.full((2, 10), i)))
            assert accepted == (i < 6)
            if i == 1:
                assert entered.wait(5)
        snap, = pipe.health()
        assert snap.flush_queue_depth == 2 and snap.drop_count == 2
        assert pipe.channels["sensors"].peak == 960 < cfg.ring_bytes+2*cfg.byte_seal
    finally:
        release.set()
        seal = pipe.stop_run()
    assert seal.manifest.flags == ("PARTIAL",)
    assert len(seal.manifest.chunks) == 3
    kept = [decode_telemetry_block(record.payload)[0, 0] for m in seal.manifest.chunks
            for record in iter_chunk_records(tmp_path/rid/m.path)]
    assert kept == list(range(6))


def test_reparse_directory_refused_without_modifying_archive(tmp_path, monkeypatch):
    import stat
    store, rid, root = opened(tmp_path)
    meta = store.write_chunk(rid, VIDEO, 0, [frame()])
    store.finalize(rid)
    previous = Path.lstat

    def junction(path):
        info = previous(path)
        if path == root/"blocks":
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return info

    monkeypatch.setattr(Path, "lstat", junction)
    with pytest.raises(ValueError, match="目录联接"):
        store.read_chunk(c.DaqArtifactRef(rid, "molten_pool", 0))
    with pytest.raises(ValueError, match="目录联接"):
        store.delete_run(rid, confirm_run_id=rid)
    assert verify_chunk_footer(root/meta.path)


def test_interrupted_manifest_and_torn_journal_rebuild(tmp_path):
    store, rid, root = opened(tmp_path)
    meta = store.write_chunk(rid, VIDEO, 0, [frame()])
    original, digest = store.finalize(rid)
    path = root/"manifest.json"
    path.write_bytes(b'{"unfinished":')
    with (root/"journal.jsonl").open("ab") as stream:
        stream.write(b'{"event":')
    (root/"meta.sqlite").unlink()
    assert store.recover(rid) == (meta,)
    assert store.load_manifest(rid) == original
    assert sha256(path.read_bytes()).hexdigest() == digest
    backup, = root.glob("manifest.damaged-*")
    assert backup.read_bytes() == b'{"unfinished":'
    assert store.recover(rid) == (meta,)
