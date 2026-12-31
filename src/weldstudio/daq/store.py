"""Recoverable single-file chunks. SQLite and the journal contain no payloads."""
from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
import re
import shutil
import sqlite3
from threading import RLock
from time import monotonic_ns
from uuid import uuid4

from .chunk_codec import (inspect_chunk, iter_chunk_records, read_chunk_header, read_chunk_slice,
                          relative_path, write_chunk)
from .contracts import ChunkMeta, RUN_PATTERN, RunManifest, SOURCE_TYPES
from .envelope import Envelope
from .guard import DiskGuard
from .paths import DEFAULT_BASE, checked, run_path


_SCHEMA = """
CREATE TABLE IF NOT EXISTS segments (
 run_id TEXT, source_id TEXT, chunk_seq INTEGER,
 state TEXT NOT NULL CHECK(state IN ('OPEN','SEALED','MISSING','PARTIAL')),
 t_start_ns INTEGER, t_end_ns INTEGER, byte_len INTEGER, sha256 TEXT,
 n_records INTEGER, path TEXT, PRIMARY KEY(run_id,source_id,chunk_seq)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS samples_index (
 run_id TEXT, pass_index INTEGER, s_arc_mm REAL, t_mono_ns INTEGER, ch_no INTEGER,
 v_min REAL, v_max REAL, v_mean REAL, arc_flag INTEGER,
 PRIMARY KEY(run_id,ch_no,t_mono_ns)
) WITHOUT ROWID;
"""
_SEGMENT = "INSERT OR REPLACE INTO segments VALUES(?,?,?,?,?,?,?,?,?,?)"
_SAMPLE = "INSERT OR REPLACE INTO samples_index VALUES(?,?,?,?,?,?,?,?,?)"
_FILE = re.compile(r"chunk-([0-9]{6})\.(bin|part)")


def _encode(obj):
    return (json.dumps(obj, allow_nan=False, sort_keys=True, ensure_ascii=False, separators=(",", ":"))+"\n").encode()


def _manifest(raw):
    data = json.loads(raw)
    data["chunks"] = tuple(ChunkMeta(**c) for c in data["chunks"])
    manifest = RunManifest(**data)
    paths = set()
    for meta in manifest.chunks:
        if meta.path != relative_path(meta.source_id, meta.chunk_seq) or meta.path in paths:
            raise ValueError("清单路径重复或不匹配")
        paths.add(meta.path)
    return manifest


def _db_path(root):
    for suffix in ("-shm", "-wal", "-journal"):
        checked(root/("meta.sqlite"+suffix))
    return checked(root/"meta.sqlite")


@contextmanager
def _db(root, *, readonly=False):
    path = _db_path(root)
    db = (sqlite3.connect(path.as_uri()+"?mode=ro", uri=True) if readonly
          else sqlite3.connect(path, timeout=15))
    try:
        db.execute("PRAGMA trusted_schema=OFF")
        if not readonly:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
        with db:
            yield db
    finally:
        db.close()


def _append(root, **event):
    path = checked(root/"journal.jsonl")
    with path.open("ab+") as stream:
        if stream.tell():
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                stream.write(b"\n")  # isolate a torn final entry
        stream.write(_encode(event))
        stream.flush()
        os.fsync(stream.fileno())


def _publish(root, manifest):
    path = checked(root/"manifest.json")
    part = checked(root/"manifest.json.part")
    data = _encode(asdict(manifest))
    if not path.exists() or data != path.read_bytes():
        with part.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(part, path)
    return manifest, sha256(path.read_bytes()).hexdigest()


def _row(run_id, sid, seq, state, meta=None):
    values = (meta.t_start_ns, meta.t_end_ns, meta.byte_len, meta.sha256, meta.n_records) if meta else (None,)*5
    return (run_id, sid, seq, state, *values, relative_path(sid, seq))


def _metadata(row):
    if row[7] is not None:
        return ChunkMeta(*row[1:3], *row[4:])


def _index(db, manifest, path, envelope):
    header = read_chunk_header(path)
    windows = {}
    for frame in iter_chunk_records(path):
        for t, s, flag, values in envelope.add(frame, header["rate_hz"], header.get("nominal_motion")):
            windows[t] = (s, flag, values)
    db.executemany(_SAMPLE, (
        (manifest.run_id, manifest.primary_key["pass_index"], s, t, ch, *stats, flag)
        for t, (s, flag, values) in windows.items() for ch, stats in enumerate(values)))


class RunQuery:
    """Read-only lookups; a bad or unavailable index never grants access to an unverified slice."""

    def __init__(self, base_dir=None):
        self.base_dir = checked(DEFAULT_BASE if base_dir is None else base_dir)

    def run_dir(self, run_id):
        return run_path(self.base_dir, run_id)

    def load_manifest(self, run_id):
        path = checked(self.run_dir(run_id)/"manifest.json")
        manifest = _manifest(path.read_bytes())
        if manifest.run_id != run_id:
            raise ValueError("清单 Run 编号不一致")
        return manifest

    def find_runs(self, project_id=None, setup_id=None, weld_id=None, pass_index=None):
        filters = dict(project_id=project_id, setup_id=setup_id, weld_id=weld_id, pass_index=pass_index)
        results = []
        if checked(self.base_dir).exists():
            for root in sorted(self.base_dir.iterdir(), reverse=True):
                if not RUN_PATTERN.fullmatch(root.name) or not checked(root/"manifest.json").exists():
                    continue
                m = self.load_manifest(root.name)
                if all(v is None or m.primary_key[k] == v for k, v in filters.items()):
                    results.append(m)
        return tuple(results)

    def read_chunk(self, ref):
        m = self.load_manifest(ref.run_id)
        meta = next((c for c in m.chunks if (c.source_id, c.chunk_seq) == (ref.source_id, ref.chunk_seq)), None)
        if not meta:
            raise KeyError("未登记的证据块")
        path = checked(self.run_dir(ref.run_id)/meta.path)
        if path.stat().st_size != meta.byte_len:
            raise ValueError("证据文件大小不符")
        return read_chunk_slice(path, ref.offset_range, expected_sha256=meta.sha256)

    def envelope_series(self, run_id, ch_no, t_from_ns, t_to_ns):
        with _db(self.run_dir(run_id), readonly=True) as db:
            return tuple(db.execute(
                "SELECT t_mono_ns,v_min,v_max,v_mean FROM samples_index "
                "WHERE run_id=? AND ch_no=? AND t_mono_ns BETWEEN ? AND ? ORDER BY t_mono_ns",
                (run_id, ch_no, t_from_ns, t_to_ns)))

    def segment_states(self, run_id):
        with _db(self.run_dir(run_id), readonly=True) as db:
            return {(s, n): state for s, n, state in db.execute(
                "SELECT source_id,chunk_seq,state FROM segments WHERE run_id=?", (run_id,))}


class RunStore(RunQuery):
    def __init__(self, base_dir=None, *, recovery_guard=None):
        super().__init__(base_dir)
        self.recovery_guard = recovery_guard if recovery_guard is not None else DiskGuard(self.base_dir)
        self._lock = RLock()
        self._active = {}
        self._envelopes = {}

    def open_run(self, run_id, primary_key, *, active_setup_id_null=False, wps_snapshot_sha256="", simulated=True):
        root = self.run_dir(run_id)
        intent = RunManifest(run_id, primary_key, active_setup_id_null, wps_snapshot_sha256, (),
                             "ACQUIRING", (), simulated, monotonic_ns(), 0)
        with self._lock:
            root.mkdir(parents=True, exist_ok=False)
            _append(root, event="RUN_OPEN", manifest=asdict(intent))
            for source in SOURCE_TYPES:
                checked(root/"blocks"/source).mkdir(parents=True)
            with _db(root) as db:
                db.executescript(_SCHEMA)
            self._active[run_id] = intent
            self._envelopes[run_id] = Envelope()

    def begin_chunk(self, run_id, source_id, chunk_seq):
        """Durably record OPEN before creating the .part. Returns the final path."""
        root = self.run_dir(run_id)
        path = checked(root/relative_path(source_id, chunk_seq))
        with self._lock:
            if run_id not in self._active or path.exists() or checked(path.with_suffix(".part")).exists():
                raise ValueError("Run 未打开或块编号重复")
            with _db(root) as db:
                db.execute("INSERT INTO segments VALUES(?,?,?,?,?,?,?,?,?,?)",
                           _row(run_id, source_id, chunk_seq, "OPEN"))
                _append(root, event="SEGMENT", source_id=source_id, chunk_seq=chunk_seq, state="OPEN")
        return path

    def write_chunk(self, run_id, cfg, chunk_seq, records, *, shape=None, anchor=None):
        path = self.begin_chunk(run_id, cfg.source_id, chunk_seq)
        # Separate files can be flushed concurrently. No producer shares this lock.
        meta = write_chunk(path, cfg, chunk_seq, records, shape=shape, anchor=anchor)
        self.seal_chunk(run_id, meta)
        return meta

    def seal_chunk(self, run_id, meta):
        root = self.run_dir(run_id)
        path = checked(root/relative_path(meta.source_id, meta.chunk_seq))
        if inspect_chunk(path) != meta:
            raise ValueError("块与登记元数据不符")
        with self._lock:
            if run_id not in self._active:
                raise ValueError("该 Run 未打开")
            with _db(root) as db:
                old = db.execute("SELECT * FROM segments WHERE run_id=? AND source_id=? AND chunk_seq=?",
                                 (run_id, meta.source_id, meta.chunk_seq)).fetchone()
                if old and old[3] != "OPEN":
                    if old[3] == "SEALED" and _metadata(old) == meta:
                        return
                    raise ValueError("禁止更改既有封存记录")
                if meta.source_id == "sensors":
                    _index(db, self._active[run_id], path, self._envelopes[run_id])
                db.execute(_SEGMENT, _row(run_id, meta.source_id, meta.chunk_seq, "SEALED", meta))
                _append(root, event="SEGMENT", source_id=meta.source_id, chunk_seq=meta.chunk_seq,
                        state="SEALED", meta=asdict(meta))

    def finalize(self, run_id, *, flags=()):
        root = self.run_dir(run_id)
        with self._lock:
            intent = self._active[run_id]
            with _db(root) as db:
                rows = list(db.execute("SELECT * FROM segments WHERE run_id=? ORDER BY source_id,chunk_seq",
                                       (run_id,)))
            if any(r[3] != "SEALED" for r in rows):
                flags = (*flags, "PARTIAL")
            manifest = replace(intent, run_state="COLLECTED", flags=tuple(flags), sealed_mono_ns=monotonic_ns(),
                               chunks=tuple(_metadata(row) for row in rows if row[3] == "SEALED"))
            _append(root, event="RUN_SEAL", flags=manifest.flags, sealed_mono_ns=manifest.sealed_mono_ns)
            seal = _publish(root, manifest)
            self._active.pop(run_id)
            self._envelopes.pop(run_id)
            return seal

    def _recover_index(self, root, run_id):
        rows = {}
        path = _db_path(root)
        if path.exists():
            try:
                with _db(root, readonly=True) as db:
                    if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                        raise sqlite3.DatabaseError("索引不完整")
                    for row in db.execute("SELECT * FROM segments WHERE run_id=?", (run_id,)):
                        relative_path(row[1], row[2])
                        rows[row[1:3]] = row
            except sqlite3.DatabaseError:
                # Keep the damaged cache for inspection. Never touch a published block.
                tag = uuid4().hex
                for suffix in ("", "-shm", "-wal", "-journal"):
                    old = checked(root/("meta.sqlite"+suffix))
                    if old.exists():
                        os.replace(old, checked(root/(old.name+".damaged-"+tag)))
        return rows

    def recover(self, run_id):
        """Offline recovery after writers have stopped. Rebuild from files in sequence order."""
        root = self.run_dir(run_id)
        with self._lock:
            if self.recovery_guard.check().stopped:
                raise RuntimeError("磁盘停写，恢复索引前须先人工恢复磁盘守卫")
            return self._recover(root, run_id)

    def _recover(self, root, run_id):
        journal = checked(root/"journal.jsonl")
        old = None
        path = checked(root/"manifest.json")
        if path.exists():
            try:
                old = self.load_manifest(run_id)
            except (ValueError, KeyError, TypeError):
                # Retain a malformed manifest for inspection before rebuilding.
                old = None
        events = {}
        known = {}
        intent = None
        seal = {}
        if journal.exists():
            with journal.open("rb") as stream:
                for line in stream:
                    try:
                        item = json.loads(line)
                    except ValueError:
                        continue
                    if item["event"] == "RUN_OPEN":
                        intent = _manifest(_encode(item["manifest"]))
                    elif item["event"] == "RUN_SEAL":
                        seal = item
                    elif item["event"] == "SEGMENT":
                        key = item["source_id"], item["chunk_seq"]
                        relative_path(*key)
                        events[key] = item["state"]
                        if item.get("meta"):
                            known[key] = ChunkMeta(**item["meta"])
        manifest = old or intent
        if manifest is None or manifest.run_id != run_id:
            raise ValueError("缺少可恢复的 Run 主键")
        if old is None and path.exists():
            backup = checked(root/("manifest.damaged-"+uuid4().hex))
            with path.open("rb") as src, backup.open("xb") as dest:
                shutil.copyfileobj(src, dest)
        if not intent:
            _append(root, event="RUN_OPEN", manifest=asdict(replace(
                manifest, chunks=(), run_state="ACQUIRING", sealed_mono_ns=0)))
        prior = self._recover_index(root, run_id)
        for key, row in prior.items():
            if row[7]:
                known.setdefault(key, _metadata(row))
        for meta in manifest.chunks:
            known[meta.source_id, meta.chunk_seq] = meta
        keys = set(prior) | set(events) | set(known)
        for source in SOURCE_TYPES:
            directory = checked(root/"blocks"/source)
            if directory.exists():
                for file in directory.iterdir():
                    if match := _FILE.fullmatch(file.name):
                        checked(file)
                        keys.add((source, int(match[1])))
        flags = set(manifest.flags) | set(seal.get("flags", ()))
        actual = []
        envelope = Envelope()
        with _db(root) as db:
            db.executescript(_SCHEMA)
            db.execute("DELETE FROM samples_index WHERE run_id=?", (run_id,))
            for key in sorted(keys):
                source, seq = key
                block = checked(root/relative_path(*key))
                partial = checked(block.with_suffix(".part"))
                before = events.get(key, "OPEN")
                meta = known.get(key)
                registered = meta is not None or before == "SEALED" or key in prior and prior[key][3] == "SEALED"
                state = "MISSING"
                if block.exists():
                    try:
                        current = inspect_chunk(block)
                        if current.source_id != source or meta and meta != current:
                            raise ValueError("封存证据不一致")
                        if source == "sensors":
                            _index(db, manifest, block, envelope)
                        state = "SEALED"
                        meta = current
                        actual.append(meta)
                    except (ValueError, KeyError, TypeError, OverflowError):
                        state = "MISSING" if registered else "PARTIAL"
                elif not registered and (partial.exists() or before == "PARTIAL"
                                         or key in prior and prior[key][3] == "PARTIAL"):
                    state = "PARTIAL"
                if state != "SEALED":
                    flags.add("PARTIAL")
                if meta and (meta.source_id, meta.chunk_seq, meta.path) != (*key, relative_path(*key)):
                    raise ValueError("历史段路径无效")
                db.execute(_SEGMENT, _row(run_id, source, seq, state, meta))
                if events.get(key) != state:
                    _append(root, event="SEGMENT", source_id=source, chunk_seq=seq, state=state,
                            meta=asdict(meta) if meta else None)
                if partial.exists() and not block.exists():
                    partial.unlink()
        # Preserve historical metadata even when a block is no longer available.
        # Unpublished gaps have no trustworthy hash: retain their IDs in segments + journal.
        for meta in actual:
            known[meta.source_id, meta.chunk_seq] = meta
        result = replace(manifest, chunks=tuple(known[k] for k in sorted(known)), flags=tuple(flags),
                         run_state="COLLECTED" if manifest.run_state == "ACQUIRING" else manifest.run_state,
                         sealed_mono_ns=manifest.sealed_mono_ns or seal.get("sealed_mono_ns") or monotonic_ns())
        if not seal or tuple(seal["flags"]) != result.flags:
            _append(root, event="RUN_SEAL", flags=result.flags, sealed_mono_ns=result.sealed_mono_ns)
        _publish(root, result)
        self._active.pop(run_id, None)
        self._envelopes.pop(run_id, None)
        return tuple(actual)

    def delete_run(self, run_id, *, confirm_run_id):
        if confirm_run_id != run_id:
            raise ValueError("必须明确确认相同的 Run 编号")
        root = self.run_dir(run_id)
        with self._lock:
            if run_id in self._active:
                raise ValueError("不能删除正在采集的 Run")
            self.load_manifest(run_id)
            for folder, directories, files in os.walk(root):
                for name in directories+files:
                    checked(os.path.join(folder, name))
            shutil.rmtree(root)
