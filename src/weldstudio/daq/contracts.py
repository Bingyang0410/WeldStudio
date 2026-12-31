"""Wire values and layer boundaries. Keep this module standard-library only."""
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
import re
from typing import Literal, Protocol, runtime_checkable
from uuid import uuid4


DAQ_SIMULATION_DISCLAIMER = "仅供离线仿真与工艺复核，不代表实测数据，不替代现场标定、质量检验和安全验收。"
SPLIT_DROP_RATE_THRESHOLD = 0.01
SPLIT_MIN_UI_FPS = 20.0
RUN_PATTERN = re.compile(r"RUN-[0-9]{8}-[0-9]{6}-[a-f0-9]{12}")
SOURCE_TYPES = {"molten_pool": ("video", "zlib_rgb8"),
                "thermal": ("thermal_field", "zlib_u16_temp"),
                "sensors": ("telemetry", "raw_binary")}
CLOCKS = ("arc_anchor", "mono_rel", "wall", "degraded", "pose_anchor")
STATES = ("ACQUIRING", "COLLECTED", "ANALYZED", "PROPOSED", "CLOSED")
FLAGS = ("PARTIAL", "STALE", "NEEDS_REVIEW")
SourceId = Literal["molten_pool", "thermal", "sensors"]
Encoding = Literal["zlib_rgb8", "zlib_u16_temp", "raw_binary"]


def new_run_id():
    # Same format as agents.models, without importing the workflow engine.
    return datetime.now().strftime("RUN-%Y%m%d-%H%M%S-")+uuid4().hex[:12]


def require_run_id(value):
    if not isinstance(value, str) or not RUN_PATTERN.fullmatch(value):
        raise ValueError("无效的 DAQ Run 编号")
    return value


def require_digest(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("无效的 SHA-256")
    return value


def _key(value):
    if not isinstance(value, str) or not re.fullmatch("[a-zA-Z0-9_-]{1,64}", value):
        raise ValueError("无效的工程、工步或焊缝编号")


def _uint(value, maximum=2**63-1):
    if type(value) is not int or not 0 <= value <= maximum:
        raise ValueError("整数越界")


def _finite(*values):
    if not all(type(v) in (int, float) and isfinite(v) for v in values):
        raise ValueError("参数必须为有限数值")


def _simulated(value):
    if value is not True:
        raise ValueError("首版仅支持离线仿真")


def validate_primary_key(run_id, key, is_null):
    if (not isinstance(key, dict) or set(key) != {"project_id", "setup_id", "weld_id", "pass_index", "run_id"}
            or key["run_id"] != require_run_id(run_id) or type(is_null) is not bool
            or is_null and key["setup_id"] != "default"):
        raise ValueError("DAQ 主键或默认工步标记无效")
    for field in ("project_id", "setup_id", "weld_id"):
        _key(key[field])
    _uint(key["pass_index"])


@dataclass(frozen=True)
class SegmentAnchor:
    project_id: str
    setup_id: str
    weld_id: str
    pass_index: int
    seam_length_mm: float
    nominal_speed_mm_s: float
    arc_on_mono_ns: int | None
    active_setup_id_null: bool = False

    def __post_init__(self):
        for value in (self.project_id, self.setup_id, self.weld_id):
            _key(value)
        _uint(self.pass_index)
        _finite(self.seam_length_mm, self.nominal_speed_mm_s)
        if self.seam_length_mm < 0 or self.nominal_speed_mm_s <= 0:
            raise ValueError("无效的长度或名义焊速")
        if self.arc_on_mono_ns is not None:
            _uint(self.arc_on_mono_ns)
        if type(self.active_setup_id_null) is not bool or self.active_setup_id_null and self.setup_id != "default":
            raise ValueError("默认工步标记冲突")

    @classmethod
    def from_project(cls, project, weld, segment, arc_on_mono_ns=None):
        if segment.phase != "weld" or segment.weld_id != weld.id or weld not in project.welds:
            raise ValueError("程序段与焊缝不匹配")
        name = segment.process or weld.settings["weld_process"]
        proc = next(p for p in project.settings if p.kind == "weld_process" and p.name == name)
        index = segment.pass_index or 0
        spec = proc.passes[index] if proc.passes else None
        speed = (spec and spec.speed_mm_s) or segment.speed_mm_s
        setup = project.active_setup_id
        return cls(project.ensure_project_id(), "default" if setup is None else setup, weld.id,
                   index, weld.length, speed, arc_on_mono_ns, setup is None)

    @property
    def motion(self):
        """Constant-speed approximation for 1 Hz window coordinates."""
        return self.nominal_speed_mm_s, self.seam_length_mm, self.arc_on_mono_ns

    def primary_key(self, run_id):
        return dict(project_id=self.project_id, setup_id=self.setup_id, weld_id=self.weld_id,
                    pass_index=self.pass_index, run_id=require_run_id(run_id))


@dataclass(frozen=True)
class SourceConfig:
    source_id: SourceId
    kind: Literal["video", "thermal_field", "telemetry"]
    rate_hz: float
    byte_seal: int
    time_seal_s: float
    ring_bytes: int
    encoding: Encoding
    scale_offset: tuple[float, float] = (1., 0.)
    simulated: bool = True

    def __post_init__(self):
        _simulated(self.simulated)
        if SOURCE_TYPES.get(self.source_id) != (self.kind, self.encoding):
            raise ValueError("数据源、类型与编码不匹配")
        _uint(self.byte_seal, 16_000_000)
        _uint(self.ring_bytes)
        scale, offset = self.scale_offset
        _finite(self.rate_hz, self.time_seal_s, scale, offset)
        if min(self.rate_hz, self.byte_seal, self.time_seal_s, self.ring_bytes, scale) <= 0:
            raise ValueError("频率、容量、时间和标定比例必须为正")
        object.__setattr__(self, "scale_offset", (scale, offset))


@dataclass(frozen=True)
class FrameRecord:
    source_id: SourceId
    t_mono_ns: int
    t_wall_ns: int | None
    s_arc_mm: float | None
    clock_source: Literal["arc_anchor", "mono_rel", "wall", "degraded", "pose_anchor"]
    encoding: Encoding
    payload: bytes

    def __post_init__(self):
        _uint(self.t_mono_ns)
        if self.t_wall_ns is not None:
            _uint(self.t_wall_ns)
        if self.s_arc_mm is not None:
            _finite(self.s_arc_mm)
        if (self.clock_source not in CLOCKS or self.source_id not in SOURCE_TYPES
                or SOURCE_TYPES[self.source_id][1] != self.encoding
                or not isinstance(self.payload, bytes) or not self.payload):
            raise ValueError("无效的源帧")


@dataclass(frozen=True)
class HealthSnapshot:
    source_id: SourceId
    state: Literal["idle", "running", "degraded", "stopped", "error"]
    ring_depth_bytes: int
    flush_queue_depth: int
    drop_count: int
    disk_used_pct: float
    last_error: str | None
    ts_mono_ns: int

    def __post_init__(self):
        if self.source_id not in SOURCE_TYPES or self.state not in ("idle", "running", "degraded", "stopped", "error"):
            raise ValueError("无效的探活状态")
        for value in (self.ring_depth_bytes, self.flush_queue_depth, self.drop_count, self.ts_mono_ns):
            _uint(value)
        _finite(self.disk_used_pct)


@dataclass(frozen=True)
class ChunkMeta:
    source_id: SourceId
    chunk_seq: int
    t_start_ns: int
    t_end_ns: int
    byte_len: int
    sha256: str
    n_records: int | None
    path: str

    def __post_init__(self):
        if self.source_id not in SOURCE_TYPES:
            raise ValueError("无效的数据源")
        _uint(self.chunk_seq, 999999)
        for value in (self.t_start_ns, self.t_end_ns, self.byte_len):
            _uint(value)
        if self.n_records is not None:
            _uint(self.n_records)
        require_digest(self.sha256)


@dataclass(frozen=True)
class DaqArtifactRef:
    run_id: str
    source_id: SourceId
    chunk_seq: int
    offset_range: tuple[int, int] | None = None

    def __post_init__(self):
        require_run_id(self.run_id)
        if self.source_id not in SOURCE_TYPES:
            raise ValueError("无效的数据源")
        _uint(self.chunk_seq, 999999)
        if self.offset_range is not None:
            a, b = self.offset_range
            _uint(a)
            _uint(b)
            if a >= b:
                raise ValueError("需要非空半开区间")
            object.__setattr__(self, "offset_range", (a, b))


@dataclass(frozen=True)
class RunManifest:
    run_id: str
    primary_key: dict
    active_setup_id_null: bool
    wps_snapshot_sha256: str
    chunks: tuple[ChunkMeta, ...]
    run_state: str
    flags: tuple[str, ...]
    simulated: bool
    created_mono_ns: int
    sealed_mono_ns: int

    def __post_init__(self):
        validate_primary_key(self.run_id, self.primary_key, self.active_setup_id_null)
        _simulated(self.simulated)
        if self.wps_snapshot_sha256 != "":
            require_digest(self.wps_snapshot_sha256)
        if self.run_state not in STATES or set(self.flags).difference(FLAGS):
            raise ValueError("无效的 Run 状态")
        _uint(self.created_mono_ns)
        _uint(self.sealed_mono_ns)
        object.__setattr__(self, "primary_key", self.primary_key.copy())
        object.__setattr__(self, "chunks", tuple(self.chunks))
        object.__setattr__(self, "flags", tuple(sorted(set(self.flags))))


@dataclass(frozen=True)
class RunSeal:
    manifest: RunManifest
    manifest_sha256: str

    def __post_init__(self):
        require_digest(self.manifest_sha256)


@dataclass(frozen=True)
class DashboardFrame:
    feed_id: str
    run_id: str
    ts_mono_ns: int
    simulated: bool
    disclaimer: str
    sources: dict
    health: tuple[HealthSnapshot, ...]

    def __post_init__(self):
        _simulated(self.simulated)


@dataclass(frozen=True)
class Suggestion:
    suggestion_id: str
    run_id: str
    param_path: str
    current_value: float
    proposed_value: float
    unit: str
    rationale: str
    evidence_refs: tuple[DaqArtifactRef, ...]
    wps_snapshot_sha256: str
    simulated: bool
    state: str
    created_mono_ns: int

    def __post_init__(self):
        _simulated(self.simulated)
        require_run_id(self.run_id)
        require_digest(self.wps_snapshot_sha256)
        _finite(self.current_value, self.proposed_value)
        _uint(self.created_mono_ns)
        if self.state not in ("proposed", "confirmed", "rejected", "deferred", "stale", "applied", "blocked"):
            raise ValueError("无效的建议状态")
        if any(ref.run_id != self.run_id for ref in self.evidence_refs):
            raise ValueError("证据必须属于同一 Run")
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))


@runtime_checkable
class DaqSource(Protocol):
    def configure(self, cfg: SourceConfig) -> None: ...
    def start(self, anchor: SegmentAnchor) -> None: ...
    def poll(self) -> tuple[FrameRecord, ...]: ...
    def health(self) -> HealthSnapshot: ...
    def stop(self) -> HealthSnapshot | None: ...


@runtime_checkable
class IngestPipeline(Protocol):
    def start_run(self, cfgs: tuple[SourceConfig, ...], anchor: SegmentAnchor,
                  wps_snapshot_sha256: str) -> str: ...
    def health(self) -> tuple[HealthSnapshot, ...]: ...
    def stop_run(self) -> RunSeal: ...


@runtime_checkable
class RunStore(Protocol):
    def open_run(self, run_id: str, primary_key: dict, *, active_setup_id_null: bool = False,
                 wps_snapshot_sha256: str = "", simulated: bool = True) -> None: ...
    def seal_chunk(self, run_id: str, meta: ChunkMeta) -> None: ...
    def recover(self, run_id: str) -> tuple[ChunkMeta, ...]: ...
    def finalize(self, run_id: str, *, flags: tuple[str, ...] = ()) -> tuple[RunManifest, str]: ...
    def load_manifest(self, run_id: str) -> RunManifest: ...


@runtime_checkable
class RunQuery(Protocol):
    def find_runs(self, project_id: str | None = None, setup_id: str | None = None,
                  weld_id: str | None = None, pass_index: int | None = None) -> tuple[RunManifest, ...]: ...
    def read_chunk(self, ref: DaqArtifactRef) -> bytes: ...
    def envelope_series(self, run_id: str, ch_no: int, t_from_ns: int,
                        t_to_ns: int) -> tuple[tuple[int, float, float, float], ...]: ...


@runtime_checkable
class DashboardFeed(Protocol):
    def subscribe(self, run_id: str, source_ids: tuple[str, ...]) -> str: ...
    def pull(self, feed_id: str, max_hz: int = 30) -> DashboardFrame | None: ...
    def unsubscribe(self, feed_id: str) -> None: ...
