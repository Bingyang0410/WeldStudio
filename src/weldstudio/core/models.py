"""Pure project data, independent of the viewer, solver and storage backends.

T_a_b maps column vectors in b into a. Matrices are right-handed rigid 4x4,
flattened row-major. World = workpiece world, base = robot base, flange = tool
mount, TCP = torch tip. Convert URDF metres/radians once at model import.
All robot joint vectors follow base-to-flange movable-joint order (no fixed
joints); positioner axes are ordered from parent to child.
"""
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from math import dist, hypot
from typing import Literal
from uuid import uuid4

LENGTH_UNIT, ANGLE_UNIT = "mm", "deg"
TRANSFORM_CHAIN = "T_world_base · T_base_robot · … · T_flange_tcp"
PHASES = ("home", "approach", "weld", "retract", "transition", "park")

PE_COLLISION = "PE_COLLISION"
PE_JOINT_LIMIT = "PE_JOINT_LIMIT"
PE_JOINT_FLIP = "PE_JOINT_FLIP"
PE_JOINT_WRAP = "PE_JOINT_WRAP"
PE_IK_UNREACHABLE = "PE_IK_UNREACHABLE"
PE_IK_NO_CONVERGE = "PE_IK_NO_CONVERGE"
PE_NOT_CHECKED = "PE_NOT_CHECKED"
PE_SINGULARITY = "PE_SINGULARITY"
PE_CHAIN_UNSUPPORTED = "PE_CHAIN_UNSUPPORTED"
PE_URDF_INVALID = "PE_URDF_INVALID"
PE_CODES = frozenset({
    PE_COLLISION, PE_JOINT_LIMIT, PE_JOINT_FLIP, PE_JOINT_WRAP, PE_IK_UNREACHABLE,
    PE_IK_NO_CONVERGE, PE_NOT_CHECKED, PE_SINGULARITY, PE_CHAIN_UNSUPPORTED, PE_URDF_INVALID,
})

PE_ARM_INTERFERENCE = "PE_ARM_INTERFERENCE"
PE_SADDLE_GAP = "PE_SADDLE_GAP"
DUAL_PE_CODES = frozenset({PE_ARM_INTERFERENCE, PE_SADDLE_GAP})
ALL_PE_CODES = PE_CODES | DUAL_PE_CODES
SYNC_WAIT_PHASE = "sync_wait"
DUAL_PHASES = (*PHASES, SYNC_WAIT_PHASE)

KINDS = ("weld_process", "calibration", "robot_positioner", "workpiece_positioner")
DEFAULT = "默认"
Vec = tuple[float, float, float]
IDENTITY = (1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.)


class WeldError(ValueError):
    def __init__(self, code, detail):
        self.code = code
        self.detail = detail
        super().__init__(f"{code} · {detail}")


def uid():
    return uuid4().hex


def unit(v) -> Vec:
    n = hypot(*v)
    if not 1e-9 < n < float("inf"):
        raise WeldError("ERR_DIRECTION", "方向向量无效")
    return tuple(float(x / n) for x in v)


@dataclass
class Workpiece:
    name: str
    format: str
    data: bytes
    matrix: tuple[float, ...] = IDENTITY
    visible: bool = True
    id: str = field(default_factory=uid)


@dataclass
class WeldPoint:
    xyz: Vec
    direction: Vec
    groove_angle_deg: float = 90.
    approach_dir: Vec | None = None  # local bisector on a curved root


@dataclass
class WeldSeam:
    name: str
    points: list[WeldPoint]
    approach_dir: Vec = (0., 0., 1.)
    group: str = "G1"
    settings: dict[str, str] = field(default_factory=lambda: dict.fromkeys(KINDS, DEFAULT))
    work_angle_deg: float = 45.
    travel_angle_deg: float = 0.
    part_id: str | None = None
    id: str = field(default_factory=uid)

    part_ids: tuple[str, ...] = ()
    needs_recompute: bool = False
    enabled: bool = True
    robot_id: str | None = None  # Only explicit user choices persist. None follows the active strategy.
    sensing: dict | None = None

    def __post_init__(self):
        if not self.part_ids and self.part_id is not None:
            self.part_ids = (self.part_id,)
        if self.part_ids and self.part_id != self.part_ids[0]:
            raise WeldError("ERR_REFERENCE", "主部件必须是 part_ids 首项")

    @property
    def length(self):
        return sum(dist(a.xyz, b.xyz) for a, b in zip(self.points, self.points[1:]))

    def flip(self):
        self.points.reverse()
        for p in self.points:
            p.direction = tuple(-x for x in p.direction)


@dataclass(frozen=True)
class PassSpec:
    name: str
    lateral_offset_mm: float = 0.
    height_offset_mm: float = 0.
    work_angle_delta_deg: float = 0.
    travel_angle_delta_deg: float = 0.
    speed_mm_s: float | None = None
    voltage_v: float | None = None
    current_a: float | None = None
    weave: bool | None = None
    weave_width_mm: float = 0.
    weave_pattern: str = "zigzag"
    weave_frequency_hz: float = 1.5
    weave_dwell_s: float = 0.2
    weave_shape_mm: float = 0.


@dataclass
class WeldProcess:
    name: str = DEFAULT
    kind: str = "weld_process"
    voltage_v: float = 22.
    current_a: float = 160.
    speed_mm_s: float = 12.
    arc_start_s: float = 0.3
    arc_end_s: float = 0.5
    weave: bool = False
    passes: tuple[PassSpec, ...] = ()


@dataclass
class RobotCell:
    length_mm: float = 148.
    nozzle_radius_mm: float = 7.
    body_radius_mm: float = 16.
    stickout_clearance_mm: float = 16.
    work_angle_deg: float = 45.
    travel_angle_deg: float = 0.
    tcp_matrix: tuple[float, ...] = IDENTITY


@dataclass
class RobotModel:
    name: str
    urdf_file: str
    base_matrix: tuple[float, ...] = IDENTITY
    joint_zeros: tuple[float, ...] = ()
    id: str = field(default_factory=uid)


@dataclass
class PositionerAxis:
    kind: Literal["revolute", "prismatic"]
    axis_matrix: tuple[float, ...] = IDENTITY
    limit: tuple[float, float] = (-180., 180.)  # degrees for rotary, mm for linear
    home: float = 0.
    soft_limit: tuple[float, float] | None = None

    @property
    def operating_limit(self):
        if self.soft_limit is None:
            return self.limit
        return max(self.limit[0], self.soft_limit[0]), min(self.limit[1], self.soft_limit[1])


@dataclass
class Positioner:
    kind: Literal["turntable", "positioner_2axis", "linear_track"]
    placement: tuple[float, ...]
    parent: str | None = None  # robot base ID or world
    axes: list[PositionerAxis] = field(default_factory=list)
    id: str = field(default_factory=uid)
    name: str | None = None
    carries_robot: str | None = None
    min_saddle_gap_mm: float | None = None


@dataclass
class Fixture:
    name: str
    holds: tuple[str, ...]
    envelope: dict  # tagged JSON object: box, cylinder or mesh (not the held parts)
    placement: tuple[float, ...] = IDENTITY
    id: str = field(default_factory=uid)


@dataclass(frozen=True)
class AssetRecord:
    path: str
    size: int
    sha256: str


@dataclass
class ProgramSegment:
    phase: str
    weld_id: str | None = None
    joint_mode: Literal["ik", "explicit"] = "ik"
    joints: tuple[float, ...] = ()
    approach_mm: float = 30.
    speed_mm_s: float = 100.
    process: str | None = None
    id: str = field(default_factory=uid)
    pass_index: int | None = None  # zero-based within the bound process
    positioner_targets: dict[str, tuple[float, ...]] = field(default_factory=dict)  # weld dwell, deg
    positioner_motion: dict | None = None


@dataclass
class Program:
    robot_id: str
    segments: list[ProgramSegment]
    home_joints: tuple[float, ...]
    id: str = field(default_factory=uid)


@dataclass(frozen=True)
class CorrectionResult:
    offset_matrix: tuple[float, ...]
    method: Literal["manual", "touch", "icp"]
    confidence: float


@dataclass
class WeldSetup:
    """Absolute part poses and an ordered, exclusive set of welds for one clamping."""
    id: str
    name: str
    part_matrices: dict[str, tuple[float, ...]]
    weld_ids: list[str]
    flip_note: str = ""
    source: str = "auto"

    def __post_init__(self):
        from .schema import check_matrix
        import re
        def valid_key(value):
            return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", value)

        if (not valid_key(self.id)
                or not isinstance(self.name, str) or not self.name.strip() or len(self.name) > 256
                or self.source not in ("auto", "manual") or not isinstance(self.flip_note, str)
                or len(self.flip_note) > 2048 or not isinstance(self.part_matrices, dict)
                or not isinstance(self.weld_ids, (list, tuple))
                or not all(map(valid_key, self.part_matrices)) or not all(map(valid_key, self.weld_ids))):
            raise WeldError("ERR_SCHEMA", "工步编号、名称、来源或装夹信息无效")
        for matrix in self.part_matrices.values():
            check_matrix(matrix)
        self.part_matrices = {k: tuple(v) for k, v in self.part_matrices.items()}
        self.weld_ids = list(dict.fromkeys(self.weld_ids))


@dataclass
class Project:
    name: str = "未命名工程"
    parts: list[Workpiece] = field(default_factory=list)
    welds: list[WeldSeam] = field(default_factory=list)
    settings: list[WeldProcess] = field(default_factory=lambda: [WeldProcess(kind=k) for k in KINDS])
    cell: RobotCell = field(default_factory=RobotCell)
    robots: list[RobotModel] = field(default_factory=list)
    positioners: list[Positioner] = field(default_factory=list)
    fixtures: list[Fixture] = field(default_factory=list)
    programs: list[Program] = field(default_factory=list)
    assets: dict[str, bytes] = field(default_factory=dict)
    setups: list[WeldSetup] = field(default_factory=list)
    active_setup_id: str | None = None
    project_id: str | None = None
    daq_runs: list[dict[str, str]] = field(default_factory=list)

    def ensure_project_id(self):
        if self.project_id is None:
            self.project_id = uid()
        return self.project_id

    def attach_daq_run(self, seal):
        """Explicit attachment replaces the same reference in place, preserving order."""
        manifest = seal.manifest
        if self.project_id is None or manifest.primary_key["project_id"] != self.project_id:
            raise WeldError("ERR_REFERENCE", "采集记录不属于当前工程")
        links = {r["run_ref"]: r for r in self.daq_runs}
        links[manifest.run_id] = dict(run_ref=manifest.run_id, manifest_sha256=seal.manifest_sha256)
        self.daq_runs = list(links.values())

    @property
    def asset_records(self) -> list[AssetRecord]:
        """Derive the manifest from owned bytes, never retain stale checksums."""
        records = []
        for path, data in self.assets.items():
            if not isinstance(data, bytes) or not data:
                raise WeldError("ERR_ASSET_SIZE", str(path))
            records.append(AssetRecord(path, len(data), sha256(data).hexdigest()))
        return records

    def names(self, kind):
        return [s.name for s in self.settings if s.kind == kind]

    def change_setting(self, setting, new_name=None):
        if setting.name == DEFAULT and new_name != DEFAULT:
            raise WeldError("ERR_SETTING", "默认设置不可删除或更名")
        if new_name and new_name != setting.name and new_name in self.names(setting.kind):
            raise WeldError("ERR_SETTING", "同类名称已存在")
        for weld in self.welds:
            if weld.settings[setting.kind] == setting.name:
                weld.settings[setting.kind] = new_name or DEFAULT
        if new_name:
            setting.name = new_name
        else:
            self.settings.remove(setting)


@dataclass(frozen=True)
class Diagnostic:
    code: str
    detail: str | dict


@dataclass(frozen=True)
class CollisionSample:
    index: int
    xyz: Vec
    distance_mm: float
    matrix: tuple[float, ...]
    hits: tuple[str, ...]
    joints: tuple[float, ...] | None = None
    diagnostics: tuple[Diagnostic, ...] = ()

    @property
    def codes(self):
        codes = [d.code for d in self.diagnostics]
        if self.hits and PE_COLLISION not in codes:
            codes.append(PE_COLLISION)
        return tuple(codes)


@dataclass
class CollisionReport:
    weld_id: str
    samples: list[CollisionSample]

    @property
    def conflicts(self):
        return [s for s in self.samples if ({PE_COLLISION} | DUAL_PE_CODES).intersection(s.codes)]

    @property
    def code_counts(self):
        return dict(Counter(code for sample in self.samples for code in sample.codes))

    @property
    def status(self):
        counts = self.code_counts
        if counts.keys() & ({PE_COLLISION} | DUAL_PE_CODES):
            return "COLLISION"
        if not self.samples or counts.keys() & {PE_NOT_CHECKED, PE_IK_UNREACHABLE, PE_IK_NO_CONVERGE,
                                                PE_CHAIN_UNSUPPORTED, PE_URDF_INVALID}:
            return "NOT_CHECKED"
        return "WARNING" if counts else "CLEAR"
