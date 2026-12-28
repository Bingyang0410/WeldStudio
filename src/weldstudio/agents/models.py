"""JSON-only workflow records. Never persist CAD, native geometry, credentials or executable objects."""
from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime
from enum import StrEnum
from typing import Literal, get_args, get_origin, get_type_hints
from uuid import uuid4

import numpy as np


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def new_run_id():
    return datetime.now().strftime("RUN-%Y%m%d-%H%M%S-")+uuid4().hex[:12]


class StepStatus(StrEnum):
    AWAITING_REVIEW = "awaiting_review"
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    WARNING = "warning"
    FAILED = "failed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"


Role = Literal["decision", "control", "atomic"]
Kind = Literal["json", "report", "program", "chart_data", "log"]
Verdict = Literal["放行", "复检", "异常"]


def _plain(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, StrEnum):
        return value.value
    return value


def _decode(t, value):
    origin, args = get_origin(t), get_args(t)
    if origin is Literal and value not in args:
        raise ValueError(f"枚举值无效 {value}")
    if t is StepStatus:
        return StepStatus(value)
    if is_dataclass(t):
        return t.from_dict(value)
    if origin in (list, tuple) and args:
        if not isinstance(value, (list, tuple)):
            raise ValueError("预期为列表")
        return origin(_decode(args[0], v) for v in value)
    if origin is dict and args:
        return {k: _decode(args[1], v) for k, v in value.items()}
    return value


class Record:
    def to_dict(self):
        return _plain(asdict(self))

    @classmethod
    def from_dict(cls, data):
        hints = get_type_hints(cls)
        if not isinstance(data, dict) or data.keys() != hints.keys():
            raise ValueError(f"{cls.__name__} 字段不完整或存在未知字段")
        return cls(**{k: _decode(hints[k], v) for k, v in data.items()})


@dataclass(frozen=True)
class AgentSpec(Record):
    id: str
    code: str
    name: str
    role_type: Role
    description: str
    deps: tuple[str, ...] = ()
    parallel_group: str | None = None
    optional: bool = False


@dataclass(frozen=True)
class ArtifactRef(Record):
    label: str
    path: str
    kind: Kind
    size_bytes: int
    sha256: str


@dataclass
class StepTiming(Record):
    read_ms: float = 0.
    exec_ms: float = 0.
    archive_ms: float = 0.
    total_ms: float = 0.


@dataclass
class SubStep(Record):
    title: str
    status: StepStatus
    tool_name: str
    detail: str = ""
    duration_ms: float = 0.


@dataclass
class AgentStepResult(Record):
    agent_id: str
    code: str
    name: str
    role_type: Role
    status: StepStatus = StepStatus.PENDING
    started_at: str | None = None
    finished_at: str | None = None
    timing: StepTiming = field(default_factory=StepTiming)
    summary: str = ""
    # Auditable facts, rule outcomes and limits of the underlying engineering checks.
    reasoning_trace: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    inputs: list[str] = field(default_factory=list)
    outputs: list[ArtifactRef] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    substeps: list[SubStep] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, dict):
            data = {"substeps": [], **data}
        return super().from_dict(data)


@dataclass
class WeldLineage(Record):
    weld_id: str
    weld_name: str
    setup_id: str | None = None
    position: str | None = None
    length_mm: float = 0.
    robot_id: str | None = None
    external_axis_summary: dict = field(default_factory=dict)
    process_name: str | None = None
    current_a: float | None = None
    voltage_v: float | None = None
    travel_speed_mm_s: float | None = None
    heat_input_kj_mm: float | None = None
    pass_count: int | None = None
    thickness_source: str | None = None
    plan_status: str = "NOT_CHECKED"
    collision_count: int | None = None
    min_dual_clearance_mm: float | None = None
    exported_files: list[str] = field(default_factory=list)
    verdict: Verdict = "复检"
    verdict_reasons: list[str] = field(default_factory=list)
    step_refs: dict[str, str] = field(default_factory=dict)
    simulation: dict = field(default_factory=dict)
    reviews: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data):
        # Pre-12d archives have no simulation payload. Keep every other field strict.
        if isinstance(data, dict):
            data = {"simulation": {}, "reviews": [], **data}
        return super().from_dict(data)

    @property
    def groove_angle_deg(self):
        return self.simulation.get("groove_angle_deg")

    @property
    def root_error_mm(self):
        return self.simulation.get("root_error_mm")

    @property
    def penetration_mm(self):
        return self.simulation.get("penetration_mm")


CORE_KEYS = ("supervise", "analyze", "identify", "register", "sequence", "assign", "recommend", "solve", "publish")
FULL_KEYS = ("supervise", "analyze", "coarse", "register", "identify", "laser", "sequence", "assign",
             "recommend", "thermal", "solve", "publish")


@dataclass(frozen=True)
class WorkflowPlan(Record):
    workstation_kind: str
    target_brand: str
    steps: tuple[AgentSpec, ...]
    step_order: tuple[str, ...]

    @property
    def profile(self):
        return "full_12" if len(self.steps) == len(FULL_KEYS) else "core_8"

    @property
    def keys(self):
        return FULL_KEYS if self.profile == "full_12" else CORE_KEYS

    def code(self, key):
        return self.step_order[self.keys.index(key)]


@dataclass
class WorkflowRun(Record):
    plan: WorkflowPlan
    workstation_kind: str
    target_brand: str
    step_order: tuple[str, ...]
    steps: dict[str, AgentStepResult]
    run_id: str = field(default_factory=new_run_id)
    status: StepStatus = StepStatus.PENDING
    started_at: str = field(default_factory=timestamp)
    finished_at: str | None = None
    lineage: list[WeldLineage] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    safety_disclaimers: list[str] = field(default_factory=lambda: [
        "离线离散仿真，仅对本次激活工步和已采样轨迹有效，未验证连续扫掠、装夹与实体控制器联锁。",
        "放行仅指通过本次离线复验。现场须复核 WPS、坐标系、标定及安全条件，严禁直接上机。",
    ])

    title: str = ""
    execution_mode: str = "auto"
    reviews: list[dict] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, dict):
            data = {"title": "", "execution_mode": "auto", "reviews": [], **data}
        return super().from_dict(data)

    @property
    def profile(self):
        return self.plan.profile

    def node(self, key):
        return self.steps[self.plan.code(key)]


Risk = Literal["safe", "modify", "destructive"]


@dataclass(frozen=True)
class AgentAction(Record):
    tool: str
    params: dict
    risk: Risk
    summary: str


@dataclass(frozen=True)
class ActionPlan(Record):
    plan_id: str
    raw_instruction: str
    source: Literal["strata_llm", "offline_parser"]
    reasoning: str
    actions: list[AgentAction]
    risk_level: Risk
    preview_lines: list[str]
    blocked_reasons: list[str] = field(default_factory=list)


@dataclass
class ActionResult(Record):
    ok: bool
    executed_actions: list[AgentAction] = field(default_factory=list)
    receipt_lines: list[str] = field(default_factory=list)
    undo_available: bool = False
    undo_token: str | None = None
    error: str | None = None


@dataclass
class WeldReviewDecision(Record):
    enabled_weld_ids: list[str]
    flipped_weld_ids: list[str] = field(default_factory=list)
    deleted_weld_ids: list[str] = field(default_factory=list)
    angle_updates: dict = field(default_factory=dict)
