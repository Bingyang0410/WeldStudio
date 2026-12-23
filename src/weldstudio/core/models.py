"""Plain project data. All coordinates in mm, angles in degrees, matrices row-major."""
from dataclasses import dataclass, field
from math import dist, hypot
from uuid import uuid4

KINDS = ("weld_process", "calibration", "robot_positioner", "workpiece_positioner")
DEFAULT = "默认"
Vec = tuple[float, float, float]
IDENTITY = (1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.)


class WeldError(ValueError):
    def __init__(self, code, detail):
        self.code = code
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

    @property
    def length(self):
        return sum(dist(a.xyz, b.xyz) for a, b in zip(self.points, self.points[1:]))

    def flip(self):
        self.points.reverse()
        for p in self.points:
            p.direction = tuple(-x for x in p.direction)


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
class Project:
    name: str = "未命名工程"
    parts: list[Workpiece] = field(default_factory=list)
    welds: list[WeldSeam] = field(default_factory=list)
    settings: list[WeldProcess] = field(default_factory=lambda: [WeldProcess(kind=k) for k in KINDS])
    cell: RobotCell = field(default_factory=RobotCell)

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
class CollisionSample:
    index: int
    xyz: Vec
    distance_mm: float
    matrix: tuple[float, ...]
    hits: tuple[str, ...]


@dataclass
class CollisionReport:
    weld_id: str
    samples: list[CollisionSample]

    @property
    def conflicts(self):
        return [s for s in self.samples if s.hits]

    @property
    def status(self):
        return "COLLISION" if self.conflicts else "CLEAR"
