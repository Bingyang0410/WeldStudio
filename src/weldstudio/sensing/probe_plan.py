"""Pure weld-specific touch/laser sensing plans. No Qt, VTK or UI imports."""
from dataclasses import dataclass
from weldstudio.correction.common import observability
import numpy as np

from weldstudio.core.models import WeldError
from weldstudio.correction.touch import TouchPoint, TouchProbePlan, plan_touch_points


@dataclass(frozen=True)
class WeldProbePoint:
    weld_id: str
    index: int
    xyz: tuple[float, float, float]
    normal: tuple[float, float, float]
    kind: str  # safe, contact, retract, laser
    backoff_mm: float = 15.0
    travel_mm: float = 40.0

    @property
    def target(self):
        return self.xyz

    @property
    def origin(self):
        return tuple(np.asarray(self.xyz) + np.asarray(self.normal) * self.backoff_mm)


@dataclass(frozen=True)
class WeldProbePlan:
    weld_id: str
    mode: str
    points: tuple[WeldProbePoint, ...]
    backoff_mm: float
    travel_mm: float

    @property
    def contact_points(self):
        return tuple(p for p in self.points if p.kind in ("contact", "laser"))

    @property
    def safe_points(self):
        return tuple(p for p in self.points if p.kind in ("safe", "retract"))

    def as_touch_plan(self, part_id, part_matrix=()):
        contacts = self.contact_points
        normals = [p.normal for p in contacts]
        rank, _ = observability(np.asarray([p.xyz for p in contacts]), np.asarray(normals))
        return TouchProbePlan(part_id, tuple(TouchPoint(p.xyz, p.normal, p.origin) for p in contacts),
                              self.backoff_mm, self.travel_mm, rank, int(np.linalg.matrix_rank(normals, tol=1e-6)), tuple(part_matrix))


def _targets(weld, count, part, geometry, backoff, travel, laser=False):
    path = np.array([p.xyz for p in weld.points])
    if part is not None and geometry is not None:
        source = plan_touch_points(part, geometry, backoff_mm=backoff, travel_mm=travel)
        # Prefer the closest observable surfaces. Keep independent constraints
        # even if the nearest face alone has many samples.
        from scipy.spatial import cKDTree
        tree = cKDTree(path[:1] if laser else path)
        ordered = sorted(source.points, key=lambda p: tree.query(p.target)[0])
        selected = []
        rank = 0
        for point in ordered:
            trial = selected+[point]
            normals = np.asarray([p.normal for p in trial])
            score = np.linalg.matrix_rank(normals, tol=1e-6)*10
            score += observability(np.asarray([p.target for p in trial]), normals)[0]
            if score > rank:
                selected.append(point)
                rank = score
            if len(selected) == count or rank == 36:
                break
        selected.extend(p for p in ordered if p not in selected and len(selected) < count)
        return [(p.target, p.normal) for p in selected]
    distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if distances[-1] <= 0:
        raise WeldError("ERR_SENSE", "焊缝长度无效")
    result = []
    for d in np.linspace(0., min(30., distances[-1]) if laser else distances[-1], count):
        idx = int(np.argmin(abs(distances-d)))
        result.append((tuple(np.interp(d, distances, col) for col in path.T),
                       weld.points[idx].approach_dir or weld.approach_dir))
    return result


def plan_weld_probe(weld, *, mode="contact", backoff_mm=15., travel_mm=40.,
                    count=12, collision_check=None, part=None, geometry=None, points=None):
    if mode not in ("contact", "laser", "both") or type(count) is not int or not 3 <= count <= 64:
        raise WeldError("ERR_SENSE", "寻位模式或点数无效")
    if not np.isfinite(travel_mm) or not 0 < backoff_mm < travel_mm:
        raise WeldError("ERR_SENSE", "退距须为正且小于触测行程")
    if points is not None:
        targets = [(p["xyz"], p["normal"]) for p in points]
    else:
        targets = _targets(weld, min(5, count) if mode == "laser" else count,
                           part, geometry, backoff_mm, travel_mm, mode == "laser")
        if mode == "both":
            targets = _targets(weld, 3, part, geometry, backoff_mm, travel_mm, True)+targets
    if not 3 <= len(targets) <= 64:
        raise WeldError("ERR_SENSE", "寻位序列需要 3–64 个点")
    contacts = []
    for i, (xyz, normal) in enumerate(targets):
        if not np.isfinite([xyz, normal]).all() or np.linalg.norm(normal) < 1.e-9:
            raise WeldError("ERR_SENSE", "寻位点或法向无效")
        kind = "laser" if mode == "laser" or mode == "both" and i < 3 else "contact"
        contacts.append(WeldProbePoint(weld.id, i, tuple(xyz), tuple(normal/np.linalg.norm(normal)),
                                       kind, backoff_mm, travel_mm))
    first, last = contacts[0], contacts[-1]
    start = WeldProbePoint(weld.id, -1, first.origin, first.normal, "safe", backoff_mm, travel_mm)
    end = WeldProbePoint(weld.id, len(contacts), last.origin, last.normal, "retract", backoff_mm, travel_mm)
    sequence = (start, *contacts, end)
    if collision_check:
        for point in sequence:
            if not collision_check(point):
                raise WeldError("ERR_TOUCH_COLLISION", f"寻位点 {point.index} 未通过碰撞检查")
    return WeldProbePlan(weld.id, mode, sequence, backoff_mm, travel_mm)


def sensing_block(plan):
    return dict(mode=plan.mode, enabled=True, backoff_mm=plan.backoff_mm, travel_mm=plan.travel_mm,
                points=[dict(xyz=p.xyz, normal=p.normal) for p in plan.contact_points])


def bound_plan(weld):
    block = weld.sensing
    if not block or not block.get("enabled", True):
        return None
    return plan_weld_probe(weld, **{k: v for k, v in block.items() if k != "enabled"})
