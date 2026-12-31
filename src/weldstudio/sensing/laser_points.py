"""Laser/structured-light calibration point plans near a weld."""
from dataclasses import dataclass
from weldstudio.core.models import WeldError
from .probe_plan import WeldProbePoint, plan_weld_probe


@dataclass(frozen=True)
class LaserPointPlan:
    weld_id: str
    points: tuple[WeldProbePoint, ...]
    backoff_mm: float
    travel_mm: float
    mode: str = "laser"

    @property
    def sensing_points(self):
        return self.points


def plan_laser_points(weld, *, count=3, backoff_mm=20.0, travel_mm=60.0, collision_check=None,
                      part=None, geometry=None):
    if type(count) is not int or not 3 <= count <= 5:
        raise WeldError("ERR_TOUCH", "激光标定点数应为 3 到 5")
    sequence = plan_weld_probe(weld, mode="laser", count=count, backoff_mm=backoff_mm, travel_mm=travel_mm,
                               part=part, geometry=geometry, collision_check=collision_check)
    return LaserPointPlan(weld.id, sequence.contact_points, backoff_mm, travel_mm)
