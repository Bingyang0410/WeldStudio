"""Shared, endpoint-exact station spacing for planning, RRT validation and playback."""
from math import ceil

import numpy as np


def blend(a, b, fraction):
    if fraction == 0.:
        return tuple(a)
    if fraction == 1.:
        return tuple(b)
    return tuple(float(x)*(1-fraction)+float(y)*fraction for x, y in zip(a, b, strict=True))


def motion(q0, q1, axes0, axes1, max_step, speed, *, linear_axes=()):
    """Yield the stations after the start, including the endpoint. Linear axes use mm."""
    def distance(a, b):
        return float(np.max(np.abs(np.subtract(a, b))))

    if linear_axes:
        rotary, linear = distance(q0, q1), 0.
        for key, values in axes1.items():
            for j, end in enumerate(values):
                delta = abs(end-axes0[key][j])
                if (key, j) in linear_axes:
                    linear = max(linear, delta)
                else:
                    rotary = max(rotary, delta)
        count = max(1, ceil(rotary/max_step), ceil(linear/min(50., 10*max_step)))
        duration = max(rotary/speed, linear/500.)
    else:
        travel = max([distance(q0, q1)] + [distance(axes0[k], v) for k, v in axes1.items()])
        count = max(1, ceil(travel/max_step))
        duration = travel/speed
    for i in range(1, count+1):
        u = i/count
        # A stationary workpiece axis must agree exactly across independent arm grids.
        axes = {k: tuple(v) if tuple(axes0[k]) == tuple(v) else blend(axes0[k], v, u)
                for k, v in axes1.items()}
        yield blend(q0, q1, u), axes, duration/count
