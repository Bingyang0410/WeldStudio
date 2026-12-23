"""Shared, endpoint-exact station spacing for planning, RRT validation and playback."""
from math import ceil

import numpy as np


def blend(a, b, fraction):
    if fraction == 0.:
        return tuple(a)
    if fraction == 1.:
        return tuple(b)
    return tuple((np.array(a)*(1-fraction)+np.array(b)*fraction).tolist())


def motion(q0, q1, axes0, axes1, max_step, speed):
    """Yield the stations after the start, including the endpoint. Linear axes use mm."""
    def distance(a, b):
        return float(np.max(np.abs(np.subtract(a, b))))

    travel = max([distance(q0, q1)] + [distance(axes0[k], v) for k, v in axes1.items()])
    count = max(1, ceil(travel/max_step))
    for i in range(1, count+1):
        u = i/count
        yield (blend(q0, q1, u), {k: blend(axes0[k], v, u) for k, v in axes1.items()},
               travel/speed/count)
