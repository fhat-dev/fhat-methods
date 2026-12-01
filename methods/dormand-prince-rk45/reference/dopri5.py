# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Dormand–Prince RK5(4)7M with a quartic continuous extension.

dormand-prince-rk45 v0.2.0, Dormand & Prince (1980), Shampine (1986)
"""

from dataclasses import dataclass
from math import hypot, isfinite, sqrt

# Row 7 gives both the stage-7 state and the fifth-order endpoint.
C = (0, 1/5, 3/10, 4/5, 8/9, 1, 1)
A = (
    (),
    (1/5,),
    (3/40, 9/40),
    (44/45, -56/15, 32/9),
    (19372/6561, -25360/2187, 64448/6561, -212/729),
    (9017/3168, -355/33, 46732/5247, 49/176, -5103/18656),
    (35/384, 0, 500/1113, 125/192, -2187/6784, 11/84),
)
B5 = (*A[-1], 0)
B4 = (5179/57600, 0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40)
ERROR = tuple(a - b for a, b in zip(B5, B4))

# Shampine's quartic, written as endpoint Hermite plus a quartic correction.
D = (-12715105075/11282082432, 0, 87487479700/32700410799,
     -10690763975/1880347072, 701980252875/199316789632, -1453857185/822651844,
     69997945/29380423)


def _derivative(fun, t, y):
    value = tuple(fun(t, y))
    if len(value) != len(y):
        raise ValueError("fun must return one derivative per state component")
    return value


def _increment(h, weights, stages):
    increments = []
    for column in zip(*stages, strict=True):
        total = 0.0
        for weight, slope in zip(weights, column, strict=True):
            total += weight * slope
        increments.append(h * total)
    return tuple(increments)


@dataclass(frozen=True)
class Trial:
    y5: tuple
    y4: tuple
    error: tuple
    stages: tuple

    def sample(self, y, h, theta):
        """Evaluate at t + theta*h, with 0 <= theta <= 1."""
        if not 0 <= theta <= 1:
            raise ValueError("dense output is defined inside the step")
        if theta == 0:
            return tuple(y)
        if theta == 1:
            return self.y5
        u = 1 - theta
        return tuple(
            start + theta**2 * (3 - 2*theta) * (end - start)
            + h * theta * u * (u*k1 - theta*k7)
            + (theta*u)**2 * correction
            for start, end, k1, k7, correction in zip(
                y, self.y5, self.stages[0], self.stages[-1], _increment(h, D, self.stages), strict=True
            )
        )


def step(fun, t, y, h, *, first=None):
    """Compute one signed trial of size h, with no tolerance test."""
    y = tuple(y)
    stages = [_derivative(fun, t, y) if first is None else first]
    for c, row in zip(C[1:], A[1:], strict=True):
        stage_y = tuple(a + b for a, b in zip(y, _increment(h, row, stages), strict=True))
        stages.append(_derivative(fun, t + c*h, stage_y))
    y4 = tuple(a + b for a, b in zip(y, _increment(h, B4, stages), strict=True))
    return Trial(stage_y, y4, _increment(h, ERROR, stages), tuple(stages))


@dataclass(frozen=True)
class Solution:
    times: tuple      # Initial endpoint and all accepted step endpoints.
    values: tuple     # Values at output_times, in the requested order.
    rejected: int


def solve(fun, t0, y0, t_end, first_step, rtol, atol, output_times, *, max_trials=100_000):
    """Integrate with a positive initial step magnitude and ordered output times."""
    y = tuple(y0)
    requests = tuple(output_times)
    if not y or not all(map(isfinite, (*y, t0, t_end, first_step, rtol))) or first_step <= 0 or rtol < 0:
        raise ValueError("need finite initial data, first_step > 0 and rtol >= 0")
    absolute = (atol,) * len(y) if isinstance(atol, (int, float)) else tuple(atol)
    if len(absolute) != len(y) or any(not isfinite(a) or a <= 0 for a in absolute):
        raise ValueError("atol must supply a positive finite scale per component")
    direction = 1 if t_end >= t0 else -1
    lower, upper = sorted((t0, t_end))
    if (any(not lower <= s <= upper for s in requests)
            or any(direction*(b - a) < 0 for a, b in zip(requests, requests[1:]))):
        raise ValueError("output times must be in the interval and in integration order")
    if t0 == t_end:
        return Solution((t0,), (y,) * len(requests), 0)

    t, magnitude, k1 = t0, first_step, _derivative(fun, t0, y)
    times, values, rejected = [t0], [], 0
    retry = False
    for _ in range(max_trials):
        left = abs(t_end - t)
        next_t = t_end if magnitude >= left else t + direction*magnitude
        h = next_t - t
        if h == 0:
            raise RuntimeError("step is too small to advance time")
        trial = step(fun, t, y, h, first=k1)
        ratios = [error / (a + rtol*max(abs(old), abs(new)))
                  for error, a, old, new in zip(trial.error, absolute, y, trial.y5, strict=True)]
        norm = hypot(*ratios) / sqrt(len(y))
        if not all(map(isfinite, (*trial.y5, norm))):
            norm = float("inf")
        factor = 5.0 if norm == 0 else max(0.2, min(5.0, 0.9*norm**(-0.2)))
        magnitude = abs(h) * factor
        if norm > 1:
            rejected += 1
            retry = True
            continue
        while len(values) < len(requests) and direction*(requests[len(values)] - next_t) <= 0:
            theta = (requests[len(values)] - t) / h
            values.append(trial.sample(y, h, theta))
        t, y, k1 = next_t, trial.y5, trial.stages[-1]
        times.append(t)
        if t == t_end:
            return Solution(tuple(times), tuple(values), rejected)
        if retry:
            magnitude = min(magnitude, abs(h))
            retry = False
    raise RuntimeError("maximum number of trial steps exceeded")
