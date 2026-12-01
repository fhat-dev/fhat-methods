# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Measure order, verify the error estimate and audit adaptive FSAL reuse."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from dopri5 import solve, step


def exponential(t, y):
    return (y[0],)


def verify_orders():
    global_errors, local_errors, embedded, dense_errors = [], [], [], []
    for n in (5, 10, 20, 40):
        h = 1 / n
        trial = step(exponential, 0.0, (1.0,), h)
        local_errors.append(abs(trial.y5[0] - math.exp(h)))
        embedded.append(abs(trial.error[0]))
        dense_errors.append(abs(trial.sample((1.0,), h, 0.37)[0] - math.exp(0.37*h)))
        y = (1.0,)
        for i in range(n):
            y = step(exponential, i*h, y, h).y5
        global_errors.append(abs(y[0] - math.e))
    for name, errors, lo, hi in (
        ("global endpoint", global_errors, 4.7, 5.2),
        ("local endpoint", local_errors, 5.7, 6.2),
        ("embedded estimate", embedded, 4.7, 5.2),
        ("local dense value", dense_errors, 4.7, 5.3),
    ):
        orders = [math.log2(a/b) for a, b in zip(errors, errors[1:])]
        assert all(lo < p < hi for p in orders), (name, orders, errors)
        print(f"PASS {name} orders: " + ", ".join(f"{p:.2f}" for p in orders))
    h = 0.025
    trial = step(exponential, 0.0, (1.0,), h)
    actual = trial.y4[0] - math.exp(h)
    assert 0.95 < -trial.error[0]/actual < 1.05
    print(f"PASS embedded estimate / fourth-order local error: {-trial.error[0]/actual:.3f}")


def verify_control():
    calls = 0

    def scaled(t, y):
        nonlocal calls
        calls += 1
        return (-y[0], 4*y[1])

    requests = (0, 0.129, 0.49, 0.92, 2)
    lo = solve(scaled, 0, (1.0, 1e-7), 2, 2, 1e-4, (1e-7, 1e-12), requests)
    calls = 0
    hi = solve(scaled, 0, (1.0, 1e-7), 2, 2, 1e-9, (1e-12, 1e-17), requests)
    assert hi.rejected > 0 and len(hi.times) > len(lo.times)
    assert calls == 1 + 6*(len(hi.times) - 1 + hi.rejected)
    assert hi.times[-1] == requests[-1]
    small_relative = max(abs(y[1]/(1e-7*math.exp(4*t)) - 1) for t, y in zip(requests, hi.values, strict=True))
    assert small_relative < 5e-9, small_relative
    print(f"PASS {hi.rejected} rejects and exact FSAL count {calls}; small-component relative error {small_relative:.2e}")


if __name__ == "__main__":
    verify_orders()
    verify_control()
