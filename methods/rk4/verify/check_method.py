# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify fourth-order accuracy, staging and the linear stability polynomial."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "reference"), str(ROOT / "checks")]
from rk4 import integrate, step
from check_port import convergence


if __name__ == "__main__":
    ok, detail = convergence(step)
    assert ok, detail
    print(f"PASS forced oscillator {detail}")

    calls = []

    def rhs(t, y):
        calls.append((t, y[0]))
        return (y[0],)

    samples = list(integrate(rhs, 0.25, [1.0], 0.125, 10))
    assert len(calls) == 40 and len(samples) == 11
    assert [t for t, _ in calls[:4]] == [0.25, 0.3125, 0.3125, 0.375]
    assert calls[1][1] != calls[2][1]
    print("PASS four calls per step at the required times and distinct midpoint states")

    for z in (-2+0j, -3+0j, 2j, 3j):
        a, b = z.real, z.imag
        y = step(lambda t, y: (a*y[0] - b*y[1], b*y[0] + a*y[1]), 0, (1, 0), 1)
        polynomial = sum(z**k / math.factorial(k) for k in range(5))
        assert abs(complex(*y) - polynomial) < 1e-13
        print(f"PASS R({z}) matches the fourth-degree Taylor polynomial")
