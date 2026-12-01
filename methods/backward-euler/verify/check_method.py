# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check first order and the A- and L-stable linear amplification factor."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "reference"), str(ROOT / "checks")]
from backward_euler import integrate, step
from check_port import convergence, damping


if __name__ == "__main__":
    for check in (convergence, damping):
        ok, detail = check(step)
        assert ok, detail
        print(f"PASS {detail}")

    for z in (-1+0j, -1e6+0j, 100j, -2+100j):
        a, b = z.real, z.imag

        def rhs(t, y):
            return a*y[0] - b*y[1], b*y[0] + a*y[1]

        actual = complex(*step(rhs, lambda t, y: ((a, -b), (b, a)), 0, (1, 0), 1))
        expected = 1 / (1 - z)
        assert abs(actual - expected) < 1e-12 and abs(actual) < 1
        print(f"PASS R({z})={actual}, |R|={abs(actual):.3g}")
    assert abs(actual) < 0.02

    # Hairer & Lubich, Fig. 1: y'=-50(y-cos(t)), y(0)=0.
    # Use its exact discrete recurrence as an independent reference for each step.
    h = 0.1
    expected = 0.0
    for i, (t, (y,)) in enumerate(integrate(lambda t, y: (-50*(y[0] - math.cos(t)),),
                                           lambda t, y: ((-50,),), 0, (0,), h, 10)):
        if i:
            expected = (expected + 50*h*math.cos(t)) / (1 + 50*h)
        assert abs(y - expected) < 2e-13
    print(f"PASS published forced decay on ten steps, y(1)={y:.6f}")
