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


def heat_grid():
    """Dirichlet heat equation on 200 interior points, initialized in its first eigenmode."""
    n, h = 200, 0.1
    inv_dx_squared = (n + 1)**2
    angle = math.pi/(n + 1)
    initial = tuple(math.sin(angle*i) for i in range(1, n + 1))
    matrix = tuple(tuple(inv_dx_squared*(-2 if i == j else int(abs(i - j) == 1))
                         for j in range(n)) for i in range(n))

    def rhs(t, y):
        extended = (0, *y, 0)
        return tuple(inv_dx_squared*(a - 2*b + c)
                     for a, b, c in zip(extended[:-2], y, extended[2:], strict=True))

    y = step(rhs, lambda t, y: matrix, 0, initial, h)
    eigenvalue = -4*inv_dx_squared*math.sin(angle/2)**2
    gain = 1/(1 - h*eigenvalue)
    gap = max(abs(a - gain*b) for a, b in zip(y, initial, strict=True))
    assert gap < 2e-12, gap
    print(f"PASS 200-point heat grid at h=0.1, eigenmode error {gap:.2e}")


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

    # Use the problem from Hairer & Lubich, Fig. 1, with h=0.1 here.
    # Compare each step with the exact discrete recurrence.
    h = 0.1
    expected = 0.0
    for i, (t, (y,)) in enumerate(integrate(lambda t, y: (-50*(y[0] - math.cos(t)),),
                                           lambda t, y: ((-50,),), 0, (0,), h, 10)):
        if i:
            expected = (expected + 50*h*math.cos(t)) / (1 + 50*h)
        assert abs(y - expected) < 2e-13
    print(f"PASS forced decay recurrence with h=0.1 on the Fig. 1 problem, y(1)={y:.6f}")
    heat_grid()
