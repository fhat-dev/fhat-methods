# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check the linear stability function and symplecticity on a nonlinear map."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "reference"), str(ROOT / "checks")]
from implicit_midpoint import step
from check_port import convergence, problem, quadratic, symmetry


def stability():
    for z in (-1+0j, -1000+0j, 100j, -2+100j):
        a, b = z.real, z.imag

        def rhs(t, y):
            return a*y[0] - b*y[1], b*y[0] + a*y[1]

        actual = complex(*step(rhs, lambda t, y: ((a, -b), (b, a)), 0, (1, 0), 1))
        expected = (1 + z/2) / (1 - z/2)
        assert abs(actual - expected) < 1e-12 and abs(actual) <= 1 + 1e-12
        print(f"PASS R({z}) matches the Cayley factor, |R|={abs(actual):.6f}")


def symplecticity():
    fun, jac = problem("hamiltonian")
    eps = 1e-5
    # In canonical dimension two, preserving the two-form is det(D step) = 1.
    columns = []
    for dq, dp in ((eps, 0), (0, eps)):
        plus = step(fun, jac, 0, (0.6 + dq, -0.7 + dp), 0.4)
        minus = step(fun, jac, 0, (0.6 - dq, -0.7 - dp), 0.4)
        columns.append([(a-b)/(2*eps) for a, b in zip(plus, minus, strict=True)])
    (a, b), (c, d) = columns
    gap = abs(a*d - b*c - 1)
    assert gap < 1e-8
    print(f"PASS nonlinear canonical map determinant residual {gap:.2e}")


if __name__ == "__main__":
    for check in (convergence, quadratic, symmetry):
        ok, detail = check(step)
        assert ok, detail
        print(f"PASS {detail}")
    stability()
    symplecticity()
