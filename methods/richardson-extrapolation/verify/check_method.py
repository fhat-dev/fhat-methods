# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify leading-term cancellation for a model and a real discretization."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "reference"), str(ROOT / "checks")]
import richardson
from check_port import convergence


if __name__ == "__main__":
    # For A(h) = A + C*h**p the extrapolation is exact up to rounding.
    for p, ratio, sign in ((1, 2, 1), (2, 3, -1), (1.5, 4, -1), (0.5, 9, 1)):
        exact, h = -1.75, 0.25
        coarse, middle, fine = (exact + sign*3*(h/ratio**i)**p for i in range(3))
        observed = richardson.observed_order(coarse, middle, fine, ratio)
        estimate, error = richardson.extrapolate(middle, fine, ratio, observed)
        assert abs(observed - p) < 2e-12
        assert abs(estimate - exact) < 2e-13 and abs(error - (fine - exact)) < 2e-13
        print(f"PASS pure power, p={p:g}, ratio={ratio:g}: leading term and signed error recovered")

    ok, detail = convergence(richardson)
    assert ok, detail
    print(f"PASS trapezoid applied to exp(x): {detail}")

    # A near-unit refinement ratio must use expm1, rather than subtract
    # nearly equal floats after computing r**p.
    ratio = 1 + 2**-40
    order = 0.125
    estimate, error = richardson.extrapolate(-2**-43, 0, ratio, order)
    assert abs(estimate - 1) < 1e-12 and error == -estimate
    print("PASS known fractional order with a nearly unit ratio")
