# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check observed order and estimate the fine-grid quadrature error."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from richardson import extrapolate, observed_order


def trapezoid(n):
    return ((1 + math.e)/2 + math.fsum(math.exp(i/n) for i in range(1, n))) / n


if __name__ == "__main__":
    coarse, middle, fine = (trapezoid(n) for n in (8, 16, 32))
    observed = observed_order(coarse, middle, fine, 2)
    improved, signed_error = extrapolate(middle, fine, 2, 2)
    exact = math.expm1(1)
    print("Integral of exp(x) on [0,1], using 8, 16, 32 panels")
    print(f"Observed order: {observed:.5f}")
    print(f"Fine grid: {fine:.10f}")
    print(f"Estimated signed fine error: {signed_error:+.6e}")
    print(f"True signed fine error: {fine - exact:+.6e}")
    print(f"Extrapolated value: {improved:.10f}")
    print(f"Absolute extrapolated error: {abs(improved - exact):.3e}")
