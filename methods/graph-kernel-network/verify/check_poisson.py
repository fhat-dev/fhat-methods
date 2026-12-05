# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Check a scaled analytic version of Li et al.'s Green function experiment."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from poisson_kernel import ERROR_LIMIT, design, experiment, mesh


if __name__ == "__main__":
    coefficients, error = experiment()
    np.testing.assert_allclose(coefficients, [1., -1., -1.], atol=ERROR_LIMIT, rtol=0)
    assert error < ERROR_LIMIT, error
    print(f"PASS fitted Green kernel, held-out graph and forcing: max error = {error:.2e}")

    # At the midpoint the source's explicit Green kernel is 1/4 at its peak,
    # and integrating it against f=1 yields u(1/2)=1/8.
    x = 0.5
    peak = [x, 0., x*x] @ coefficients
    assert abs(peak - 0.25) < ERROR_LIMIT
    nodes, weights = mesh([0.1, 0.3, 0.63], np.array([x]))
    row = design(nodes, weights, 0)[-1]
    assert abs(row @ coefficients - 0.125) < ERROR_LIMIT
    assert abs(row @ coefficients * 2 - 0.125) > 0.1
    print("PASS kernel peak and analytic midpoint value, with a quadrature mass counterexample")
