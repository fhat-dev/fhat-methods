# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Check a scaled-down analytic counterpart to the antiderivative problem in Lu et al., arXiv v3, section 4.1.1."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from antiderivative import ERROR_LIMIT, SENSORS, antiderivative, experiment


if __name__ == "__main__":
    # Unit forcing integrates to 1 at the right endpoint, and x**2 to 1/3.
    np.testing.assert_allclose(antiderivative(np.eye(3), np.array([1.])), [[1], [0.5], [1/3]])
    error = experiment()
    print(f"Held-out inputs and queries: relative L2 = {error:.6f}")
    assert error < ERROR_LIMIT, error
    # No branch on these sensors can distinguish zero from this unseen polynomial.
    nodal_product = np.polynomial.Polynomial.fromroots(SENSORS)
    np.testing.assert_allclose(nodal_product(SENSORS), 0, atol=2e-15, rtol=0)
    assert abs(nodal_product.integ()(0.25) - nodal_product.integ()(0.)) > 1e-6
    print("PASS fixed sensors can miss inputs with different integrals")
