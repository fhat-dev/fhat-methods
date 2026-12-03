# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Recreate known-coefficient Beneš transition densities in Figure 2."""

import sys
from math import exp, fsum, tanh
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from benes import exact_density, normal_density
from dyngma import mixture_density, transition
from models import benes_model


def integrate(values, step):
    return step*(fsum(values)-(values[0]+values[-1])/2)


x0 = .5
spacing = .01
grid = [j*spacing for j in range(-1200, 1201)]
for lag in (1., 2.):
    components = transition([x0], lag, int(lag/.5), 2, *benes_model([1., 0.]))
    logpdf = mixture_density(components)
    truth = [exact_density(x0, y, lag) for y in grid]
    approximate = [exp(logpdf([y])) for y in grid]
    euler = [normal_density(y, x0+lag*tanh(x0), lag) for y in grid]
    error = integrate([abs(y-p) for y, p in zip(truth, approximate)], spacing)
    euler_error = integrate([abs(y-p) for y, p in zip(truth, euler)], spacing)
    assert abs(integrate(approximate, spacing)-1) < 1e-8
    assert error < min(.08, euler_error/4)
    print(f"lag {lag:.0f}, integrated absolute error {error:.5f}, Euler {euler_error:.5f}")
    if lag == 1:
        value = exp(logpdf([0.]))
        # Read the blue curve near y=0 in the first panel. Its vertical tick interval is 0.1.
        # Coarse: the exact density there (0.1894) is also within this tolerance.
        assert abs(value-.18) < .01
        print(f"Figure 2 density at y=0: {value:.6f}, plotted value about 0.18")
