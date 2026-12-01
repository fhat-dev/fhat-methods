# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Reproduce the published coefficients and measure fixed-time global order."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from yoshida4 import END, INNER, W0, W1, integrate  # noqa: E402


def check_coefficients():
    # Forest & Ruth, SLAC-PUB-5071, eqs. (4.8)–(4.12), with h factored out.
    # Solve their cubic independently of the reference's cube-root formula.
    lo, hi = 0.0, 0.5
    for _ in range(52):
        x = (lo + hi) / 2
        if 48 * x ** 3 + 24 * x ** 2 < 1:
            lo = x
        else:
            hi = x
    x = (lo + hi) / 2
    from_paper = (2 * x + 1, -4 * x - 1, x + 0.5, -x)
    gap = math.dist((W1, W0, END, INNER), from_paper)
    assert gap < 3e-15, gap
    print(f"PASS Forest–Ruth coefficients, x={x:.8f}, difference {gap:.1e}")


def check_order(name, scheme, q0, p0, mass, force, time, exact, step_counts):
    errors = []
    for n in step_counts:
        _, q, p = integrate(q0, p0, time / n, n, mass, force, scheme=scheme, every=n)[-1]
        errors.append(math.dist(q + p, exact))
    orders = [math.log2(a / b) for a, b in zip(errors, errors[1:])]
    assert all(3.85 < order < 4.15 for order in orders), (name, scheme, errors, orders)
    print(f"PASS {name}, {scheme}: orders " + ", ".join(f"{order:.3f}" for order in orders))


def check_oscillators(scheme):
    q0, p0, mass, k = (1.0, -0.5), (0.3, 0.2), (2.0, 0.5), (2.0, 8.0)
    time = 2.5
    q_exact, p_exact = [], []
    for q, p, m, stiffness in zip(q0, p0, mass, k, strict=True):
        w = math.sqrt(stiffness / m)
        cos, sin = math.cos(w * time), math.sin(w * time)
        q_exact.append(q * cos + p * sin / (m * w))
        p_exact.append(p * cos - m * w * q * sin)

    def force(q):
        return tuple(-ki * qi for ki, qi in zip(k, q, strict=True))

    check_order("unequal-mass oscillators", scheme, q0, p0, mass, force, time, q_exact + p_exact, (50, 100, 200))


def check_kepler(scheme):
    # a = gravitational parameter = 1, eccentricity = 1/2. Start at periapsis.
    # Kepler's third law gives period 2*pi and the state returns exactly.
    q0, p0 = (0.5, 0.0), (0.0, math.sqrt(3.0))

    def force(q):
        r3 = math.hypot(*q) ** 3
        return tuple(-qi / r3 for qi in q)

    check_order("eccentric Kepler orbit", scheme, q0, p0, (1.0, 1.0), force, math.tau, q0 + p0, (160, 320, 640))


if __name__ == "__main__":
    check_coefficients()
    for scheme in ("kdk", "dkd"):
        check_oscillators(scheme)
        check_kepler(scheme)
