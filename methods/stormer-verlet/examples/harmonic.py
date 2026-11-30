# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Harmonic oscillator q'' = -q: both Verlet forms against the exact solution."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from stormer_verlet import integrate  # noqa: E402

MASS = (1.0,)
T = 10.0


def force(q):
    return (-q[0],)


def error(scheme, n):
    _, q, p = integrate((1.0,), (0.0,), T / n, n, MASS, force, scheme=scheme)[-1]
    return max(abs(q[0] - math.cos(T)), abs(p[0] + math.sin(T)))


print("Harmonic oscillator, q(0) = 1, p(0) = 0, max error in (q, p) at t = 10")
print(f"{'steps':>6} {'h':>8} {'KDK':>11} {'DKD':>11}")
previous = None
for n in (100, 200, 400, 800):
    kdk, dkd = error("kdk", n), error("dkd", n)
    print(f"{n:>6} {T / n:>8.4f} {kdk:>11.3e} {dkd:>11.3e}")
    if previous:
        orders = [math.log2(a / b) for a, b in zip(previous, (kdk, dkd))]
        print(f"{'':>15} observed order {orders[0]:.2f} {orders[1]:.2f}")
    previous = (kdk, dkd)
