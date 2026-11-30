# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Energy error stays bounded over long runs (no drift); angular momentum is conserved.

For contrast, the explicit midpoint rule (also second order, but not symplectic)
is run on the same problem and its energy error grows.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from stormer_verlet import kdk_step, kinetic_energy  # noqa: E402

failures = []


def verdict(ok, text):
    print(f"{'PASS' if ok else 'FAIL'} {text}")
    if not ok:
        failures.append(text)


def energy_errors(step, q, p, n, energy):
    e0 = energy(q, p)
    out = []
    for _ in range(n):
        q, p = step(q, p)
        out.append(abs(energy(q, p) - e0))
    return out


# 1. Harmonic oscillator, h = 0.1, 10,000 periods.
h = 0.1
n = round(10_000 * 2 * math.pi / h)
window = round(100 * 2 * math.pi / h)
force = lambda q: (-q[0],)  # noqa: E731
H = lambda q, p: 0.5 * (p[0] ** 2 + q[0] ** 2)  # noqa: E731
state = {"f": force((1.0,))}


def verlet(q, p):
    q, p, state["f"] = kdk_step(q, p, state["f"], h, (1.0,), force)
    return q, p


def explicit_midpoint(q, p):
    qm, pm = q[0] + 0.5 * h * p[0], p[0] - 0.5 * h * q[0]
    return (q[0] + h * pm,), (p[0] - h * qm,)


err = energy_errors(verlet, (1.0,), (0.0,), n, H)
first, last = max(err[:window]), max(err[-window:])
verdict(last <= 1.01 * first and last < h * h / 4,
        f"harmonic, Verlet, 10,000 periods: max energy error first 100 periods {first:.3e}, last 100 periods {last:.3e}")
err_mid = energy_errors(explicit_midpoint, (1.0,), (0.0,), window * 10, H)
verdict(max(err_mid[-window:]) > 10 * max(err_mid[:window]),
        f"contrast, explicit midpoint, 1,000 periods: energy error grows from {max(err_mid[:window]):.3e} to {max(err_mid[-window:]):.3e}")

# 2. Kepler orbit e = 0.5, 1,000 periods, 200 steps per period.
E = 0.5
mass = (1.0, 1.0)
Q0, P0 = (1.0 - E, 0.0), (0.0, math.sqrt((1.0 + E) / (1.0 - E)))


def kepler_force(q):
    r3 = (q[0] * q[0] + q[1] * q[1]) ** 1.5
    return (-q[0] / r3, -q[1] / r3)


h_k = 2 * math.pi / 200
q, p, f = Q0, P0, kepler_force(Q0)
e0 = kinetic_energy(P0, mass) - 1.0 / math.hypot(*Q0)
L0 = Q0[0] * P0[1] - Q0[1] * P0[0]
errs, max_dL = [], 0.0
for _ in range(200 * 1000):
    q, p, f = kdk_step(q, p, f, h_k, mass, kepler_force)
    errs.append(abs(kinetic_energy(p, mass) - 1.0 / math.hypot(*q) - e0) / abs(e0))
    max_dL = max(max_dL, abs(q[0] * p[1] - q[1] * p[0] - L0))
w = 200 * 100
first, last = max(errs[:w]), max(errs[-w:])
verdict(last <= 1.05 * first, f"Kepler, 1,000 periods: max relative energy error first 100 periods {first:.3e}, last 100 periods {last:.3e}")
verdict(max_dL < 1e-10, f"Kepler, 1,000 periods: max angular momentum change {max_dL:.1e} (rounding only)")

sys.exit(1 if failures else 0)
