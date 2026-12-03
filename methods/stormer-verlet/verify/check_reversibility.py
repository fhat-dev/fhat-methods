# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Reversibility, the KDK–DKD boundary map, output independence and force counts."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from stormer_verlet import drift, integrate, kick  # noqa: E402

failures = []


def verdict(ok, text):
    print(f"{'PASS' if ok else 'FAIL'} {text}")
    if not ok:
        failures.append(text)


def phase_gap(actual, expected):
    gap = 0.0
    for x, y in zip(actual, expected, strict=True):
        difference = abs(x - y)
        if not math.isfinite(difference):
            return math.inf
        gap = max(gap, difference)
    return gap


E = 0.5
mass = (1.0, 1.0)
Q0, P0 = (1.0 - E, 0.0), (0.0, math.sqrt((1.0 + E) / (1.0 - E)))
calls = {"n": 0}


def kepler_force(q):
    calls["n"] += 1
    r3 = (q[0] * q[0] + q[1] * q[1]) ** 1.5
    return (-q[0] / r3, -q[1] / r3)


h, n = 2 * math.pi / 200, 2000
for scheme in ("kdk", "dkd"):
    # Forward n steps, flip momenta, forward n steps again, flip back.
    _, q, p = integrate(Q0, P0, h, n, mass, kepler_force, scheme=scheme)[-1]
    _, q, p = integrate(q, tuple(-x for x in p), h, n, mass, kepler_force, scheme=scheme)[-1]
    gap = phase_gap(q + tuple(-x for x in p), Q0 + P0)
    verdict(gap < 1e-10, f"{scheme.upper()}: momentum-flip round trip over {n} steps returns to start within {gap:.1e}")
    # Negative step integrates backwards.
    _, q, p = integrate(Q0, P0, h, n, mass, kepler_force, scheme=scheme)[-1]
    _, q, p = integrate(q, p, -h, n, mass, kepler_force, scheme=scheme)[-1]
    gap = phase_gap(q + p, Q0 + P0)
    verdict(gap < 1e-10, f"{scheme.upper()}: forward then negative step returns to start within {gap:.1e}")

def spring_force(q):
    return (-q[0],)


def boundary_errors(kdk, dkd, dt, mass):
    for (step, q, p), (_, q_expected, p_expected) in zip(kdk, dkd, strict=True):
        p = kick(p, spring_force(q), dt / 2)
        q = drift(q, p, dt / 2, mass)
        yield phase_gap(q + p, q_expected + p_expected), step


# Start in DKD coordinates. C^-1 undoes the drift before undoing the kick.
q_dkd, p_dkd, spring_mass = (0.7,), (0.2,), (1.0,)
for dt in (0.4, -0.4):
    q_kdk = drift(q_dkd, p_dkd, -dt / 2, spring_mass)
    p_kdk = kick(p_dkd, spring_force(q_kdk), -dt / 2)
    kdk = integrate(q_kdk, p_kdk, dt, 8, spring_mass, spring_force, scheme="kdk")
    dkd = integrate(q_dkd, p_dkd, dt, 8, spring_mass, spring_force, scheme="dkd")
    gap, worst_step = max(boundary_errors(kdk, dkd, dt, spring_mass))
    verdict(gap < 1e-14, f"KDK–DKD boundary map at h={dt:g}: maximum gap {gap:.1e} at step {worst_step}")

    damaged = dkd.copy()
    step, q, p = damaged[3]
    damaged[3] = (step, (math.nan,), p)
    gap, worst_step = max(boundary_errors(kdk, damaged, dt, spring_mass))
    verdict(math.isinf(gap) and worst_step == step, f"nonfinite position detected at step {step} for h={dt:g}")

# Output frequency must not change the trajectory.
a = integrate(Q0, P0, h, 1200, mass, kepler_force, every=1)
b = integrate(Q0, P0, h, 1200, mass, kepler_force, every=300)
verdict([x for x in a if x[0] % 300 == 0] == b, "output every 1 and every 300 steps give identical states at shared steps")

# Cost: KDK reuses the force, so n steps cost n + 1 evaluations; DKD costs n.
for scheme, expected in (("kdk", 501), ("dkd", 500)):
    calls["n"] = 0
    integrate(Q0, P0, h, 500, mass, kepler_force, scheme=scheme)
    verdict(calls["n"] == expected, f"{scheme.upper()}: 500 steps used {calls['n']} force evaluations (expected {expected})")

sys.exit(1 if failures else 0)
