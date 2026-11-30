# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Time reversibility, output independence and force-evaluation count."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from stormer_verlet import integrate  # noqa: E402

failures = []


def verdict(ok, text):
    print(f"{'PASS' if ok else 'FAIL'} {text}")
    if not ok:
        failures.append(text)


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
    gap = max(abs(a - b) for a, b in zip(q + tuple(-x for x in p), Q0 + P0))
    verdict(gap < 1e-10, f"{scheme.upper()}: momentum-flip round trip over {n} steps returns to start within {gap:.1e}")
    # Negative step integrates backwards.
    _, q, p = integrate(Q0, P0, h, n, mass, kepler_force, scheme=scheme)[-1]
    _, q, p = integrate(q, p, -h, n, mass, kepler_force, scheme=scheme)[-1]
    gap = max(abs(a - b) for a, b in zip(q + p, Q0 + P0))
    verdict(gap < 1e-10, f"{scheme.upper()}: forward then negative step returns to start within {gap:.1e}")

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
