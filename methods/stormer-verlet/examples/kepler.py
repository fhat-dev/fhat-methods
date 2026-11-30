# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Kepler orbit with eccentricity 0.5 over 100 periods (velocity Verlet, 200 steps per period).

The energy error oscillates within each orbit but does not grow; angular momentum is
conserved to rounding error; the phase error grows linearly in time.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from stormer_verlet import integrate, kinetic_energy  # noqa: E402

E = 0.5
MASS = (1.0, 1.0)
Q0 = (1.0 - E, 0.0)
P0 = (0.0, math.sqrt((1.0 + E) / (1.0 - E)))
STEPS_PER_PERIOD = 200
PERIODS = 100


def force(q):
    r3 = (q[0] * q[0] + q[1] * q[1]) ** 1.5
    return (-q[0] / r3, -q[1] / r3)


def energy(q, p):
    return kinetic_energy(p, MASS) - 1.0 / math.hypot(q[0], q[1])


def angular_momentum(q, p):
    return q[0] * p[1] - q[1] * p[0]


h = 2 * math.pi / STEPS_PER_PERIOD
frames = integrate(Q0, P0, h, STEPS_PER_PERIOD * PERIODS, MASS, force)
E0, L0 = energy(Q0, P0), angular_momentum(Q0, P0)
rel_energy = [abs(energy(q, p) - E0) / abs(E0) for _, q, p in frames]
window = 10 * STEPS_PER_PERIOD
drift_L = max(abs(angular_momentum(q, p) - L0) for _, q, p in frames)
_, qT, _ = frames[-1]

print(f"Kepler orbit, e = {E}, h = T/{STEPS_PER_PERIOD}, {PERIODS} periods")
print(f"max relative energy error, first 10 periods: {max(rel_energy[:window]):.2e}")
print(f"max relative energy error, last 10 periods:  {max(rel_energy[-window:]):.2e}")
print(f"max angular momentum change:                 {'below 1e-12' if drift_L < 1e-12 else f'{drift_L:.1e}'}")
print(f"distance from start after {PERIODS} periods:       {math.dist(qT, Q0):.3f} (exact: 0; phase error grows linearly)")
