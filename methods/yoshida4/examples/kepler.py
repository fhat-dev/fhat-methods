# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Track energy, angular momentum and final state over 100 eccentric orbits."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from yoshida4 import integrate  # noqa: E402


def force(q):
    r3 = math.hypot(*q) ** 3
    return (-q[0] / r3, -q[1] / r3)


if __name__ == "__main__":
    q0, p0 = (0.5, 0.0), (0.0, math.sqrt(3))
    e0, l0 = -0.5, q0[0] * p0[1]
    steps_per_orbit = 160
    trajectory = integrate(q0, p0, math.tau / steps_per_orbit, 100 * steps_per_orbit, (1.0, 1.0), force, scheme="dkd")
    energy_error = angular_momentum_error = 0.0
    for _, q, p in trajectory:
        energy = (p[0] ** 2 + p[1] ** 2) / 2 - 1 / math.hypot(*q)
        angular_momentum = q[0] * p[1] - q[1] * p[0]
        energy_error = max(energy_error, abs(energy - e0))
        angular_momentum_error = max(angular_momentum_error, abs(angular_momentum - l0))

    print("Eccentric Kepler orbit, 100 exact periods (DKD)")
    print(f"Max absolute energy error: {energy_error:.3e}")
    print(f"Angular momentum error below 1e-11: {angular_momentum_error < 1e-11}")
    print(f"Final state error: {math.dist(q + p, q0 + p0):.3e}")
