# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Follow the body-frame angular momentum for a torque-free rigid body."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from implicit_midpoint import integrate


def rhs(t, state):
    x, y, z = state
    return -y*z/6, 2*x*z/3, -x*y/2


def jac(t, state):
    x, y, z = state
    return (0, -z/6, -y/6), (2*z/3, 0, 2*x/3), (-y/2, -x/2, 0)


def invariants(state):
    x, y, z = state
    return x*x + y*y + z*z, (x*x + y*y/2 + z*z/3)/2


if __name__ == "__main__":
    y0 = (0.7, 0.4, 0.8)
    norm0, energy0 = invariants(y0)
    norm_error = energy_error = 0.0
    for t, state in integrate(rhs, jac, 0, y0, 0.2, 500):
        norm, energy = invariants(state)
        norm_error = max(norm_error, abs(norm - norm0))
        energy_error = max(energy_error, abs(energy - energy0))
    print("Torque-free rigid body, principal moments (1, 2, 3)")
    print(f"Final state at t={t:.0f}: " + " ".join(f"{x:.6f}" for x in state))
    print(f"Squared angular momentum error below 1e-10: {norm_error < 1e-10}")
    print(f"Kinetic energy error below 1e-10: {energy_error < 1e-10}")
