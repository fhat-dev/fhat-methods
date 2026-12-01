# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""An excessive step destabilizes even a linear conservative oscillator."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from yoshida4 import integrate  # noqa: E402


def oscillator_force(q):
    return (-q[0],)


def half_trace(z):
    # Multiply three Verlet oscillator matrices and take half their trace.
    # The quadratic and quartic terms match the exact trace cos(z).
    a = 1 / (2 - 2 ** (1 / 3))
    b = 1 - 2 * a
    return 1 - z ** 2 / 2 + z ** 4 / 24 - a ** 3 * b * (a + b) ** 2 * z ** 6 / 8


def check_instability(scheme):
    assert half_trace(1.573) < 1 < half_trace(1.574)
    for h in (1.5, 1.7):
        _, q_from_q, _ = integrate((1.0,), (0.0,), h, 1, (1.0,), oscillator_force, scheme=scheme)[-1]
        _, _, p_from_p = integrate((0.0,), (1.0,), h, 1, (1.0,), oscillator_force, scheme=scheme)[-1]
        trace = (q_from_q[0] + p_from_p[0]) / 2
        assert math.isclose(trace, half_trace(h), rel_tol=0, abs_tol=5e-15), (scheme, h, trace)
        out = integrate((1.0,), (0.0,), h, 30, (1.0,), oscillator_force, scheme=scheme)
        energy = [0.5 * (q[0] ** 2 + p[0] ** 2) for _, q, p in out]
        if h == 1.5:
            assert abs(trace) < 1 and max(energy) < 10 * energy[0], (scheme, trace, max(energy))
            print(f"PASS {scheme}: stable at h=1.5, peak energy {max(energy) / energy[0]:.2g} times initial")
        else:
            assert trace > 1 and energy[-1] > 1e12 * energy[0], (scheme, trace, energy[-1])
            print(f"PASS {scheme}: unstable at h=1.7, final energy {energy[-1] / energy[0]:.1e} times initial")


if __name__ == "__main__":
    for scheme in ("kdk", "dkd"):
        check_instability(scheme)
