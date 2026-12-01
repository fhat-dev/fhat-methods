# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Show stiffness-induced growth and energy loss on a conservative oscillator."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from rk4 import integrate


if __name__ == "__main__":
    last = None
    for _, last in integrate(lambda t, y: (-50*y[0],), 0, (1.0,), 0.06, 30):
        pass
    assert last[0] > 1e4
    print(f"PASS unstable step on decaying mode, final magnitude {last[0]:.2e}")

    def oscillator(t, y):
        return y[1], -y[0]

    for _, (q, p) in integrate(oscillator, 0, (1.0, 0.0), 0.5, 12_000):
        pass
    fraction = q*q + p*p
    assert 0.06 < fraction < 0.09
    print(f"PASS oscillator inside the stability region lost {100*(1 - fraction):.1f}% of its energy")
