# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check a pre-asymptotic correction and an unresolvable order estimate."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from richardson import extrapolate, observed_order


def require_no_order(samples):
    try:
        observed_order(*samples, 2)
    except ValueError:
        return
    raise AssertionError("an unreliable triplet was accepted")


if __name__ == "__main__":
    # The fourth-order term dominates at the coarse spacing and reverses the trend.
    exact = 1
    samples = tuple(exact + h*h - 8*h**4 for h in (0.5, 0.25, 0.125))
    coarse, middle, fine = samples
    accelerated, _ = extrapolate(coarse, middle, 2, 2)
    assert abs(accelerated - exact) > 3*abs(middle - exact)
    require_no_order(samples)
    print(f"PASS leading-order extrapolation outside its regime worsens error from {abs(middle - exact):.5f} to {abs(accelerated - exact):.5f}")

    require_no_order((1 + 2**-55, 1 + 2**-57, 1 + 2**-59))
    print("PASS roundoff plateau has no measurable observed order")
