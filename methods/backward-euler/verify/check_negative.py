# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Show artificial damping and failure of a large nonlinear step."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from backward_euler import integrate, step


if __name__ == "__main__":
    def oscillator(t, y):
        return y[1], -y[0]

    for _, (q, p) in integrate(oscillator, lambda t, y: ((0, 1), (-1, 0)), 0, (1, 0), 0.5, 20):
        pass
    fraction = q*q + p*p
    assert abs(fraction - 1.25**(-20)) < 1e-12 and fraction < 0.02
    print(f"PASS oscillator energy fraction after 20 steps: {fraction:.4f} (exact energy is constant)")

    # y'=1+y^2 at y=0 and h=1 requires Y^2-Y+1=0.
    try:
        step(lambda t, y: (1 + y[0]*y[0],), lambda t, y: ((2*y[0],),), 0, (0,), 1, max_iter=4)
    except RuntimeError as exc:
        assert "correction tolerance" in str(exc)
        print("PASS a step with no real root reports Newton failure")
    else:
        raise AssertionError("an unsolvable step returned a state")
