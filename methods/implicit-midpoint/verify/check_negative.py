# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Demonstrate poor fast-mode damping and report a failed nonlinear step."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from implicit_midpoint import step


if __name__ == "__main__":
    y = (1.0,)
    for i in range(10):
        updated = step(lambda t, y: (-1000*y[0],), lambda t, y: ((-1000,),), i, y, 1)
        assert updated[0]*y[0] < 0
        y = updated
    assert abs(y[0]) > 0.95 and math.exp(-10_000) == 0
    print(f"PASS fast decay retained spurious alternating mode, |y(10)|={abs(y[0]):.3f}")

    # For y'=1+y^2, y0=0 and h=2 the stage equation is u^2-u+1=0.
    # It has no real root even for an exact nonlinear solver.
    try:
        step(lambda t, y: (1 + y[0]*y[0],), lambda t, y: ((2*y[0],),), 0, (0,), 2, max_iter=4)
    except RuntimeError as exc:
        assert "correction tolerance" in str(exc)
        print("PASS an unsolvable midpoint stage reports Newton failure")
    else:
        raise AssertionError("an unsolvable step returned a state")
