# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Show the explicit stability limit on a rapidly decaying mode."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from dopri5 import solve, step


def decay(t, y):
    return (-50*y[0],)


if __name__ == "__main__":
    h, z = 0.08, -4.0
    theory = sum(z**k/math.factorial(k) for k in range(6)) + z**6/600
    trial = step(decay, 0, (1.0,), h)
    assert abs(trial.y5[0] - theory) < 1e-13 and theory > 3
    y = (1.0,)
    for i in range(10):
        y = step(decay, i*h, y, h).y5
    assert y[0] > 1e4 and math.exp(-40) < 1e-16
    result = solve(decay, 0, (1.0,), 0.8, 0.8, 1e-5, 1e-8, [0.8])
    assert result.rejected > 0 and len(result.times) > 25 and abs(result.values[0][0]) < 1e-8
    print(f"PASS oversized fixed steps amplify by {theory:.3f} per step; adaptive solve uses {len(result.times) - 1} steps")
