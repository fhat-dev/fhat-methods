# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Integrate a forced relaxation and report values at irregular times."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from dopri5 import solve


def forced(t, y):
    return (math.cos(t) - 2*(y[0] - math.sin(t)),)


if __name__ == "__main__":
    times = (0, 0.23, 0.91, 1.05, 2.0)
    result = solve(forced, 0, (1.0,), 2.0, 2.0, 1e-7, 1e-10, times)
    print(f"Accepted steps: {len(result.times) - 1}, rejected: {result.rejected}")
    print("time   numerical    exact")
    for t, (y,) in zip(times, result.values, strict=True):
        print(f"{t:4.2f}   {y:.7f}    {math.sin(t) + math.exp(-2*t):.7f}")
