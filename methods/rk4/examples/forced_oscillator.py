# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Resolve a forced oscillator on three fixed grids and compare with its exact solution."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from rk4 import integrate


def oscillator(t, state):
    return state[1], -state[0] + t*t*t


if __name__ == "__main__":
    exact = (math.cos(2) - 4, -math.sin(2) + 6)
    print("Forced oscillator at t=2")
    print("steps   state error   ratio")
    previous = None
    for n in (10, 20, 40):
        for _, state in integrate(oscillator, 0, (1.0, -6.0), 2/n, n):
            pass
        error = math.dist(state, exact)
        ratio = "-" if previous is None else f"{previous/error:.2f}"
        print(f"{n:5d}   {error:.3e}     {ratio}")
        previous = error
