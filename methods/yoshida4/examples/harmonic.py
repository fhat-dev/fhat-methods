# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Halve the step at fixed final time to see fourth-order convergence."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from yoshida4 import integrate  # noqa: E402


def force(q):
    # Mass and spring constant are both 2, so angular frequency is 1.
    return (-2 * q[0],)


if __name__ == "__main__":
    time = 2.0
    exact = (math.cos(time), -2 * math.sin(time))
    print("Harmonic oscillator at t=2 (KDK)")
    print("steps    state error   ratio")
    previous = None
    for n in (10, 20, 40, 80):
        _, q, p = integrate((1.0,), (0.0,), time / n, n, (2.0,), force, every=n)[-1]
        error = math.dist(q + p, exact)
        ratio = "-" if previous is None else f"{previous / error:.2f}"
        print(f"{n:5d}    {error:.3e}     {ratio}")
        previous = error
