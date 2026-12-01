# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Follow the stiff relaxation test from Hairer & Lubich (2015), Fig. 1."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from backward_euler import integrate


def rhs(t, y):
    return (-50*(y[0] - math.cos(t)),)


def jac(t, y):
    return ((-50,),)


if __name__ == "__main__":
    print("Stiff forced relaxation, step 0.1")
    print("time    backward Euler    exact")
    for i, (t, (y,)) in enumerate(integrate(rhs, jac, 0, (0,), 0.1, 10)):
        if i in (1, 2, 5, 10):
            exact = (2500*math.cos(t) + 50*math.sin(t) - 2500*math.exp(-50*t))/2501
            print(f"{t:4.1f}    {y:.6f}          {exact:.6f}")
