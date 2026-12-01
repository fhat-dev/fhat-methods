# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify fixtures and reject common wrong endpoint equations."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "checks"), str(ROOT / "reference")]
import check_port
import make_cases
from backward_euler import _newton, step


def explicit(fun, jac, t, y, h):
    return [a + h*b for a, b in zip(y, fun(t, y), strict=True)]


def one_picard(fun, jac, t, y, h):
    return [a + h*b for a, b in zip(y, fun(t + h, y), strict=True)]


def modified(time_weight, coefficient):
    def wrong_step(fun, jac, t, y, h):
        return _newton(fun, jac, t + time_weight*h, tuple(y), coefficient*h, 1e-13, 20)

    return wrong_step


def midpoint(fun, jac, t, y, h):
    middle = _newton(fun, jac, t + h/2, tuple(y), h/2, 1e-13, 20)
    return [2*u - a for a, u in zip(y, middle, strict=True)]


if __name__ == "__main__":
    assert check_port.load_cases() == json.loads(json.dumps(make_cases.build()))
    print("PASS regenerated cases match the stored fixtures")
    assert check_port.run_checks(step) == 0
    for name, mutant in (
        ("explicit Euler", explicit),
        ("one Picard iteration from the old state", one_picard),
        ("old time in the endpoint equation", modified(0, 1)),
        ("midpoint implicit equation", midpoint),
        ("half step in the endpoint equation", modified(1, 0.5)),
        ("residual uses the opposite sign for the increment", modified(1, -1)),
    ):
        failures = check_port.run_checks(mutant, out=lambda _: None, fixed_only=True)
        assert failures > 0, name
        print(f"PASS fixed cases catch {name} ({failures} failures)")
