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
from backward_euler import _linear_solve, _newton, step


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


def transposed(fun, jac, t, y, h):
    return step(fun, lambda s, u: tuple(zip(*jac(s, u), strict=True)), t, y, h)


def three_newton_updates(fun, jac, t, y, h):
    u = tuple(y)
    for _ in range(3):
        residual = [a - b - h*f for a, b, f in zip(u, y, fun(t + h, u), strict=True)]
        matrix = [[float(i == j) - h*df for j, df in enumerate(row)]
                  for i, row in enumerate(jac(t + h, u))]
        delta = _linear_solve(matrix, residual)
        u = tuple(a - b for a, b in zip(u, delta, strict=True))
    return u


def residual_only(fun, jac, t, y, h):
    """Stop on the original state-scaled residual test."""
    u = tuple(y)
    for attempt in range(21):
        residual = [a - b - h*f for a, b, f in zip(u, y, fun(t + h, u), strict=True)]
        if max(map(abs, residual)) <= 1e-13 * max(1.0, *map(abs, y), *map(abs, u)):
            return u
        if attempt == 20:
            break
        matrix = [[float(i == j) - h*df for j, df in enumerate(row)]
                  for i, row in enumerate(jac(t + h, u))]
        delta = _linear_solve(matrix, residual)
        u = tuple(a - b for a, b in zip(u, delta, strict=True))
    raise RuntimeError("Newton iteration failed to reach the residual tolerance")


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
        ("transposed Jacobian in the Newton matrix", transposed),
        ("returning a fixed three Newton updates", three_newton_updates),
        ("requiring an unattainably small residual", residual_only),
    ):
        failures = check_port.run_checks(mutant, out=lambda _: None, fixed_only=True)
        assert failures > 0, name
        print(f"PASS fixed cases catch {name} ({failures} failures)")
    for name, mutant in (("asymmetric-stiff", transposed), ("strong-nonlinearity", three_newton_updates),
                         ("stiff-roundoff", residual_only)):
        case = next(c for c in check_port.load_cases()["cases"] if c["problem"] == name)
        try:
            ok, detail = check_port.fixed_case(mutant, case)
        except RuntimeError:
            continue
        assert not ok, (name, detail)

    case = next(c for c in check_port.load_cases()["cases"] if c["problem"] == "stiff-roundoff")
    # Solve the upper-triangular endpoint equations at h=1 in closed form.
    exact = (20000 * 20002 / 20001**2, 20000 / 20001)
    assert check_port.difference(case["expected"], exact) <= 2e-16
