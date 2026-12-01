# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check regenerated inputs and that the fixed cases discriminate nearby schemes."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "checks"), str(ROOT / "reference")]
import check_port
import make_cases
from implicit_midpoint import _newton, step


def explicit(fun, jac, t, y, h):
    mid = [x + h*k/2 for x, k in zip(y, fun(t, y), strict=True)]
    return [x + h*k for x, k in zip(y, fun(t + h/2, mid), strict=True)]


def trapezoid(fun, jac, t, y, h):
    initial = tuple(fun(t, y))
    shifted = tuple(x + h*k/2 for x, k in zip(y, initial, strict=True))
    return _newton(fun, jac, t + h, shifted, h/2, 1e-13, 20)


def modified(*, time_weight=0.5, stage_weight=0.5, result_weight=1):
    def wrong_step(fun, jac, t, y, h):
        time = t + time_weight*h
        stage = _newton(fun, jac, time, tuple(y), stage_weight*h, 1e-13, 20)
        slope = fun(time, stage)
        return [x + result_weight*h*k for x, k in zip(y, slope, strict=True)]

    return wrong_step


def independent_step(fun, jac, t, y, h):
    """Solve for the endpoint directly with Gauss–Jordan elimination."""
    endpoint = list(y)
    time, n = t + h/2, len(y)
    for _ in range(20):
        mid = [(a + b)/2 for a, b in zip(y, endpoint, strict=True)]
        residual = [b - a - h*f for a, b, f in zip(y, endpoint, fun(time, mid), strict=True)]
        rows = [[float(i == j) - (h/2)*entry for j, entry in enumerate(row)] + [residual[i]]
                for i, row in enumerate(jac(time, mid))]
        for col in range(n):
            pivot = max(range(col, n), key=lambda i: abs(rows[i][col]))
            rows[col], rows[pivot] = rows[pivot], rows[col]
            divisor = rows[col][col]
            rows[col] = [value/divisor for value in rows[col]]
            for i, row in enumerate(rows):
                if i != col:
                    factor = row[col]
                    rows[i] = [a - factor*b for a, b in zip(row, rows[col], strict=True)]
        delta = [row[-1] for row in rows]
        endpoint = [a - b for a, b in zip(endpoint, delta, strict=True)]
        if max(map(abs, delta)) <= 1e-13 * max(1, *map(abs, endpoint)):
            return endpoint
    raise RuntimeError("endpoint Newton iteration did not converge")


if __name__ == "__main__":
    assert check_port.load_cases() == json.loads(json.dumps(make_cases.build()))
    print("PASS regenerated cases match the stored fixtures")
    assert check_port.run_checks(step) == 0
    log = []
    assert check_port.run_checks(independent_step, out=log.append) == 0, log
    print("PASS independent endpoint formulation passes every port check")
    for name, mutant in (
        ("explicit midpoint", explicit),
        ("trapezoidal average of endpoint slopes", trapezoid),
        ("old time used in the implicit equation", modified(time_weight=0)),
        ("backward Euler in place of midpoint", modified(time_weight=1, stage_weight=1)),
        ("midpoint state returned instead of the endpoint", modified(result_weight=0.5)),
        ("quarter step used in the stage equation", modified(stage_weight=0.25)),
    ):
        failures = check_port.run_checks(mutant, out=lambda _: None, fixed_only=True)
        assert failures > 0, name
        print(f"PASS fixed cases catch {name} ({failures} failures)")
