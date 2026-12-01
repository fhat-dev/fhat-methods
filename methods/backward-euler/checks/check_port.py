# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check step(fun, jac, t, y, h) from port_adapter.py in the current directory.

Run with python <skill>/checks/check_port.py. Keep cases.json beside this script.
Use a fully converged implicit solve in double precision. Fixed cases require
absolute agreement within 2e-12 per component.
"""

import json
import math
import sys
from pathlib import Path


def load_cases():
    return json.loads(Path(__file__).with_name("cases.json").read_text())


def problem(name):
    if name == "decay":
        return lambda t, y: (-1000*y[0],), lambda t, y: ((-1000,),)
    if name == "nonlinear":
        return lambda t, y: (t*t - y[0]*y[0],), lambda t, y: ((-2*y[0],),)
    if name == "strong-nonlinearity":
        return lambda t, y: (2*t - 40*y[0]**3,), lambda t, y: ((-120*y[0]*y[0],),)
    if name == "asymmetric-stiff":
        return (lambda t, y: (-1000*y[0], 500*y[0] - y[1]),
                lambda t, y: ((-1000, 0), (500, -1)))
    if name == "stiff-roundoff":
        return (lambda t, y: (-20000*(y[0] - 1) + y[1], -20000*(y[1] - 1)),
                lambda t, y: ((-20000, 1), (0, -20000)))
    if name == "coupled":
        return (lambda t, y: (-50*y[0] + 3*y[1] + t, 2*y[0] - y[1] + t*t),
                lambda t, y: ((-50, 3), (2, -1)))
    raise ValueError(f"unknown problem {name}")


def difference(actual, expected):
    actual = tuple(map(float, actual))
    if not all(map(math.isfinite, actual)):
        raise ValueError("nonfinite result")
    return max(abs(a-b) for a, b in zip(actual, expected, strict=True))


def fixed_case(step, case):
    fun, jac = problem(case["problem"])
    error = difference(step(fun, jac, case["t"], list(case["y"]), case["h"]), case["expected"])
    return error <= case["tol"], f"absolute difference {error:.2e}"


def convergence(step):
    def rhs(t, y):
        return y[0] + 2*t,

    errors = []
    for n in (40, 80, 160):
        y = (1.0,)
        for i in range(n):
            y = step(rhs, lambda t, y: ((1.0,),), i/n, y, 1/n)
        errors.append(difference(y, (3*math.e - 4,)))
    orders = [math.log2(a/b) for a, b in zip(errors, errors[1:])]
    return all(0.95 < p < 1.05 for p in orders), f"orders {orders[0]:.3f}, {orders[1]:.3f}"


def damping(step):
    f, jac = problem("decay")
    y = (1.0,)
    for i in range(3):
        y = step(f, jac, i, y, 1.0)
    expected = (1 / 1001**3,)
    gap = difference(y, expected)
    return gap < 1e-13 and 0 < y[0] < 1e-8, f"fast mode after three steps {y[0]:.3e}"


def run_checks(step, out=print, *, fixed_only=False):
    failures = 0

    def check(label, test, *args):
        nonlocal failures
        try:
            ok, detail = test(step, *args)
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        failures += not ok
        out(f"{'PASS' if ok else 'FAIL'} {label} ({detail})")

    for case in load_cases()["cases"]:
        check(f"case {case['name']}", fixed_case, case)
    if not fixed_only:
        check("first-order convergence", convergence)
        check("rapid damping of a stiff mode", damping)
    return failures


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    try:
        from port_adapter import step
    except ModuleNotFoundError as exc:
        if exc.name != "port_adapter":
            raise
        print(__doc__)
        sys.exit(2)
    failures = run_checks(step)
    print(f"{failures} failed port check(s)")
    sys.exit(bool(failures))
