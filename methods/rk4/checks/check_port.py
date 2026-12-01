# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check step(fun, t, y, h) from port_adapter.py in the current directory.

Run with python <skill>/checks/check_port.py. Keep cases.json beside this script.
"""

import json
import math
import sys
from pathlib import Path


def load_cases():
    return json.loads(Path(__file__).with_name("cases.json").read_text())


def problem(name):
    if name == "exp":
        return lambda t, y: (y[0],)
    if name == "stiff":
        return lambda t, y: (-50*y[0],)
    if name == "nonautonomous":
        return lambda t, y: (t*t - y[0]*y[0],)
    if name == "coupled":
        return lambda t, y: (y[1] + t*y[0], -y[0]*y[0] + t/2)
    raise ValueError(f"unknown problem {name}")


def difference(actual, expected):
    actual = tuple(map(float, actual))
    if not all(map(math.isfinite, actual)):
        raise ValueError("nonfinite result")
    return max(abs(a-b) for a, b in zip(actual, expected, strict=True))


def fixed_case(step, case):
    fun = problem(case["problem"])
    error = difference(step(fun, case["t"], list(case["y"]), case["h"]), case["expected"])
    return error <= case["tol"], f"absolute difference {error:.2e}"


def convergence(step):
    # y = cos(t) + t^3 - 6*t satisfies y'' = -y + t^3.
    def rhs(t, state):
        return state[1], -state[0] + t*t*t

    exact = (math.cos(2) - 4, -math.sin(2) + 6)
    errors = []
    for n in (10, 20, 40):
        h = 2/n
        y = (1.0, -6.0)
        for i in range(n):
            y = step(rhs, i*h, y, h)
        errors.append(difference(y, exact))
    orders = [math.log2(a/b) for a, b in zip(errors, errors[1:])]
    return all(3.85 < p < 4.15 for p in orders), f"orders {orders[0]:.3f}, {orders[1]:.3f}"


def stability(step):
    stable = step(problem("stiff"), 0.0, [1.0], 0.04)[0]
    unstable = step(problem("stiff"), 0.0, [1.0], 0.06)[0]
    ok = (abs(stable - 1/3) < 1e-12 and abs(unstable - 11/8) < 1e-12)
    return ok, f"R(-2)={stable:.8f}, R(-3)={unstable:.8f}"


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
        check("fourth-order convergence", convergence)
        check("linear amplification on either side of the stability boundary", stability)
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
