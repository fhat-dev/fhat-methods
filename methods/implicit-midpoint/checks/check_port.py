# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check step(fun, jac, t, y, h) from port_adapter.py in the current directory.

Run with python <skill>/checks/check_port.py. Keep cases.json beside this script.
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
    if name == "stiff-spring":
        def spring(t, y):
            q1, q2, p1, p2 = y
            force = 500_000 * ((q2 - q1) - 1)
            return p1, p2, force, -force

        def spring_jac(t, y):
            return ((0, 0, 1, 0), (0, 0, 0, 1),
                    (-500_000, 500_000, 0, 0), (500_000, -500_000, 0, 0))

        return spring, spring_jac
    if name == "hamiltonian":
        def fun(t, y):
            q, p = y
            return p + 0.4*q*p, -q - 0.2*p*p

        def jac(t, y):
            q, p = y
            return (0.4*p, 1 + 0.4*q), (-1, -0.4*p)

        return fun, jac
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
    for n in (20, 40, 80):
        y = (1.0,)
        for i in range(n):
            y = step(rhs, lambda t, y: ((1.0,),), i/n, y, 1/n)
        errors.append(difference(y, (3*math.e - 4,)))
    orders = [math.log2(a/b) for a, b in zip(errors, errors[1:])]
    return all(1.95 < p < 2.05 for p in orders), f"orders {orders[0]:.3f}, {orders[1]:.3f}"


def symmetry(step):
    f, jac = problem("hamiltonian")
    initial = (0.6, -0.7)
    y = initial
    for h in (0.1, -0.1):
        for _ in range(100):
            y = step(f, jac, 0.0, y, h)
    gap = difference(y, initial)
    f, jac = problem("nonlinear")
    t, h, y0 = 0.4, 0.31, (0.75,)
    endpoint = step(f, jac, t, y0, h)
    timed_gap = difference(step(f, jac, t + h, endpoint, -h), y0)
    return max(gap, timed_gap) < 1e-9, f"autonomous/nonautonomous gaps {gap:.2e}/{timed_gap:.2e}"


def quadratic(step):
    def rhs(t, y):
        x, y, z = y
        return -y*z/6, 2*x*z/3, -x*y/2

    def jac(t, y):
        x, y, z = y
        return (0, -z/6, -y/6), (2*z/3, 0, 2*x/3), (-y/2, -x/2, 0)

    def invariants(y):
        x, y, z = y
        return x*x + y*y + z*z, x*x + y*y/2 + z*z/3

    state = (0.7, 0.4, 0.8)
    initial = invariants(state)
    error = 0.0
    for i in range(500):
        state = step(rhs, jac, i/5, state, 0.2)
        error = max(error, difference(invariants(state), initial))
    return error < 1e-9, f"max squared-norm/energy error {error:.2e}"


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
        check("second-order convergence", convergence)
        check("negative-step reversibility", symmetry)
        check("quadratic invariants of free rotation", quadratic)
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
