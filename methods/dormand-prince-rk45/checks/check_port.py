# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check a Dormand–Prince port with python <skill>/checks/check_port.py.

Run from the directory containing port_adapter.py. Keep cases.json beside
this script. See cases.json for the two adapter signatures.
"""

import json
import math
import sys
from pathlib import Path


def load_cases():
    return json.loads(Path(__file__).with_name("cases.json").read_text())


def rhs(problem):
    if problem == "exp":
        return lambda t, y: (y[0],)
    if problem == "quartic":
        return lambda t, y: (4*t*t*t,)
    if problem == "coupled":
        return lambda t, y: (y[1] + t*y[0], -y[0]**2 + 0.5*t)
    raise ValueError(f"unknown ODE {problem}")


def difference(actual, expected):
    actual = tuple(map(float, actual))
    if not all(map(math.isfinite, actual)):
        raise ValueError("nonfinite result")
    return max(abs(x - y) for x, y in zip(actual, expected, strict=True))


def fixed_case(port, case):
    fun = rhs(case["problem"])
    params = case["input"]
    expected = case["expected"]
    if case["operation"] == "step":
        high, low = port.step(fun, params["t"], params["y"], params["h"])
        errors = [difference(high, expected["y5"])]
        if getattr(port, "CHECK_EMBEDDED", True):
            errors.append(difference(low, expected["y4"]))
    else:
        _, values, _ = port.solve(fun, **params)
        errors = [difference(x, y) for x, y in zip(values, expected["values"], strict=True)]
    gap = max(errors)
    return gap <= case["tol"], f"max difference {gap:.2e}"


def convergence(port):
    fun = rhs("exp")
    errors = [[], []]
    for n in (4, 8, 16):
        y5 = y4 = (1.0,)
        for i in range(n):
            y5, _ = port.step(fun, i/n, y5, 1/n)
            if getattr(port, "CHECK_EMBEDDED", True):
                _, y4 = port.step(fun, i/n, y4, 1/n)
        errors[0].append(difference(y5, (math.e,)))
        if getattr(port, "CHECK_EMBEDDED", True):
            errors[1].append(difference(y4, (math.e,)))
    orders = [[math.log2(a/b) for a, b in zip(seq, seq[1:])] for seq in errors if seq]
    ok = all(abs(slope - target) < 0.55 for slopes, target in zip(orders, (5, 4)) for slope in slopes)
    return ok, f"measured global orders {[[round(v, 2) for v in seq] for seq in orders]}"


def adaptive(port):
    fun = rhs("exp")
    requests = [0.0, 0.131, 0.467, 1.29, 1.731, 2.0]
    loose_t, loose_y, _ = port.solve(fun, 0.0, [1.0], 2.0, 2.0, 1e-4, 1e-7, requests)
    tight_t, tight_y, rejected = port.solve(fun, 0.0, [1.0], 2.0, 2.0, 1e-9, 1e-12, requests)
    bare_t, _, _ = port.solve(fun, 0.0, [1.0], 2.0, 2.0, 1e-9, 1e-12, [])
    loose = max(difference(y, (math.exp(t),)) for t, y in zip(requests, loose_y, strict=True))
    tight = max(difference(y, (math.exp(t),)) for t, y in zip(requests, tight_y, strict=True))
    mesh = tuple(tight_t)
    ok = (rejected >= 1 and mesh[0] == 0.0 and mesh[-1] == 2.0
          and all(a < b for a, b in zip(mesh, mesh[1:]))
          and len(mesh) > len(loose_t) and tight < min(2e-8, loose/50)
          and mesh == tuple(bare_t) and any(t not in mesh for t in requests[1:-1]))
    return ok, f"{rejected} rejected, loose/tight max errors {loose:.2e}, {tight:.2e}"


def component_tolerances(port):
    def fun(t, y):
        return -y[0], 4*y[1]

    requests = [0.129, 0.49, 0.92, 2.0]

    def solve_with(atol_small):
        times, states, _ = port.solve(
            fun, 0.0, [1.0, 1e-7], 2.0, 2.0, 1e-9, [1e-12, atol_small], requests
        )
        large_errors, small_errors = [], []
        for t, (large, small) in zip(requests, states, strict=True):
            large_errors.append(abs(large/math.exp(-t) - 1))
            small_errors.append(abs(small/(1e-7*math.exp(4*t)) - 1))
        return len(times), max(large_errors), max(small_errors)

    loose_n, _, loose_small = solve_with(1e-9)
    tight_n, tight_large, tight_small = solve_with(1e-17)
    ok = (tight_n > loose_n and tight_large < 5e-8 and tight_small < 5e-8
          and tight_small < loose_small/10)
    return ok, (f"loose/tight mesh lengths {loose_n}/{tight_n}, "
                f"small-component errors {loose_small:.2e}/{tight_small:.2e}")


def run_checks(port, out=print, *, fixed_only=False):
    failures = 0

    def check(label, test, *args):
        nonlocal failures
        try:
            ok, detail = test(port, *args)
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        failures += not ok
        out(f"{'PASS' if ok else 'FAIL'} {label} ({detail})")

    for case in load_cases()["cases"]:
        check(f"case {case['name']}", fixed_case, case)
    if not fixed_only:
        check("order of the embedded pair", convergence)
        check("rejection, tolerance refinement and output-grid independence", adaptive)
        check("componentwise absolute tolerance", component_tolerances)
    return failures


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    try:
        import port_adapter
    except ModuleNotFoundError as exc:
        if exc.name != "port_adapter":
            raise
        print(__doc__)
        sys.exit(2)
    failures = run_checks(port_adapter)
    print(f"{failures} failed port check(s)")
    sys.exit(bool(failures))
