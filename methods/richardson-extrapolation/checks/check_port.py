# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check extrapolate and observed_order from port_adapter.py in your directory.

Run python <skill>/checks/check_port.py. Keep cases.json beside this script.
"""

import json
import math
import sys
from pathlib import Path


def load_cases():
    return json.loads(Path(__file__).with_name("cases.json").read_text())


def fixed_case(port, case):
    expected = case["expected"]
    try:
        result = getattr(port, case["operation"])(*case["args"])
    except ValueError:
        if expected == {"error": "ValueError"}:
            return True, "rejects invalid input"
        raise
    if isinstance(expected, dict):
        return False, "invalid input returned a result"
    if case["operation"] == "extrapolate":
        differences = [abs(float(a) - b) for a, b in zip(result, expected, strict=True)]
    else:
        differences = [abs(float(result) - expected)]
    ok = all(math.isfinite(d) and d <= case["tol"] for d in differences)
    return ok, f"max difference {max(differences):.2e}"


def trapezoid(n):
    """Composite trapezoid approximation to the integral of exp(x) on [0,1]."""
    return ((1 + math.e)/2 + math.fsum(math.exp(i/n) for i in range(1, n))) / n


def convergence(port):
    exact = math.expm1(1)
    raw, improved, effectivity = [], [], []
    for n in (4, 8, 16, 32):
        coarse, fine = trapezoid(n), trapezoid(2*n)
        estimate, error = port.extrapolate(coarse, fine, 2, 2)
        raw.append(abs(fine - exact))
        improved.append(abs(estimate - exact))
        effectivity.append(error/(fine - exact))
    slopes_before = [math.log2(a/b) for a, b in zip(raw, raw[1:])]
    slopes_after = [math.log2(a/b) for a, b in zip(improved, improved[1:])]
    p = port.observed_order(trapezoid(8), trapezoid(16), trapezoid(32), 2)
    ok = (all(1.99 < s < 2.01 for s in slopes_before)
          and all(3.98 < s < 4.02 for s in slopes_after)
          and all(abs(a - 1) < 0.002 for a in effectivity)
          and 1.99 < p < 2.01)
    return ok, f"base/accelerated order {slopes_before[-1]:.3f}/{slopes_after[-1]:.3f}, estimated order {p:.3f}"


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
        check("asymptotic cancellation and signed error on quadrature", convergence)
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
