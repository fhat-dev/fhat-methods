# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check your Yoshida fourth-order implementation.

Keep this script beside cases.json. Create port_adapter.py in your working
directory with SCHEMES = ("kdk",) or ("dkd",) (omit it to check both), and
integrate(q0, p0, h, n_steps, mass, force, scheme) -> (q, p).

The adapter receives lists of floats for q0, p0 and mass. force(q) accepts a
coordinate sequence and returns a list of forces. Accept negative h and zero
steps. Convert any stored velocities back to canonical momenta before returning.

Run from the directory containing port_adapter.py with your project's Python:

    python <path-to-skill>/checks/check_port.py

For other languages, use cases.json and compare each component within tol.
"""

import json
import math
import sys
from pathlib import Path

CASES = json.loads(Path(__file__).with_name("cases.json").read_text())
SCHEMES = ("kdk", "dkd")


def force_for(problem):
    if problem == "kepler":
        def gravity(q):
            radius_squared = q[0] * q[0] + q[1] * q[1]
            r3 = radius_squared * math.sqrt(radius_squared)
            return [-qi / r3 for qi in q]

        return gravity
    k = CASES["problems"][problem]["k"]
    return lambda q: [-ki * qi for ki, qi in zip(k, q, strict=True)]


def final(integrate, problem, q0, p0, h, n_steps, scheme):
    mass = CASES["problems"][problem]["mass"]
    q, p = integrate(list(q0), list(p0), h, n_steps, list(mass), force_for(problem), scheme)
    q, p = list(map(float, q)), list(map(float, p))
    if len(q) != len(mass) or len(p) != len(mass):
        raise ValueError("q and p must each have one entry per coordinate")
    if not all(map(math.isfinite, q + p)):
        raise ValueError("q and p must be finite")
    return q, p


def max_difference(actual, expected):
    return max(abs(a - b) for a, b in zip(actual, expected, strict=True))


def fixed_case(integrate, case):
    q, p = final(integrate, case["problem"], case["q0"], case["p0"], case["h"], case["n_steps"], case["scheme"])
    err = max_difference(q + p, case["expected"]["q"] + case["expected"]["p"])
    return err <= case["tol"], f"max difference {err:.1e}"


def convergence(integrate, scheme):
    spec = CASES["problems"]["two-mass"]
    mass, k = spec["mass"], spec["k"]
    time = 2.5
    omega = [math.sqrt(ki / mi) for ki, mi in zip(k, mass)]
    exact = [math.cos(w * time) for w in omega] + [-m * w * math.sin(w * time) for m, w in zip(mass, omega)]
    errors = []
    for n_steps in (50, 100, 200):
        q, p = final(integrate, "two-mass", [1.0, 1.0], [0.0, 0.0], time / n_steps, n_steps, scheme)
        errors.append(max_difference(q + p, exact))
    if not all(errors):
        return False, "zero error on a finite step prevents estimating the order"
    orders = [math.log2(a / b) for a, b in zip(errors, errors[1:])]
    return all(3.9 < order < 4.1 for order in orders), ", ".join(f"{order:.2f}" for order in orders)


def bounded_energy(integrate, scheme):
    h = 0.2
    q, p = [1.0], [0.0]
    errors = []
    for _ in range(100):
        q, p = final(integrate, "harmonic", q, p, h, 317, scheme)
        energy = 0.5 * (q[0] ** 2 + p[0] ** 2)
        errors.append(abs(energy - 0.5))
    first, last = max(errors[:10]), max(errors[-10:])
    return max(errors) < h ** 4 / 4 and last <= 1.5 * first + 1e-12, f"first/last peaks {first:.2e}, {last:.2e}"


def reversibility(integrate, scheme):
    initial = next(case for case in CASES["cases"] if case["problem"] == "kepler")
    q0, p0 = initial["q0"], initial["p0"]
    q, p = final(integrate, "kepler", q0, p0, 0.04, 100, scheme)
    q, p = final(integrate, "kepler", q, p, -0.04, 100, scheme)
    gap = max_difference(q + p, q0 + p0)
    return gap < 1e-10, f"round-trip gap {gap:.1e}"


def run_checks(integrate, schemes=SCHEMES, out=print, *, fixed_only=False):
    """Run the selected checks and return the number of failures."""
    if not schemes or len(set(schemes)) != len(schemes) or any(scheme not in SCHEMES for scheme in schemes):
        raise ValueError('SCHEMES must contain "kdk", "dkd", or both')
    failures = 0

    def check(label, evaluate, *args):
        nonlocal failures
        try:
            ok, detail = evaluate(integrate, *args)
        except Exception as exc:
            ok, detail = False, f"raised {type(exc).__name__}: {exc}"
        out(f"{'PASS' if ok else 'FAIL'} {label} ({detail})")
        failures += not ok

    for i, case in enumerate(CASES["cases"]):
        scheme = case["scheme"]
        if scheme in schemes:
            label = f"case {i}: {case['problem']}, {scheme}, h={case['h']:+.3f}, {case['n_steps']} steps"
            check(label, fixed_case, case)

    if not fixed_only:
        for scheme in schemes:
            check(f"{scheme}: fourth-order convergence", convergence, scheme)
            check(f"{scheme}: bounded energy over 1,000 oscillator periods", bounded_energy, scheme)
            check(f"{scheme}: negative-step reversibility on an eccentric orbit", reversibility, scheme)
    return failures


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    try:
        import port_adapter  # noqa: E402
    except ModuleNotFoundError as exc:
        if exc.name != "port_adapter":
            raise
        print(__doc__)
        sys.exit(2)
    schemes = tuple(getattr(port_adapter, "SCHEMES", SCHEMES))
    failed = run_checks(port_adapter.integrate, schemes)
    print(f"{'All checks passed' if not failed else f'{failed} check(s) failed'} for schemes {', '.join(schemes)}.")
    sys.exit(1 if failed else 0)
