# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""The checks for users' implementations are correct and actually catch porting bugs.

1. checks/cases.json matches what the reference implementation computes now.
2. The reference implementation passes checks/check_port.py.
3. Each deliberately broken port, a typical porting mistake, fails at least one fixed case.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
sys.path.insert(0, str(ROOT / "checks"))
import check_port  # noqa: E402
import make_cases  # noqa: E402
from stormer_verlet import integrate  # noqa: E402

failures = []


def verdict(ok, text):
    print(f"{'PASS' if ok else 'FAIL'} {text}")
    if not ok:
        failures.append(text)


stored = json.loads((ROOT / "checks" / "cases.json").read_text())
verdict(stored == json.loads(json.dumps(make_cases.build())), "checks/cases.json equals the output of checks/make_cases.py")


def reference(q0, p0, h, n, mass, force, scheme):
    _, q, p = integrate(q0, p0, h, n, mass, force, scheme=scheme)[-1]
    return q, p


log = []
verdict(check_port.run_checks(reference, out=log.append) == 0, f"reference implementation passes all {len(log)} port checks")


def make_port(*, sign=1.0, use_mass=True, half_kicks=True, second_kick=True, swap_scheme=False):
    """A velocity/position Verlet written with one typical mistake switched on."""

    def port(q0, p0, h, n, mass, force, scheme):
        if swap_scheme:
            scheme = "dkd" if scheme == "kdk" else "kdk"
        m = mass if use_mass else [1.0] * len(mass)
        kick = 0.5 if half_kicks else 1.0
        q, p = list(q0), list(p0)
        for _ in range(n):
            if scheme == "kdk":
                f = force(q)
                p = [pi + sign * kick * h * fi for pi, fi in zip(p, f)]
                q = [qi + h * pi / mi for qi, pi, mi in zip(q, p, m)]
                if second_kick:
                    f = force(q)
                    p = [pi + sign * kick * h * fi for pi, fi in zip(p, f)]
            else:
                q = [qi + 0.5 * h * pi / mi for qi, pi, mi in zip(q, p, m)]
                f = force(q)
                p = [pi + sign * h * fi for pi, fi in zip(p, f)]
                q = [qi + 0.5 * h * pi / mi for qi, pi, mi in zip(q, p, m)]
        return q, p

    return port


verdict(check_port.run_checks(make_port(), out=lambda _: None) == 0, "a correct independent port (lists, force recomputed each step) passes")

MUTANTS = {
    "force sign flipped (F = +grad V)": make_port(sign=-1.0),
    "momentum used as velocity (mass ignored)": make_port(use_mass=False),
    "full kicks instead of half kicks": make_port(half_kicks=False),
    "second half kick missing": make_port(second_kick=False),
    "KDK and DKD swapped": make_port(swap_scheme=True),
}
for name, port in MUTANTS.items():
    caught = []
    for i, case in enumerate(stored["cases"]):
        q, p = port(case["q0"], case["p0"], case["h"], case["n_steps"], stored["problems"][case["problem"]]["mass"],
                    check_port._force(case["problem"]), case["scheme"])
        err = max(abs(a - b) for a, b in zip(list(q) + list(p), case["expected"]["q"] + case["expected"]["p"]))
        if err > case["tol"]:
            caught.append(i)
    verdict(len(caught) > 0, f"broken port caught by the fixed cases: {name} (fails {len(caught)} of {len(stored['cases'])})")

sys.exit(1 if failures else 0)
