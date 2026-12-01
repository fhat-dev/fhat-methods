# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Print checks/cases.json, computed with the reference implementation.

Regenerate from the skill folder with uv run checks/make_cases.py > checks/cases.json.
"""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
from yoshida4 import integrate  # noqa: E402

PROBLEMS = {
    "harmonic": {
        "description": "One unit-mass oscillator with nonzero initial position and momentum",
        "force": "F_i(q) = -k_i * q_i",
        "k": [1.0],
        "mass": [1.0],
    },
    "two-mass": {
        "description": "Uncoupled springs with different non-unit masses and frequencies",
        "force": "F_i(q) = -k_i * q_i",
        "k": [2.0, 8.0],
        "mass": [2.0, 0.5],
    },
    "kepler": {
        "description": "Planar Kepler problem with unit gravitational parameter and an eccentric orbit",
        "force": "F(q) = -q / (q[0]**2 + q[1]**2)**1.5",
        "mass": [1.0, 1.0],
    },
}

SPECS = [
    ("harmonic", [0.8], [-0.6], 0.3, 1),
    ("two-mass", [1.0, -0.5], [0.3, 0.2], 0.075, 17),
    ("kepler", [0.5, 0.0], [0.0, math.sqrt(3.0)], 0.04, 23),
    ("kepler", [0.5, 0.0], [0.0, math.sqrt(3.0)], -0.04, 23),
    ("two-mass", [1.0, -0.5], [0.3, 0.2], 0.075, 0),
]


def force_for(problem):
    if problem == "kepler":
        def gravity(q):
            radius_squared = q[0] * q[0] + q[1] * q[1]
            r3 = radius_squared * math.sqrt(radius_squared)
            return [-qi / r3 for qi in q]

        return gravity
    k = PROBLEMS[problem]["k"]
    return lambda q: [-ki * qi for ki, qi in zip(k, q, strict=True)]


def build():
    meta = (ROOT / "meta.yaml").read_text()
    version = next(line.split(":", 1)[1].strip() for line in meta.splitlines() if line.startswith("version:"))
    cases = []
    for scheme in ("kdk", "dkd"):
        for problem, q0, p0, h, n_steps in SPECS:
            _, q, p = integrate(
                q0, p0, h, n_steps, PROBLEMS[problem]["mass"], force_for(problem), scheme=scheme
            )[-1]
            cases.append({
                "problem": problem, "scheme": scheme, "q0": q0, "p0": p0, "h": h, "n_steps": n_steps,
                "expected": {"q": list(q), "p": list(p)}, "tol": 1e-12,
            })
    return {
        "format": 1,
        "method": "yoshida4",
        "version": version,
        "interface": (
            "integrate(q0, p0, h, n_steps, mass, force, scheme) -> (q, p): advance exactly n_steps fixed "
            "Yoshida fourth-order steps of size h (which may be negative). 'kdk' composes kick-drift-kick "
            "Verlet and 'dkd' composes drift-kick-drift Verlet. q0, p0, and mass are real vectors with one "
            "positive mass per coordinate. p_i = mass_i * v_i is canonical momentum, and force(q) gives F(q), "
            "the negative potential gradient, in force units. Return synchronized positions and momenta at "
            "the final full step, or the inputs when n_steps is zero."
        ),
        "comparison": "Pass when the lengths match and every component differs from expected by at most tol (absolute).",
        "problems": PROBLEMS,
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
