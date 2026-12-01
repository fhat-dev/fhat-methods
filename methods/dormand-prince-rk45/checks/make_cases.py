# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Print the format-1 fixed cases. Run from the skill directory."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
from dopri5 import solve, step
from check_port import rhs

PROBLEMS = {
    "exp": "y'[0] = y[0]",
    "quartic": "y'[0] = 4*t**3",
    "coupled": "y'[0] = y[1] + t*y[0], y'[1] = -y[0]**2 + t/2",
}


def build():
    version = next(line.split(": ", 1)[1] for line in (ROOT / "meta.yaml").read_text().splitlines()
                   if line.startswith("version: "))
    cases = []
    for problem, t, y, h in (
        ("exp", 0.0, [1.0], 0.5),
        ("coupled", 0.4, [0.8, -0.35], 0.32),
        ("coupled", 0.8, [-0.17, 0.63], -0.41),
    ):
        trial = step(rhs(problem), t, y, h)
        cases.append(dict(name=f"{problem} h={h}", operation="step", problem=problem,
                          input=dict(t=t, y=y, h=h), expected=dict(y5=trial.y5, y4=trial.y4), tol=2e-13))
    params = dict(t0=1.0, y0=[3.0], t_end=0.0, first_step=0.81, rtol=1e-5, atol=1e-8,
                  output_times=[1.0, 0.863, 0.52, 0.19, 0.0])
    result = solve(rhs("quartic"), **params)
    cases.append(dict(name="backward quartic dense output", operation="solve", problem="quartic",
                      input=params, expected=dict(values=result.values), tol=2e-12))
    return {
        "format": 1, "method": "dormand-prince-rk45", "version": version,
        "interface": (
            "step(fun, t, y, h) -> (y5, y4): take one unconditional signed RK5(4)7M trial and return both "
            "endpoints. solve(fun, t0, y0, t_end, first_step, rtol, atol, output_times) -> "
            "(times, values, rejected): times contains t0 and every accepted endpoint, values contains "
            "one state per requested time in integration order, and rejected counts discarded trials. "
            "first_step is a positive magnitude. fun(t,y) returns a real vector of the same length as y. "
            "atol can be a positive scalar or a positive vector with one entry per component. "
            "For library variants without the original fourth-order endpoint, set CHECK_EMBEDDED=False "
            "in the adapter and return (y5, None) from step."
        ),
        "comparison": "Compare every listed component at the absolute tolerance tol, independent of adaptive mesh.",
        "problems": PROBLEMS,
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
