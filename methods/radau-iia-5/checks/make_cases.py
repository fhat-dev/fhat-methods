# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Print Radau step fixtures for multiple interior evaluation times."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from check_port import result
from radau_iia_5 import step


def build():
    tests = [
        ("forced", 0.4, (0.7,), 0.45), ("coupled", 0.3, (0.4, -0.3), 0.31),
        ("stiff", 0.0, (1.0,), 0.05), ("damped", 1.2, (0.6,), -0.38),
    ]
    cases = []
    for problem, t, y, h in tests:
        case = {"problem": problem, "t": t, "y": y, "h": h, "theta": [0, 0.17, 0.44, 0.88, 1], "tol": 3e-12}
        case["expected"] = result(step, case)
        cases.append(case)
    return {
        "format": 1, "method": "radau-iia-5", "version": "0.1.0",
        "interface": ("step(f,J,t,y,h) -> (endpoint, dense). dense(theta) evaluates on one step by fractional time. "
                      "Expected records list the endpoint first, then one state per theta in the listed order."),
        "problems": {
            "forced": "f(t,y) = [t^3-y[0]], J=[[-1]].",
            "coupled": "f(t,y)=[-2*y[0]+y[1]^2+t,-y[0]-3*y[1]+t^2], J=[[-2,2*y[1]],[-1,-3]].",
            "stiff": "f(t,y)=[-1e4*y[0]], J=[[-1e4]].",
            "damped": "f(t,y)=[-y[0]], J=[[-1]].",
        },
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
