# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Run portable fixed cases and additional method properties on port_adapter.py."""

import json
import math
import sys
from pathlib import Path

from properties import check_properties

CASES = Path(__file__).with_name("cases.json")


def close(actual, expected, tol):
    if isinstance(expected, list):
        return (hasattr(actual, "__len__") and len(actual) == len(expected)
                and all(close(a, b, tol) for a, b in zip(actual, expected)))
    return math.isfinite(actual) and abs(actual - expected) <= tol


def failed_cases(port, cases):
    failures = []
    for case in cases:
        try:
            actual = getattr(port, case["operation"])(**case["inputs"])
            if not close(actual, case["expected"], case["tol"]):
                failures.append(case["name"])
        except (AttributeError, TypeError, ValueError, ArithmeticError, IndexError) as exc:
            failures.append(f"{case['name']} ({exc})")
    return failures


def run(port):
    cases = json.loads(CASES.read_text())["cases"]
    failures = failed_cases(port, cases)
    failures.extend(check_properties(port))
    if failures:
        print("FAIL " + ", ".join(failures))
        return 1
    print(f"PASS {len(cases)} fixed cases and the independent property checks")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    import port_adapter
    sys.exit(run(port_adapter))
