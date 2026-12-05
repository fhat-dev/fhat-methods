# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Run the portable DeepONet cases against a user's adapter."""

import json
import math
import sys
from copy import deepcopy
from pathlib import Path

CASES = Path(__file__).with_name("cases.json")


def close(actual, expected, tolerance):
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            close(a, b, tolerance) for a, b in zip(actual, expected, strict=True))
    return math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0)


def passes(case, predict):
    try:
        return close(predict(*deepcopy(case["args"])), case["expected"], case["tol"])
    except (ArithmeticError, IndexError, TypeError, ValueError):
        return False


def run(predict):
    cases = json.loads(CASES.read_text())["cases"]
    failed = 0
    for case in cases:
        passed = passes(case, predict)
        failed += not passed
        print(f"{'PASS' if passed else 'FAIL'} {case['name']}")
    print(f"{len(cases) - failed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    if not (Path.cwd() / "port_adapter.py").is_file():
        raise SystemExit("Create port_adapter.py in the working directory using checks/cases.json.")
    sys.path.insert(0, str(Path.cwd()))
    from port_adapter import predict

    sys.exit(int(run(predict) != 0))
