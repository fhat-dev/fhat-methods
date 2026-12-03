# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check a Hanawalt search-match port in port_adapter.py."""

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
    if case["operation"] == "goodness_of_match":
        diff = abs(float(result) - float(expected))
        return math.isfinite(diff) and diff <= case["tol"], f"difference {diff:.2e}"
    if len(result) != len(expected):
        return False, "wrong number of ranked candidates"
    worst = 0.0
    for got, want in zip(result, expected, strict=True):
        if got[0] != want[0]:
            return False, f"candidate order differs: {got[0]} != {want[0]}"
        worst = max(worst, abs(float(got[1]) - float(want[1])))
    return worst <= case["tol"], f"max score difference {worst:.2e}"


def run_checks(port, out=print):
    failures = 0
    for case in load_cases()["cases"]:
        try:
            ok, detail = fixed_case(port, case)
        except Exception as exc:
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        failures += not ok
        out(f"{'PASS' if ok else 'FAIL'} case {case['name']} ({detail})")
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
