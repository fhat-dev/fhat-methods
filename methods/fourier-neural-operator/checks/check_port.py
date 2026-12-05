# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check the fixtures and transfer of a retained Fourier mode to a second grid."""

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


def passes(case, ports):
    try:
        return close(ports[case["operation"]](*deepcopy(case["args"])),
                     case["expected"], case["tol"])
    except (ArithmeticError, IndexError, TypeError, ValueError):
        return False


def transfer_cases():
    modes = [[[[0.0, 0.0]]], [[[0.0, 1.0]]]]
    for size in (9, 16):
        phase = [2 * math.pi * j / size for j in range(size)]
        # The phase rotation sends cos(x) to -sin(x); mode 3 is outside the spectral branch.
        values = [[math.cos(x) + 0.4 * math.cos(3 * x)] for x in phase]
        yield dict(name=f"retained mode with a phase rotation on {size} nodes",
                   operation="spectral", args=[values, modes],
                   expected=[[-math.sin(x)] for x in phase], tol=2e-12)


def run(ports):
    cases = [*json.loads(CASES.read_text())["cases"], *transfer_cases()]
    failed = 0
    for case in cases:
        passed = passes(case, ports)
        failed += not passed
        print(f"{'PASS' if passed else 'FAIL'} {case['name']}")
    print(f"{len(cases) - failed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    if not (Path.cwd() / "port_adapter.py").is_file():
        raise SystemExit("Create port_adapter.py in the working directory using checks/cases.json.")
    sys.path.insert(0, str(Path.cwd()))
    from port_adapter import predict, spectral

    sys.exit(int(run({"predict": predict, "spectral": spectral}) != 0))
