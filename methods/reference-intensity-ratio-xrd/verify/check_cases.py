# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify portable fixtures and reject representative broken ports."""

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "checks"))
sys.path.insert(0, str(ROOT / "reference"))
import check_port
import make_cases
import rir


def verify(mutants):
    stored = check_port.load_cases()
    generated = make_cases.generate()
    assert {key: value for key, value in stored.items() if key != "cases"} == {
        key: value for key, value in generated.items() if key != "cases"
    }
    for saved, actual in zip(stored["cases"], generated["cases"], strict=True):
        assert {key: value for key, value in saved.items() if key != "expected"} == {
            key: value for key, value in actual.items() if key != "expected"
        }
        assert check_port.agrees(actual["expected"], saved["expected"], saved["tol"]), saved["name"]
    assert check_port.run_checks(rir, out=lambda *_: None) == 0
    print(f"PASS {len(stored['cases'])} portable cases regenerate and accept the reference")

    by_name = {case["name"]: case for case in stored["cases"]}
    operations = {case["operation"] for case in stored["cases"]}
    reference = {operation: getattr(rir, operation) for operation in operations}
    for case_name, change, broken in mutants:
        case = by_name[case_name]
        result = broken(*case["args"])
        assert not check_port.agrees(result, case["expected"], case["tol"]), change
        adapter = SimpleNamespace(**(reference | {case["operation"]: broken}))
        lines = []
        assert check_port.run_checks(adapter, out=lines.append) > 0
        assert f"FAIL {case_name}" in lines, change
        print(f"PASS rejects {change}")


def multiply_by_rir(areas, rirs, relative):
    return rir.phase_fractions(areas, [1 / k for k in rirs], relative)


def ignore_relative(areas, rirs, relative):
    return rir.phase_fractions(areas, rirs, [1] * len(relative))


def ignore_standard_relative(areas, rirs, relative, area, standard_relative, fraction, standard_rir=1.0):
    return rir.spiked_fractions(areas, rirs, relative, area, 1, fraction, standard_rir)


def force_closed_spike(areas, rirs, relative, area, standard_relative, fraction, standard_rir=1.0):
    return [f * (1 - fraction) for f in rir.phase_fractions(areas, rirs, relative)]


def discard_spiked_basis(areas, rirs, relative, area, standard_relative, fraction, standard_rir=1.0):
    values = rir.spiked_fractions(areas, rirs, relative, area, standard_relative, fraction, standard_rir)
    return [f / (1 - fraction) for f in values]


def ignore_spike_reference(areas, rirs, relative, area, standard_relative, fraction, standard_rir=1.0):
    return rir.spiked_fractions(areas, rirs, relative, area, standard_relative, fraction)


verify([
    ("unequal RIRs and relative lines in closure", "multiplication by RIR", multiply_by_rir),
    ("unequal RIRs and relative lines in closure", "missing analyte line correction", ignore_relative),
    ("non-strongest lines for analyte and spike", "missing spike line correction", ignore_standard_relative),
    ("spike differs from the RIR reference phase", "ignoring the spike RIR", ignore_spike_reference),
    ("Davis Table 2 spiked fractions", "forced closure of the spiked mixture", force_closed_spike),
    ("Davis Table 2 spiked fractions", "original-sample fractions returned for a spiked request", discard_spiked_basis),
])
