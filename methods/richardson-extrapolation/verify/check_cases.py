# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify regenerated fixtures and demonstrate six mistakes they detect."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "reference"), str(ROOT / "checks")]
import check_port
import make_cases
import richardson


def make_port(*, wrong_sign=False, no_subtraction=False, binary_only=False,
              round_order=False, reversed_gaps=False, ignore_oscillation=False,
              accept_inverted_ratio=False, accept_nonpositive_order=False, accept_equal_gaps=False):
    def extrapolate(coarse, fine, ratio, order):
        if ratio == 1 or (ratio < 1 and not accept_inverted_ratio) or (order <= 0 and not accept_nonpositive_order):
            raise ValueError("need ratio greater than one and positive order")
        base = 2 if binary_only else ratio
        denominator = base**order - (0 if no_subtraction else 1)
        correction = (fine-coarse) / denominator
        return fine + correction, correction if wrong_sign else -correction

    def observed_order(coarse, middle, fine, ratio):
        first, second = coarse-middle, middle-fine
        equal_gaps = abs(first) == abs(second)
        if (ratio == 1 or (ratio < 1 and not accept_inverted_ratio)
                or abs(first) < abs(second) or (equal_gaps and not accept_equal_gaps) or second == 0
                or (not ignore_oscillation and (first < 0) != (second < 0))):
            raise ValueError("invalid refinement")
        magnitude = abs(first / second)
        order = math.log(1/magnitude if reversed_gaps else magnitude, ratio)
        return round(order) if round_order else order

    return SimpleNamespace(extrapolate=extrapolate, observed_order=observed_order)


def verify_fixture_data():
    stored = check_port.load_cases()
    generated = json.loads(json.dumps(make_cases.build()))
    stored_cases = stored.pop("cases")
    generated_cases = generated.pop("cases")
    assert stored == generated
    for saved, fresh in zip(stored_cases, generated_cases, strict=True):
        a = saved.pop("expected")
        b = fresh.pop("expected")
        assert saved == fresh
        if isinstance(a, dict):
            assert a == b
        else:
            a, b = (a, b) if isinstance(a, list) else ([a], [b])
            assert all(math.isclose(x, y, rel_tol=0, abs_tol=2e-15) for x, y in zip(a, b, strict=True))
    print("PASS regenerated cases match the stored fixtures within rounding")


if __name__ == "__main__":
    verify_fixture_data()
    assert check_port.run_checks(richardson) == 0
    assert check_port.run_checks(make_port(), out=lambda _: None) == 0
    print("PASS independent arithmetic passes the checker")
    for name, port in (
        ("returning correction as signed error", make_port(wrong_sign=True)),
        ("denominator is ratio**order without subtracting one", make_port(no_subtraction=True)),
        ("hard-coded refinement ratio two", make_port(binary_only=True)),
        ("rounding the observed order to an integer", make_port(round_order=True)),
        ("successive differences in reversed order", make_port(reversed_gaps=True)),
        ("taking absolute values before testing for oscillation", make_port(ignore_oscillation=True)),
        ("accepting inverted refinement ratios", make_port(accept_inverted_ratio=True)),
        ("accepting nonpositive order", make_port(accept_nonpositive_order=True)),
        ("accepting equal nonzero gaps", make_port(accept_equal_gaps=True)),
    ):
        failures = check_port.run_checks(port, out=lambda _: None, fixed_only=True)
        assert failures > 0, name
        print(f"PASS fixed cases catch {name} ({failures} failures)")
