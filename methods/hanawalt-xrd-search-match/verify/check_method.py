# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify core Hanawalt-style search-match claims on fixed synthetic data."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("hanawalt", ROOT / "reference" / "hanawalt.py")
H = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(H)

ref = [[3.0, 100], [2.0, 80], [1.5, 60], [1.2, 40]]
perfect = H.goodness_of_match(ref, ref, 0.02, 3, 4)
shifted = H.goodness_of_match(
    [[3.01, 100], [2.01, 80], [1.51, 60], [1.21, 40]],
    ref,
    0.02,
    3,
    4,
)
missing = H.goodness_of_match(
    [[3.0, 100], [2.0, 80], [1.2, 40]],
    ref,
    0.02,
    3,
    4,
)
assert abs(perfect - 4000.0) < 1e-10
assert abs(shifted - 1000.0) < 1e-8
assert missing == 0.0

library = {
    "phase-A": ref,
    "phase-B": [[2.7, 100], [1.8, 80], [1.35, 60], [0.95, 40]],
}
mixture = ref + [[2.7, 70], [1.8, 55], [1.35, 45], [0.95, 30]]
found = H.identify_phases(
    mixture, library, 0.02, confirm_lines=4, min_score=3000
)
assert [item[0] for item in found] == ["phase-A", "phase-B"]
print("PASS Hanawalt score decreases with peak-position error and the strong-line gate rejects a missing line")
print("PASS phase-by-phase search recovers the fixed two-phase mixture")
