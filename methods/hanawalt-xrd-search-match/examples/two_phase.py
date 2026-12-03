# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Small qualitative two-phase Hanawalt search example."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("hanawalt", ROOT / "reference" / "hanawalt.py")
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)

library = {
    "phase-A": [[3.0, 100], [2.0, 80], [1.5, 60], [1.2, 40]],
    "phase-B": [[2.7, 100], [1.8, 80], [1.35, 60], [0.95, 40]],
}
mixture = [
    [3.0, 100], [2.0, 80], [1.5, 60], [1.2, 40],
    [2.7, 70], [1.8, 55], [1.35, 45], [0.95, 30],
]

for name, score in MOD.identify_phases(
    mixture, library, 0.02, confirm_lines=4, min_score=3000
):
    print(f"{name}: {score:.0f}")
