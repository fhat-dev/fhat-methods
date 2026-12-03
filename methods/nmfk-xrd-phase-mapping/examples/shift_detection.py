# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Demonstrate the NMFk peak-shift sign convention."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("nmfk", ROOT / "reference" / "nmfk.py")
N = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(N)

a = [0.0, 1.0, 2.0, 1.0, 0.0]
b = [0.0, 0.0, 1.0, 2.0, 1.0]
shift, corr = N.best_shift_correlation(a, b, 2)
print(f"shift={shift}")
print(f"correlation={corr:.3f}")
