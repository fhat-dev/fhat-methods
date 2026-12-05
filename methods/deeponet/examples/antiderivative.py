# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Fit on shared sensors and predict at new output coordinates."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from antiderivative import ERROR_LIMIT, experiment


if __name__ == "__main__":
    passed = experiment() < ERROR_LIMIT
    print(f"{'PASS' if passed else 'FAIL'} held-out inputs and queries (relative L2 < {ERROR_LIMIT:g})")
    sys.exit(0 if passed else 1)
