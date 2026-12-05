# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Learn a small graph kernel and evaluate it on an irregular quadrature grid."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from poisson_kernel import ERROR_LIMIT, experiment


if __name__ == "__main__":
    _, error = experiment()
    passed = error < ERROR_LIMIT
    print(f"{'PASS' if passed else 'FAIL'} held-out Poisson graph and forcing (max error < {ERROR_LIMIT:g})")
    sys.exit(0 if passed else 1)
