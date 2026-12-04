# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Fit on one grid and use the same FNO weights on a finer grid."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from poisson import LINEAR_ERROR_LIMITS, held_out_errors, train_poisson


if __name__ == "__main__":
    model, modes = train_poisson(nonlinear=False)
    overall_limit, band_limit = LINEAR_ERROR_LIMITS
    passed = True
    for size, (overall, above_cutoff) in held_out_errors(model, modes, nonlinear=False):
        overall_ok = overall < overall_limit
        band_ok = above_cutoff < band_limit
        print(f"N={size}: overall {'PASS' if overall_ok else 'FAIL'} (<{overall_limit:g}), "
              f"above cutoff {'PASS' if band_ok else 'FAIL'} (<{band_limit:g})")
        passed = passed and overall_ok and band_ok
    sys.exit(0 if passed else 1)
