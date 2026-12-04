# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Fit on one grid and use the same FNO weights on a finer grid."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from poisson import held_out_errors, train_poisson


if __name__ == "__main__":
    model, modes = train_poisson(nonlinear=False)
    for size, (overall, above_cutoff) in held_out_errors(model, modes, nonlinear=False):
        print(f"N={size}: relative L2 {overall:.4f}, above-cutoff relative L2 {above_cutoff:.4f}")
