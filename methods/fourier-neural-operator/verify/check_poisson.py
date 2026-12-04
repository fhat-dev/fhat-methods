# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Train on small analytic PDE families and check errors on two resolutions."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from poisson import LINEAR_ERROR_LIMITS, held_out_errors, train_poisson


def main():
    for name, nonlinear, overall_limit, band_limit in (
        ("Poisson", False, *LINEAR_ERROR_LIMITS),
        ("Poisson with nonlinear forcing", True, 0.10, 0.30),
    ):
        model, retained = train_poisson(nonlinear)
        for size, (overall, above_cutoff) in held_out_errors(model, retained, nonlinear):
            print(f"{name}, N={size}: overall {overall:.5f}, above cutoff {above_cutoff:.5f}")
            assert overall < overall_limit, (name, size, overall, overall_limit)
            assert above_cutoff < band_limit, (name, size, above_cutoff, band_limit)


if __name__ == "__main__":
    main()
