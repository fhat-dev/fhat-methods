# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Print the format-1 cases from the reference arithmetic."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "reference"))
from richardson import extrapolate, observed_order

SPECS = (
    ("positive signed fine error", "extrapolate", (2.048, 2.012, 2, 2)),
    ("negative error, nonbinary ratio and fractional order", "extrapolate", (-3.375, -3.125, 9, 0.5)),
    ("finite result for a near-unit refinement ratio", "extrapolate", (1.000001, 1.0, 1.0001, 1)),
    ("identical results with known order", "extrapolate", (4.0, 4.0, 2, 2)),
    ("fractional observed order on decreasing data", "observed_order", (1.5, 1.0625, 1.0078125, 4)),
    ("observed order on increasing data", "observed_order", (0.5, 0.875, 0.96875, 2)),
    ("oscillating differences", "observed_order", (0.9, 1.025, 0.999, 2)),
    ("identical values cannot determine order", "observed_order", (1.0, 1.0, 1.0, 2)),
    ("nonshrinking differences", "observed_order", (2.0, 1.9, 1.7, 2)),
    ("invalid unit refinement ratio", "extrapolate", (2.0, 1.0, 1, 2)),
    ("inverted extrapolation ratio", "extrapolate", (2.048, 2.012, 0.5, 2)),
    ("zero extrapolation order", "extrapolate", (2.048, 2.012, 2, 0)),
    ("negative extrapolation order", "extrapolate", (2.048, 2.012, 2, -1)),
    ("inverted order-estimation ratio", "observed_order", (2.048, 2.012, 2.003, 0.5)),
    ("unit order-estimation ratio", "observed_order", (2.048, 2.012, 2.003, 1)),
    ("equal nonzero successive gaps", "observed_order", (3.0, 2.0, 1.0, 2)),
)


def build():
    version = next(line.split(": ", 1)[1] for line in (ROOT / "meta.yaml").read_text().splitlines()
                   if line.startswith("version: "))
    cases = []
    for name, operation, args in SPECS:
        func = extrapolate if operation == "extrapolate" else observed_order
        try:
            expected = func(*args)
        except ValueError:
            expected = {"error": "ValueError"}
        cases.append(dict(name=name, operation=operation, args=args, expected=expected, tol=2e-13))
    return {
        "format": 1, "method": "richardson-extrapolation", "version": version,
        "interface": (
            "extrapolate(coarse, fine, ratio, order) -> (improved, estimated_signed_fine_error); "
            "observed_order(coarse, middle, fine, ratio) -> p. For both, inputs are real scalars in "
            "coarse-to-fine grid order and ratio is coarse spacing / fine spacing, > 1. For observed_order "
            "ratio is the common ratio of both successive spacings. Signed error means fine minus exact. "
            "Reject invalid inputs with ValueError."
        ),
        "comparison": "Expected exceptions must match. Compare numeric results componentwise at absolute tol.",
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=1))
