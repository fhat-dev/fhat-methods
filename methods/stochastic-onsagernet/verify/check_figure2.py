# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Relative L2 of the Figure 2 fast-group ensemble mean, Supplementary Table 2."""
import csv
from math import fsum, sqrt
from pathlib import Path

with Path(__file__).with_name("fig2_fast_means.csv").open() as stream:
    rows = list(csv.DictReader(stream))
assert [int(r["sample"]) for r in rows] == list(range(1001))
observed = [float(r["observed_mean"]) for r in rows]
predicted = [float(r["predicted_mean"]) for r in rows]
error = sqrt(fsum((a-b)**2 for a,b in zip(observed,predicted)) / fsum(a*a for a in observed))
print(f"fast mean relative L2 = {100*error:.6f}% (Supplementary Table 2: 0.388%)")
assert abs(100*error - 0.388) < 0.0005
assert abs(max(observed) - 247.1699) < 1e-8
