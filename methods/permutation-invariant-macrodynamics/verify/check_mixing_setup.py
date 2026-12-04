# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Recompute the published mixing experiment's initial particle counts."""

from math import floor, sqrt

# The pinned LAMMPS inputs use a 2D square lattice at density 0.50,
# with its origin at the lower corner of each reflecting box.
spacing = 1/sqrt(.50)
for height, expected in ((32,529),(26,437)):
    columns = floor(32/spacing)+1
    rows = floor(height/spacing)+1
    assert columns*rows == expected
    print(f"mixing setup 32 x {height}: {columns} x {rows} = {expected} particles")
