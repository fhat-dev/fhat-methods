# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check a reduced source example and mathematical properties of lookup."""

from math import isclose
import sys
from pathlib import Path

root = Path(__file__).parents[1]
sys.path.insert(0, str(root / "reference"))
sys.path.insert(0, str(root / "examples"))
from hanawalt import search_match
from strong_lines import observed, reference

# Fig. 2 has prime 3.061 Å, second yttria line 1.874 Å and reference card 25-1200.
result = search_match(observed, {"Y2O3": reference}, 0.01)
assert [candidate["phase"] for candidate in result] == ["Y2O3"]
assert max(observed, key=lambda line: line[1])[0] == 3.061
assert sorted(reference, key=lambda line: -line[1])[1][0] == 1.874
assert result[0]["matched"] == 4
rescaled = search_match([[d, i * 7] for d, i in observed], {"Y2O3": reference}, 0.01)
assert isclose(result[0]["score"], rescaled[0]["score"], rel_tol=0, abs_tol=1e-12)
assert 0 < result[0]["observed_coverage"] < 1

# The single observed line at 3.02 Å is in range of both reference anchors.
assert not search_match([[4, 100], [3.02, 40], [1, 10]],
                        {"overlap": [[4, 100], [3, 60], [3.04, 70]]}, 0.025)

print("PASS Hanawalt Fig. 2 reduced yttria lookup, gain invariance and distinct peak assignment")
