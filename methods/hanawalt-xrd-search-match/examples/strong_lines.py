# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Use a reduced selection of peak data from Hanawalt (1986), Fig. 2."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "reference"))
from hanawalt import search_match

# Five observed lines and four yttria lines from the work form.
observed = [[3.061, 100], [3.198, 78], [1.874, 31], [1.598, 22], [2.650, 17]]
reference = [[3.060, 100], [1.874, 46], [1.599, 31], [2.652, 30]]
if __name__ == "__main__":
    best = search_match(observed, {"Y2O3": reference}, 0.01)[0]
    print(f"{best['phase']}: {best['matched']} of {len(reference)} selected reference lines")
