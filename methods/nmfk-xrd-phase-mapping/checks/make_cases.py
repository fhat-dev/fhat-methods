# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Regenerate portable NMFk component cases from the reference."""

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "reference"))
import nmfk


def regenerate(data):
    regenerated = copy.deepcopy(data)
    for case in regenerated["cases"]:
        case["expected"] = getattr(nmfk, case["operation"])(*case["args"])
    return regenerated


if __name__ == "__main__":
    path = Path(__file__).with_name("cases.json")
    print(json.dumps(regenerate(json.loads(path.read_text())), indent=2))
