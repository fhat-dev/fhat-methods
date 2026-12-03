# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Regenerate portable NMFk component cases from the reference."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("nmfk", ROOT / "reference" / "nmfk.py")
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)

path = Path(__file__).with_name("cases.json")
data = json.loads(path.read_text())
for case in data["cases"]:
    case["expected"] = getattr(MOD, case["operation"])(*case["args"])
print(json.dumps(data, indent=2))
