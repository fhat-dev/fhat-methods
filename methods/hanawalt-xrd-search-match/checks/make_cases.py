# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Regenerate the numeric expectations in cases.json from the reference."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("hanawalt", ROOT / "reference" / "hanawalt.py")
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)

path = Path(__file__).with_name("cases.json")
data = json.loads(path.read_text())
for case in data["cases"]:
    result = getattr(MOD, case["operation"])(*case["args"])
    case["expected"] = result
print(json.dumps(data, indent=2))
