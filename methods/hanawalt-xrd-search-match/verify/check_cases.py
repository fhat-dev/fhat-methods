# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify portable cases against the reference and a representative broken port."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]

spec = importlib.util.spec_from_file_location("hanawalt", ROOT / "reference" / "hanawalt.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

check_spec = importlib.util.spec_from_file_location("check_port", ROOT / "checks" / "check_port.py")
check_port = importlib.util.module_from_spec(check_spec)
check_spec.loader.exec_module(check_port)

assert check_port.run_checks(reference, out=lambda *_: None) == 0


class Broken:
    @staticmethod
    def goodness_of_match(observed, reference, window, search_lines=3, confirm_lines=8):
        return 1000.0 * min(confirm_lines, len(reference))

    @staticmethod
    def rank_candidates(observed, library, window, search_lines=3, confirm_lines=8):
        return [[name, Broken.goodness_of_match(observed, ref, window, search_lines, confirm_lines)]
                for name, ref in sorted(library.items())]


assert check_port.run_checks(Broken, out=lambda *_: None) > 0
print("PASS cases reproduce the reference and reject a scorer that ignores peak windows")
