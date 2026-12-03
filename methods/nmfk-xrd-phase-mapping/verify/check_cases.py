# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify NMFk portable cases and a representative broken shift convention."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).parents[1]

spec = importlib.util.spec_from_file_location("nmfk", ROOT / "reference" / "nmfk.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)

check_spec = importlib.util.spec_from_file_location("check_port", ROOT / "checks" / "check_port.py")
check_port = importlib.util.module_from_spec(check_spec)
check_spec.loader.exec_module(check_port)

assert check_port.run_checks(reference, out=lambda *_: None) == 0


class Broken:
    multiplicative_step = staticmethod(reference.multiplicative_step)
    relative_reconstruction_error = staticmethod(reference.relative_reconstruction_error)

    @staticmethod
    def best_shift_correlation(a, b, max_shift):
        shift, corr = reference.best_shift_correlation(a, b, max_shift)
        return [-shift, corr]


assert check_port.run_checks(Broken, out=lambda *_: None) > 0
print("PASS cases reproduce the reference and reject a reversed shift-sign convention")
