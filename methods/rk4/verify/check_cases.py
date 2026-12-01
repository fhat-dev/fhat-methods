# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check fixture regeneration and reject plausible RK4 porting mistakes."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "checks"), str(ROOT / "reference")]
import check_port
import make_cases
from rk4 import step


def make_port(*, midtime=0.5, repeat_midpoint=False, final_midstate=False,
              equal_weights=False, negative_midpoint=False, unsigned_step=False):
    def trial(f, t, y, h):
        if unsigned_step:
            h = abs(h)

        def shifted(weight, derivative):
            return [x + weight*h*k for x, k in zip(y, derivative, strict=True)]

        a = f(t, y)
        b = f(t + midtime*h, shifted(0.5, a))
        c = b if repeat_midpoint else f(t + midtime*h, shifted(-0.5 if negative_midpoint else 0.5, b))
        d = f(t + h, shifted(0.5 if final_midstate else 1, c))
        weights = (0.25,) * 4 if equal_weights else (1/6, 1/3, 1/3, 1/6)
        return [x + h*sum(w*k for w, k in zip(weights, slopes, strict=True))
                for x, slopes in zip(y, zip(a, b, c, d, strict=True), strict=True)]

    return trial


if __name__ == "__main__":
    assert check_port.load_cases() == json.loads(json.dumps(make_cases.build()))
    print("PASS regenerated cases match the stored fixtures")
    assert check_port.run_checks(step) == 0
    assert check_port.run_checks(make_port(), out=lambda _: None) == 0
    print("PASS independent list-based step passes the port checks")
    for name, mutant in (
        ("initial time used for both middle stages", make_port(midtime=0)),
        ("middle-stage derivative reused", make_port(repeat_midpoint=True)),
        ("half-step state used for the final slope", make_port(final_midstate=True)),
        ("equal weights used in the update", make_port(equal_weights=True)),
        ("negative sign on the third-stage displacement", make_port(negative_midpoint=True)),
        ("signed step replaced by its magnitude", make_port(unsigned_step=True)),
    ):
        failures = check_port.run_checks(mutant, out=lambda _: None, fixed_only=True)
        assert failures > 0, name
        print(f"PASS fixed cases catch {name} ({failures} failures)")
