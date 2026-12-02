# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check fixture regeneration, the actual reference and realistic porting mistakes."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))
import check_port
import make_cases

reference = make_cases.reference
stored = json.loads(check_port.CASES.read_text())
rebuilt = json.loads(json.dumps(make_cases.build()))
assert stored.keys() == rebuilt.keys()
assert {k: v for k, v in stored.items() if k != "cases"} == {k: v for k, v in rebuilt.items() if k != "cases"}
for original, fresh in zip(stored["cases"], rebuilt["cases"], strict=True):
    assert {k: v for k, v in original.items() if k != "expected"} == {k: v for k, v in fresh.items() if k != "expected"}
    assert check_port.close(fresh["expected"], original["expected"], original["tol"])
assert check_port.run(reference) == 0

def reverse_skew(grad_v, lower, upper, drive, alpha=0.0):
    return reference.drift(grad_v, lower, [[-v for v in row] for row in upper], drive, alpha)


def omit_force(grad_v, lower, upper, drive, alpha=0.0):
    return reference.drift(grad_v, lower, upper, [0.]*len(drive), alpha)


def omit_floor(x, lift, jacobian, beta=0.0):
    return reference.potential(x, lift, jacobian, 0.)

mutants = [("reversed skew sign", "drift", reverse_skew),
           ("dropped drive", "drift", omit_force), ("dropped potential floor", "potential", omit_floor)]

for label, operation, mutant in mutants:
    port = SimpleNamespace(**{**vars(reference), operation: mutant})
    caught = check_port.failed_cases(port, stored["cases"])
    assert caught, f"fixed cases missed {label}"
    print(f"PASS caught {label}: {caught[0]}")
