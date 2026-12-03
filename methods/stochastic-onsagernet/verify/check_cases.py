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

def wrong_lag(start,end,dt,velocity,sigma):
    return reference.transition(start,end,1.0,velocity,sigma)


def diagonal_only(start,end,dt,velocity,sigma):
    factor = [[v if i==j else 0.0 for j,v in enumerate(row)] for i,row in enumerate(sigma)]
    return reference.transition(start,end,dt,velocity,factor)


def no_residual(x,observed,projection,residual):
    return reference.coordinates(x,observed,projection,[0.]*len(residual))


mutants = [("unit lag", "transition",wrong_lag),("dropped correlations","transition",diagonal_only),
           ("lost encoder residual","coordinates",no_residual)]

for label, operation, mutant in mutants:
    port = SimpleNamespace(**{**vars(reference), operation: mutant})
    caught = check_port.failed_cases(port, stored["cases"])
    assert caught, f"fixed cases missed {label}"
    print(f"PASS caught {label}: {caught[0]}")
