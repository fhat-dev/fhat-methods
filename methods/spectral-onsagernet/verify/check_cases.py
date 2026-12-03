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

fixture = next(case for case in stored["cases"] if case["operation"] == "wave_loss_gradient")
inputs = fixture["inputs"]
weights = inputs["weights"]
for j, expected in enumerate(fixture["expected"][1]):
    plus, minus = weights.copy(), weights.copy()
    epsilon = 1e-5
    plus[j] += epsilon
    minus[j] -= epsilon
    forward = reference.wave_loss_gradient(**{**inputs, "weights": plus})[0]
    backward = reference.wave_loss_gradient(**{**inputs, "weights": minus})[0]
    assert abs((forward-backward)/(2*epsilon)-expected) < 2e-8
print("PASS weight derivatives against centered differences of the training loss")

def skew_sign(mu,real_head,imag_head):
    return reference.transport(mu,real_head,[-x for x in imag_head])


def grid_gradient(u,length,alpha,beta,local,spectral):
    energy,mu = reference.energy_force(u,length,alpha,beta,local,spectral)
    return [energy,[v*length/len(u) for v in mu]]


def last_window(states,horizon,**kwargs):
    return reference.rollout_loss(states[-horizon-1:],horizon,**kwargs)


mutants = [("reversed wave", "transport",skew_sign),("grid gradient as force","energy_force",grid_gradient),
           ("only last training window","rollout_loss",last_window)]

def detached_first_step(amplitudes, horizon, **kwargs):
    assert horizon == 2
    loss, grad = reference.wave_loss_gradient(amplitudes, horizon, **kwargs)
    _, one_step = reference.wave_loss_gradient(amplitudes[:-1], 1, **kwargs)
    return [loss, [(all_steps+first)/2 for all_steps, first in zip(grad, one_step)]]


mutants.append(("detached earlier rollout state", "wave_loss_gradient", detached_first_step))
for label, operation, mutant in mutants:
    port = SimpleNamespace(**{**vars(reference), operation: mutant})
    caught = check_port.failed_cases(port, stored["cases"])
    assert caught, f"fixed cases missed {label}"
    print(f"PASS caught {label}: {caught[0]}")
