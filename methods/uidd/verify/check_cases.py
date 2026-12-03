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

fixture = next(case for case in stored["cases"] if case["operation"] == "diffusion_loss_gradient")
inputs = fixture["inputs"]
weights = inputs["weights"]
for j, expected in enumerate(fixture["expected"][1]):
    plus, minus = weights.copy(), weights.copy()
    epsilon = 1e-5
    plus[j] += epsilon
    minus[j] -= epsilon
    forward = reference.diffusion_loss_gradient(**{**inputs, "weights": plus})[0]
    backward = reference.diffusion_loss_gradient(**{**inputs, "weights": minus})[0]
    assert abs((forward-backward)/(2*epsilon)-expected) < 2e-8
print("PASS weight derivatives against centered differences of the training loss")

def wrong_div(grad_v,sigma,bands,div_m,div_w):
    return reference.decompose(grad_v,sigma,bands,[-a for a in div_m],[-a for a in div_w])


def wrong_band(grad_v,sigma,bands,div_m,div_w):
    return reference.decompose(grad_v,sigma,[-a for a in bands],div_m,div_w)


def double_mobility(irreversible,sigma):
    return reference.local_epr(irreversible,sigma)/2


mutants = [("subtracted divergences","decompose",wrong_div),("transposed skew","decompose",wrong_band),
           ("missing one half in mobility","local_epr",double_mobility)]

def detached_divergence(pairs, weights):
    from math import tanh

    loss, grad = reference.diffusion_loss_gradient(pairs, weights)
    stiffness, noise = weights
    omitted = 0.
    for (start,), (end,), lag in pairs:
        t = tanh(start)
        amplitude = noise*(1+.2*t)
        div_m = amplitude*noise*.2*(1-t*t)
        force = div_m-.5*amplitude**2*stiffness*start
        residual = end-start-lag*force
        omitted += (-residual/amplitude**2)*(2*div_m/noise)
    return [loss, [grad[0], grad[1]-omitted/len(pairs)]]


mutants.append(("detached mobility divergence", "diffusion_loss_gradient", detached_divergence))
for label, operation, mutant in mutants:
    port = SimpleNamespace(**{**vars(reference), operation: mutant})
    caught = check_port.failed_cases(port, stored["cases"])
    assert caught, f"fixed cases missed {label}"
    print(f"PASS caught {label}: {caught[0]}")
