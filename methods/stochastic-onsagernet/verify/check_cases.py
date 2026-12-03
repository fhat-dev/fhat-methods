# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check fixture regeneration, the actual reference and realistic porting mistakes."""
import json
import sys
from math import log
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

fixture = next(case for case in stored["cases"] if case["operation"] == "closure_loss_gradient")
inputs = fixture["inputs"]
weights = inputs["weights"]
for j, expected in enumerate(fixture["expected"][1]):
    plus, minus = weights.copy(), weights.copy()
    epsilon = 1e-5
    plus[j] += epsilon
    minus[j] -= epsilon
    forward = reference.closure_loss_gradient(**{**inputs, "weights": plus})[0]
    backward = reference.closure_loss_gradient(**{**inputs, "weights": minus})[0]
    assert abs((forward-backward)/(2*epsilon)-expected) < 2e-8
print("PASS weight derivatives against centered differences of the training loss")

def wrong_lag(start,end,dt,velocity,sigma):
    return reference.transition(start,end,1.0,velocity,sigma)


def diagonal_only(start,end,dt,velocity,sigma):
    factor = [[v if i==j else 0.0 for j,v in enumerate(row)] for i,row in enumerate(sigma)]
    return reference.transition(start,end,dt,velocity,factor)


def no_residual(x,observed,projection,residual):
    return reference.coordinates(x,observed,projection,[0.]*len(residual))


def transposed_skew(grad_v, lower, skew, alpha):
    return reference.drift(grad_v, lower, list(map(list, zip(*skew))), alpha)


def missing_relu(x, decoded, pca_decoded, penalty, floor=1e-15):
    error = sum((a-b)**2 for a, b in zip(x, decoded))
    baseline = sum((a-b)**2 for a, b in zip(x, pca_decoded))
    return error+penalty*(log(max(error, floor))-log(max(baseline, floor)))


def reversed_pca_scaling(samples, count):
    projection, inverse = reference.whitening(samples, count)
    return [list(map(list, zip(*inverse))), list(map(list, zip(*projection)))]


def detached_endpoint(pairs, weights, weight, penalty):
    loss, grad = reference.closure_loss_gradient(pairs, weights, weight, penalty)
    scale, stiffness, noise = weights
    omitted = sum(
        scale*(y[1]-x[1]+lag*stiffness*x[1])*y[1]/(lag*noise**2)
        for x, y, lag in pairs
    )/len(pairs)
    return [loss, [grad[0]-omitted, *grad[1:]]]


mutants = [
    ("unit lag", "transition", wrong_lag),
    ("dropped correlations", "transition", diagonal_only),
    ("lost encoder residual", "coordinates", no_residual),
    ("transposed skew in drift", "drift", transposed_skew),
    ("missing reconstruction hinge", "rec_loss", missing_relu),
    ("PCA multiplied by sqrt eigenvalues", "whitening", reversed_pca_scaling),
    ("detached encoded destination", "closure_loss_gradient", detached_endpoint),
]
for label, operation, mutant in mutants:
    port = SimpleNamespace(**{**vars(reference), operation: mutant})
    caught = check_port.failed_cases(port, stored["cases"])
    assert caught, f"fixed cases missed {label}"
    print(f"PASS caught {label}: {caught[0]}")
