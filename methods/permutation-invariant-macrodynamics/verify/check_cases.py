# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check portability and reject representative numerical errors."""

import json
import sys
from math import log, sqrt
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "checks"))
import check_port
import make_cases

reference = make_cases.reference
stored = json.loads(check_port.CASES.read_text())
rebuilt = json.loads(json.dumps(make_cases.build()))
assert {k: v for k,v in stored.items() if k!="cases"} == {k: v for k,v in rebuilt.items() if k!="cases"}
for saved, fresh in zip(stored["cases"],rebuilt["cases"],strict=True):
    assert {k: v for k,v in saved.items() if k!="expected"} == {k: v for k,v in fresh.items() if k!="expected"}
    assert check_port.close(fresh["expected"], saved["expected"], saved["tol"])
assert check_port.run(reference) == 0


def check_derivative(operation, parameter):
    case = next(c for c in stored["cases"] if c["operation"] == operation)
    function = getattr(reference,operation)
    inputs = case["inputs"]
    for j, expected in enumerate(case["expected"][1]):
        plus, minus = inputs[parameter].copy(), inputs[parameter].copy()
        h = 1e-5
        plus[j] += h
        minus[j] -= h
        advance = function(**{**inputs, parameter: plus})[0]
        retreat = function(**{**inputs, parameter: minus})[0]
        assert abs((advance-retreat)/(2*h)-expected)<1e-8


check_derivative("reconstruction_gradient","weights")
check_derivative("transition_nll","drift")
check_derivative("deterministic_endpoint_loss", "drift")
print("PASS reconstruction and both transition derivatives against centered differences")


def sum_pool(points, mapping):
    return [len(points)*v for v in mean_features(points,mapping)]


def variance_bandwidth(points, query, epsilon):
    return reference.target_logpdf(points,query,sqrt(epsilon))


def unnormalized_density(points, query, epsilon):
    return reference.target_logpdf(points,query,epsilon)+log(len(points))


def detached_encoder(points, queries, epsilon, weights):
    loss, (_,bias,scale) = reference.reconstruction_gradient(points,queries,epsilon,weights)
    return [loss,[0.,bias,scale]]


def diagonal_noise(start, end, lag, drift, lower):
    diagonal = [[v if i==j else 0. for j,v in enumerate(row)] for i,row in enumerate(lower)]
    return reference.transition_nll(start,end,lag,drift,diagonal)


def square_root_score(predicted, observed, sigmas):
    return sqrt(reference.mmd_squared(predicted,observed,sigmas))


def rate_loss(start, end, lag, drift):
    loss, gradient = reference.deterministic_endpoint_loss(start, end, lag, drift)
    return [loss/lag**2, [g/lag**2 for g in gradient]]


def pooled_relative_error(predicted, observed):
    return reference.mean_relative_error(
        [[frame for path in predicted for frame in path]],
        [[frame for path in observed for frame in path]],
    )


def extensive_energy(points):
    return reference.normalized_interaction_energy(points)*len(points)*(len(points)-1)/2


def energy_per_particle(points):
    return extensive_energy(points)/len(points)


mean_features = reference.mean_features
with patch.object(reference, "mean_features", sum_pool):
    assert check_port.failed_cases(reference,[c for c in stored["cases"] if c["operation"]=="encode"])
print("PASS caught sum rather than mean pooling")

for label, operation, mutant in [
    ("standard deviation used as variance","target_logpdf",variance_bandwidth),
    ("dropped empirical mass normalization","target_logpdf",unnormalized_density),
    ("detached encoder scale","reconstruction_gradient",detached_encoder),
    ("discarded correlated noise","transition_nll",diagonal_noise),
    ("square root of Appendix A.2 score","mmd_squared",square_root_score),
    ("rate error in place of endpoint error", "deterministic_endpoint_loss", rate_loss),
    ("pooling trajectories before forming relative errors", "mean_relative_error", pooled_relative_error),
    ("total energy in place of the pair mean", "normalized_interaction_energy", extensive_energy),
    ("dividing by particle count instead of pair count", "normalized_interaction_energy", energy_per_particle),
]:
    port = SimpleNamespace(**{operation: mutant})
    failed = check_port.failed_cases(port,[c for c in stored["cases"] if c["operation"]==operation])
    assert failed, f"fixed cases missed {label}"
    print(f"PASS caught {label}: {failed[0]}")
