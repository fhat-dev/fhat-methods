# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify fixtures, full derivatives and deliberately broken ports."""

import cmath
import json
import sys
from math import exp, log, pi
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))
import check_port
import make_cases
import dyngma

reference = make_cases.reference
stored = json.loads(check_port.CASES.read_text())
rebuilt = json.loads(json.dumps(make_cases.build()))
assert {k: v for k, v in stored.items() if k != "cases"} == {k: v for k, v in rebuilt.items() if k != "cases"}
for original, fresh in zip(stored["cases"], rebuilt["cases"], strict=True):
    assert {k: v for k, v in original.items() if k != "expected"} == {k: v for k, v in fresh.items() if k != "expected"}
    assert check_port.close(fresh["expected"], original["expected"], original["tol"])
assert check_port.run(reference) == 0


def scalar_step(x, duration, substeps, weights):
    a, b = weights
    dt = duration/substeps
    variance = 0.
    for _ in range(substeps):
        slope = cmath.tanh(x + dt*a*cmath.tanh(x)/2)
        jac_dt = dt*a*(1-slope**2)
        variance = variance*(1+jac_dt)**2 + dt*cmath.exp(2*b)*(1+jac_dt/2)**2
        x += dt*a*slope
    return x, variance


def scalar_loss(pairs, weights, steps, substeps, freeze_at=None):
    """Independent scalar density for the moderate two-stage cases."""
    assert steps == 2
    result = 0.
    for start, end, lag in pairs:
        half = lag/2
        center, variance = scalar_step(start, half, substeps, weights if freeze_at is None else freeze_at)
        shift = cmath.sqrt(2*variance)
        density = 0.
        for node, weight in ((center, .5), (center+shift, .25), (center-shift, .25)):
            mean, var = scalar_step(node, half, substeps, weights)
            density += weight*cmath.exp(-(end-mean)**2/(2*var))/cmath.sqrt(2*pi*var)
        result -= cmath.log(density)
    return result/len(pairs)


def scalar_gradient(pairs, weights, steps, substeps, freeze_at=None):
    derivatives = []
    for j in range(len(weights)):
        perturbation = weights.copy()
        perturbation[j] += 1e-25j
        derivatives.append(scalar_loss(pairs, perturbation, steps, substeps, freeze_at).imag/1e-25)
    return derivatives


fixture = next(c for c in stored["cases"] if c["operation"] == "training_loss_gradient")
exact = [scalar_loss(**fixture["inputs"]).real, scalar_gradient(**fixture["inputs"])]
assert check_port.close(exact, fixture["expected"], 2e-9)
print("PASS loss and both weight derivatives against independent complex-step differentiation")


def covariance_reset(start, duration, substeps, *model):
    step = duration/substeps
    mean = start
    for _ in range(substeps):
        mean, covariance = gaussian_step(mean, step, 1, *model)
    return [mean, covariance]


def row_axes(mean, lower):
    return cubature(mean, dyngma.transpose(lower))


def equal_weights(mean, lower):
    nodes = list(cubature(mean, lower))
    return [(1/len(nodes), node) for _, node in nodes]


def unscaled_density(components):
    terms = [mixture_density([component]) for component in components]
    return lambda end: log(sum(exp(term(end)) for term in terms))


def transposed_solve(components):
    """Solve T^T u = y - m instead of T u = y - m."""
    terms = []
    for weight, mean, covariance in components:
        lower = dyngma.cholesky(covariance)
        normalizer = log(weight)-len(mean)*log(2*pi)/2-sum(log(lower[i][i]) for i in range(len(mean)))
        terms.append((mean, lower, normalizer))

    def log_density(end):
        values = []
        for mean, lower, normalizer in terms:
            n = len(mean)
            white = [0.]*n
            for i in reversed(range(n)):
                tail = sum(lower[j][i]*white[j] for j in range(i+1, n))
                white[i] = (end[i]-mean[i]-tail)/lower[i][i]
            values.append(normalizer-sum(v*v for v in white)/2)
        peak = max(values)
        return peak+log(sum(exp(v-peak) for v in values))
    return log_density


def one_dimensional_normalizer(components):
    """Use -log(2 pi)/2 for every component instead of -d log(2 pi)/2."""
    density = mixture_density(components)
    return lambda end: density(end)+(len(end)-1)*log(2*pi)/2


def frozen_centers(pairs, weights, steps, substeps):
    value = scalar_loss(pairs, weights, steps, substeps).real
    return [value, scalar_gradient(pairs, weights, steps, substeps, freeze_at=weights)]


gaussian_step = dyngma.gaussian_step
cubature = dyngma.cubature
mixture_density = reference.mixture_density
for label, module, attribute, mutant, operation in [
    ("discarded covariance between inner steps", dyngma, "gaussian_step", covariance_reset, "affine_mixture"),
    ("rows of the Cholesky factor", dyngma, "cubature", row_axes, "affine_mixture"),
    ("uniform cubature weights", dyngma, "cubature", equal_weights, "affine_mixture"),
    ("loss evaluated in density space", reference, "mixture_density", unscaled_density, "benes_logpdf"),
    ("transposed triangular solve", reference, "mixture_density", transposed_solve, "affine_logpdf"),
    ("one-dimensional Gaussian normalizer", reference, "mixture_density", one_dimensional_normalizer, "affine_logpdf"),
    ("detached cubature centers", None, "", frozen_centers, "training_loss_gradient"),
]:
    relevant = [case for case in stored["cases"] if case["operation"] == operation]
    if module is None:
        port = SimpleNamespace(**{operation: mutant})
        failed = check_port.failed_cases(port, relevant)
    else:
        with patch.object(module, attribute, mutant):
            failed = check_port.failed_cases(reference, relevant)
    assert failed, f"fixed cases missed {label}"
    print(f"PASS caught {label}: {failed[0]}")
