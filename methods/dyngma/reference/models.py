# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Small parameterized models for portable cases and for the CPU fit."""

from math import exp, fsum, tanh

from dyngma import dot, mixture_density, transition
from fit import gradient


def affine_mixture(start, lag, steps, substeps, matrix, bias, noise_base, noise_slope):
    """Affine drift and noise whose i-th row depends affinely on x[i]."""
    def drift(x):
        return [dot(row, x)+b for row, b in zip(matrix, bias, strict=True)]

    def diffusion(x):
        return [[b+xi*s for b, s in zip(base, slope, strict=True)]
                for xi, base, slope in zip(x, noise_base, noise_slope, strict=True)]

    return transition(start, lag, steps, substeps, drift, lambda _: matrix, diffusion)


def affine_logpdf(start, end, lag, steps, substeps, matrix, bias, noise_base, noise_slope):
    """Normalized log density at a vector endpoint under the affine test model."""
    components = affine_mixture(start, lag, steps, substeps, matrix, bias, noise_base, noise_slope)
    return mixture_density(components)(end)


def benes_model(weights):
    amplitude, log_sigma = weights
    noise = exp(log_sigma)
    return (
        lambda x: [amplitude*tanh(x[0])],
        lambda x: [[amplitude*(1-tanh(x[0])**2)]],
        lambda _: [[noise]],
    )


def benes_logpdf(start, end, lag, steps, substeps, weights):
    components = transition([start], lag, steps, substeps, *benes_model(weights))
    return mixture_density(components)([end])


def pair_loss(pairs, weights, substeps, step_count):
    """Normalized negative log likelihood; repeated starts share a conditional density."""
    if not pairs:
        raise ValueError("need at least one observed pair")
    model = benes_model(weights)
    densities = {}
    terms = []
    for start, end, lag in pairs:
        key = (start, lag)
        if key not in densities:
            components = transition([start], lag, step_count(lag), substeps, *model)
            densities[key] = mixture_density(components)
        terms.append(-densities[key]([end]))
    return fsum(terms)/len(pairs)


def training_loss_gradient(pairs, weights, steps, substeps):
    """Fixed model for comparing a port's full mixture-likelihood gradient."""
    def loss(theta):
        return pair_loss(pairs, theta, substeps, lambda _: steps)

    return [loss(weights), gradient(loss, weights)]
