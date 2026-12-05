# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Unstacked scalar DeepONet, with a Cartesian-product training example."""

import numpy as np


def _mlp(values, layers, activate_last):
    states = [np.asarray(values, dtype=float)]
    for i, (weights, bias) in enumerate(layers):
        result = states[-1] @ np.asarray(weights).T + bias
        if activate_last or i < len(layers) - 1:
            result = np.tanh(result)
        states.append(result)
    return states


def predict(sensors, queries, model):
    """Predict every input function at every query, with shape [functions, queries]."""
    branch = _mlp(sensors, model["branch"], False)[-1]
    trunk = _mlp(queries, model["trunk"], True)[-1]
    return branch @ trunk.T + np.asarray(model["bias"])[0]


def _backprop(layers, states, gradient, activate_last):
    gradients = []
    for i in range(len(layers) - 1, -1, -1):
        if activate_last or i < len(layers) - 1:
            gradient = gradient * (1 - states[i + 1] ** 2)
        weights, _ = layers[i]
        gradients.append((gradient.T @ states[i], gradient.sum(axis=0)))
        gradient = gradient @ weights
    return list(reversed(gradients))


def loss_and_gradient(sensors, queries, targets, model):
    branch = _mlp(sensors, model["branch"], False)
    trunk = _mlp(queries, model["trunk"], True)
    error = branch[-1] @ trunk[-1].T + np.asarray(model["bias"])[0] - np.asarray(targets)
    derivative = (2 / error.size) * error
    return np.mean(error**2), {
        "branch": _backprop(model["branch"], branch, derivative @ trunk[-1], False),
        "trunk": _backprop(model["trunk"], trunk, derivative.T @ branch[-1], True),
        "bias": np.array([derivative.sum()]),
    }


def initialize(branch_widths, trunk_widths, seed):
    if branch_widths[-1] != trunk_widths[-1]:
        raise ValueError("The branch and trunk must have the same output width.")
    rng = np.random.default_rng(seed)

    def layers(widths):
        return [(rng.normal(0, 1 / np.sqrt(n_in), (n_out, n_in)), np.zeros(n_out))
                for n_in, n_out in zip(widths[:-1], widths[1:], strict=True)]

    return {"branch": layers(branch_widths), "trunk": layers(trunk_widths), "bias": np.zeros(1)}


def parameters(model):
    for name in ("branch", "trunk"):
        for weights, bias in model[name]:
            yield weights
            yield bias
    yield model["bias"]


def fit(sensors, queries, targets, model, steps, rate):
    """Fit both networks with full-batch Adam for the small reference examples."""
    arrays = list(parameters(model))
    means = [np.zeros_like(p) for p in arrays]
    variances = [np.zeros_like(p) for p in arrays]
    for step in range(1, steps + 1):
        _, gradient = loss_and_gradient(sensors, queries, targets, model)
        for p, first, second, g in zip(arrays, means, variances, parameters(gradient), strict=True):
            first[:] = 0.9 * first + 0.1 * g
            second[:] = 0.999 * second + 0.001 * g**2
            p -= rate * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
