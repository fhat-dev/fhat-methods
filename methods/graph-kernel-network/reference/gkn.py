# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Dense radius graph reference for a shared graph kernel network."""

import numpy as np


def graph_edges(points, radius, node_weights=None):
    """Return receiver indices, sender indices, and integration weights."""
    points = np.asarray(points, dtype=float)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Use a finite positive radius in physical coordinate units.")
    distance = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    receivers, senders = np.nonzero(distance <= radius)
    if node_weights is None:
        degrees = np.bincount(receivers, minlength=len(points))
        weights = 1 / degrees[receivers]
    else:
        node_weights = np.asarray(node_weights, dtype=float)
        if (node_weights.shape != (len(points),) or not np.isfinite(node_weights).all()
                or np.any(node_weights < 0) or not np.any(node_weights > 0)):
            raise ValueError("Each node needs a finite nonnegative quadrature weight with positive total mass.")
        weights = node_weights[senders]
    return receivers, senders, weights


def aggregate(count, receivers, weights, messages):
    result = np.zeros((count, messages.shape[1]))
    np.add.at(result, receivers, weights[:, None] * messages)
    return result


def affine(values, layer):
    weights, bias = layer
    return values @ np.asarray(weights).T + bias


def _forward(points, features, node_weights, model):
    points = np.asarray(points, dtype=float)
    features = np.asarray(features, dtype=float)
    receivers, senders, weights = graph_edges(points, model["radius"], node_weights)
    node_inputs = np.concatenate((points, features), axis=1)
    states = [affine(node_inputs, model["lift"])]
    edge = [np.concatenate((points[receivers], points[senders],
                            features[receivers], features[senders]), axis=1)]
    for layer in model["kernel"][:-1]:
        edge.append(np.tanh(affine(edge[-1], layer)))
    width = states[0].shape[1]
    kernel = affine(edge[-1], model["kernel"][-1]).reshape(-1, width, width)
    for _ in range(model["steps"]):
        # The old sender state is read on every edge before any receiver is updated.
        state = states[-1]
        messages = np.einsum("eoi,ei->eo", kernel, state[senders])
        integral = aggregate(len(points), receivers, weights, messages)
        states.append(np.tanh(affine(state, model["pointwise"]) + integral))
    prediction = affine(states[-1], model["project"])
    return prediction, (node_inputs, (receivers, senders, weights), edge, kernel, states)


def predict(points, features, node_weights, model):
    """Use the same kernel and pointwise map at every message-passing step."""
    return _forward(points, features, node_weights, model)[0]


def _affine_gradient(inputs, downstream):
    return downstream.T @ inputs, downstream.sum(axis=0)


def loss_and_gradient(points, features, node_weights, targets, model):
    """Return the node-averaged MSE and all parameter gradients for one graph."""
    prediction, (node_inputs, graph, edge, kernel, states) = _forward(
        points, features, node_weights, model)
    receivers, senders, weights = graph
    targets = np.asarray(targets, dtype=float)
    if targets.shape != prediction.shape:
        raise ValueError("Targets must match the shape of the graph prediction.")
    error = prediction - targets
    downstream = (2 / error.size) * error
    projection_gradient = _affine_gradient(states[-1], downstream)
    downstream = downstream @ model["project"][0]

    local_gradient = tuple(np.zeros_like(parameter) for parameter in model["pointwise"])
    kernel_gradient = np.zeros_like(kernel)
    for step in range(model["steps"] - 1, -1, -1):
        previous = states[step]
        activation_gradient = downstream * (1 - states[step + 1] ** 2)
        for total, contribution in zip(
            local_gradient, _affine_gradient(previous, activation_gradient), strict=True
        ):
            total += contribution

        message_gradient = weights[:, None] * activation_gradient[receivers]
        kernel_gradient += np.einsum("eo,ei->eoi", message_gradient, previous[senders])
        downstream = activation_gradient @ model["pointwise"][0]
        np.add.at(downstream, senders, np.einsum("eoi,eo->ei", kernel, message_gradient))

    lift_gradient = _affine_gradient(node_inputs, downstream)
    downstream = kernel_gradient.reshape(len(senders), -1)
    edge_gradient = []
    for index in range(len(model["kernel"]) - 1, -1, -1):
        edge_gradient.append(_affine_gradient(edge[index], downstream))
        if index:
            downstream = (downstream @ model["kernel"][index][0]) * (1 - edge[index] ** 2)
    return float(np.mean(error**2)), {
        "lift": lift_gradient,
        "kernel": edge_gradient[::-1],
        "pointwise": local_gradient,
        "project": projection_gradient,
    }


def initialize(coordinates, input_channels, width, kernel_width, output_channels, radius, steps, seed):
    rng = np.random.default_rng(seed)

    def layer(inputs, outputs, scale):
        return rng.normal(0, scale / np.sqrt(inputs), (outputs, inputs)), np.zeros(outputs)

    return {
        "radius": radius,
        "steps": steps,
        "lift": layer(coordinates + input_channels, width, 0.7),
        "kernel": [layer(2 * (coordinates + input_channels), kernel_width, 0.8),
                   layer(kernel_width, width * width, 0.3)],
        "pointwise": layer(width, width, 0.5),
        "project": layer(width, output_channels, 0.5),
    }


def parameters(model):
    for weights, bias in (model["lift"], *model["kernel"], model["pointwise"], model["project"]):
        yield weights
        yield bias


def fit(graphs, model, iterations, rate):
    """Fit all parameters with full-batch Adam, giving each graph equal weight."""
    arrays = list(parameters(model))
    means = [np.zeros_like(parameter) for parameter in arrays]
    variances = [np.zeros_like(parameter) for parameter in arrays]
    for step in range(1, iterations + 1):
        totals = [np.zeros_like(parameter) for parameter in arrays]
        for points, features, weights, targets in graphs:
            _, gradient = loss_and_gradient(points, features, weights, targets, model)
            for total, value in zip(totals, parameters(gradient), strict=True):
                total += value
        for parameter, mean, variance, total in zip(arrays, means, variances, totals, strict=True):
            gradient = total / len(graphs)
            mean[:] = 0.9 * mean + 0.1 * gradient
            variance[:] = 0.999 * variance + 0.001 * gradient**2
            scale = np.sqrt(variance / (1 - 0.999**step))
            parameter -= rate * (mean / (1 - 0.9**step)) / (scale + 1e-8)
