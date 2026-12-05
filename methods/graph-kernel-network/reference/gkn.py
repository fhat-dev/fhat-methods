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


def predict(points, features, node_weights, model):
    """Use the same kernel and pointwise map at every message-passing step."""
    points = np.asarray(points, dtype=float)
    features = np.asarray(features, dtype=float)
    receivers, senders, weights = graph_edges(points, model["radius"], node_weights)
    node_inputs = np.concatenate((points, features), axis=1)
    state = affine(node_inputs, model["lift"])
    edge = np.concatenate((points[receivers], points[senders],
                           features[receivers], features[senders]), axis=1)
    for layer in model["kernel"][:-1]:
        edge = np.tanh(affine(edge, layer))
    width = state.shape[1]
    kernel = affine(edge, model["kernel"][-1]).reshape(-1, width, width)
    for _ in range(model["steps"]):
        # The old sender state is read on every edge before any receiver is updated.
        messages = np.einsum("eoi,ei->eo", kernel, state[senders])
        integral = aggregate(len(points), receivers, weights, messages)
        state = np.tanh(affine(state, model["pointwise"]) + integral)
    return affine(state, model["project"])
