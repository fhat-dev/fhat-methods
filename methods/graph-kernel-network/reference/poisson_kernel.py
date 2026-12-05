"""An analytic, scaled counterpart to Li et al.'s one-dimensional Poisson example."""

import numpy as np

from gkn import aggregate, graph_edges

ERROR_LIMIT = 2e-12


def mesh(breaks, queries):
    # Split panels at queries where the Green function changes slope.
    endpoints = np.unique(np.r_[0., breaks, queries, 1.])
    widths = np.diff(endpoints)
    midpoints = (endpoints[:-1] + endpoints[1:]) / 2
    offset = widths / (2 * np.sqrt(3))
    quadrature_nodes = np.column_stack((midpoints - offset, midpoints + offset)).ravel()
    return np.r_[quadrature_nodes, queries], np.r_[np.repeat(widths / 2, 2), np.zeros(len(queries))]


def design(points, weights, power):
    receivers, senders, measure = graph_edges(points[:, None], 1., weights)
    x, y = points[receivers], points[senders]
    # A tiny fixed nonlinear edge basis with trainable linear readout.
    edge_features = np.column_stack((x, np.maximum(x - y, 0), x * y))
    return aggregate(len(points), receivers, measure, edge_features * y[:, None] ** power)


def exact(points, power):
    # Solve -u''=x**power with homogeneous Dirichlet conditions.
    return (points - points ** (power + 2)) / ((power + 1) * (power + 2))


def experiment():
    training_queries = np.array([0.18, 0.48, 0.81])
    nodes, weights = mesh([0.23, 0.51], training_queries)
    count = len(training_queries)
    matrices = [design(nodes, weights, power)[-count:] for power in range(3)]
    targets = [exact(training_queries, power) for power in range(3)]
    coefficients, _, rank, _ = np.linalg.lstsq(np.vstack(matrices), np.concatenate(targets), rcond=None)
    if rank != len(coefficients):
        raise ValueError("Training cases do not identify every edge coefficient.")

    test_queries = np.array([0.0, 0.19, 0.5, 0.77, 1.0])
    new_nodes, new_weights = mesh([0.11, 0.31, 0.62, 0.91], test_queries)
    polynomial_coefficients = [1.3, -0.6, 0.5]
    # Use a held-out combination of the forcing basis, for which quadrature is exact.
    predicted = sum(c * (design(new_nodes, new_weights, p)[-len(test_queries):] @ coefficients)
                    for p, c in enumerate(polynomial_coefficients))
    target = sum(c * exact(test_queries, p) for p, c in enumerate(polynomial_coefficients))
    return coefficients, float(np.max(np.abs(predicted - target)))
