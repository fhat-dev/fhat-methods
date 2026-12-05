"""Train a full GKN on small, varying meshes for a 1D Poisson problem."""

import numpy as np

from gkn import fit, initialize, predict

ERROR_LIMIT = 0.08


def poisson_data(points, coefficients):
    """Return samples of polynomial forcing and its exact Dirichlet solution."""
    constant, linear, quadratic = coefficients
    powers = (constant - linear + quadratic, 2 * linear - 6 * quadratic, 6 * quadratic)
    forcing = sum(4 * c * points**p for p, c in enumerate(powers))
    solution = sum(4 * c * (points - points ** (p + 2)) / ((p + 1) * (p + 2))
                   for p, c in enumerate(powers))
    return forcing[:, None], solution[:, None]


def cases(seed, count, intervals, query_nodes=()):
    rng = np.random.default_rng(seed)
    for index in range(count):
        panels = intervals[index % len(intervals)]
        interior = (np.arange(1, panels) + rng.uniform(-0.32, 0.32, panels - 1)) / panels
        quadrature = np.r_[0., interior, 1.]
        gaps = np.diff(quadrature)
        trapezoid = 0.5 * (np.r_[0., gaps] + np.r_[gaps, 0.])
        points = np.r_[quadrature, query_nodes]
        weights = np.r_[trapezoid, np.zeros(len(query_nodes))]
        forcing, targets = poisson_data(points, rng.uniform(-1, 1, 3))
        # Scale the input feature while retaining the physical solution labels.
        yield points[:, None], forcing / 4, weights, targets


def query_error(model, graphs, count):
    residuals, labels = [], []
    for points, forcing, weights, targets in graphs:
        predicted = predict(points, forcing, weights, model)[-count:]
        labels.append(targets[-count:])
        residuals.append(predicted - labels[-1])
    return float(np.linalg.norm(residuals) / np.linalg.norm(labels))


def experiment():
    train = list(cases(71, 32, (7, 10)))
    queries = (0.16, 0.53, 0.86)
    test = list(cases(19, 12, (12, 15), queries))
    model = initialize(1, 1, width=8, kernel_width=16, output_channels=1,
                       radius=1.0, steps=1, seed=41)
    fit(train, model, iterations=3500, rate=0.009)
    error = query_error(model, test, len(queries))

    # Removing messages from the same trained model tests whether it uses the graph.
    weights, bias = model["kernel"][-1]
    no_messages = {**model, "kernel": [*model["kernel"][:-1],
                                       (np.zeros_like(weights), np.zeros_like(bias))]}
    return error, query_error(no_messages, test, len(queries))
