"""A small antiderivative experiment from the problem in Lu et al., Problem 1.A."""

import numpy as np

from deeponet import fit, initialize, predict

SENSORS = np.array([0.0, 0.17, 0.5, 0.83, 1.0])
ERROR_LIMIT = 0.025


def antiderivative(coefficients, points):
    """For u(x)=a+b*x+c*x*x, return its integral from 0 to each point."""
    return coefficients @ np.array([points, points**2 / 2, points**3 / 3])


def sampled_functions(coefficients):
    return coefficients @ np.array([np.ones_like(SENSORS), SENSORS, SENSORS**2])


def experiment():
    rng = np.random.default_rng(43)
    train = rng.uniform(-1, 1, (40, 3))
    test = rng.uniform(-1, 1, (20, 3))
    train_points = np.linspace(0, 1, 13)
    test_points = np.array([0.033, 0.14, 0.27, 0.42, 0.54, 0.67, 0.81, 0.96])
    model = initialize((len(SENSORS), 16, 8), (1, 16, 8), seed=5)
    fit(sampled_functions(train), train_points[:, None], antiderivative(train, train_points),
        model, steps=1400, rate=0.008)
    predicted = predict(sampled_functions(test), test_points[:, None], model)
    exact = antiderivative(test, test_points)
    return np.linalg.norm(predicted - exact) / np.linalg.norm(exact)
