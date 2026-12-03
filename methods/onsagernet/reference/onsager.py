# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Deterministic OnsagerNet heads, autonomous drift and trajectory-pair objective."""
from math import tanh
from fit import dot


def drift(grad_v, lower, upper, drive, alpha=0.0):
    """Apply -(L L^T + alpha I + R - R^T) grad_v + drive."""
    n = len(grad_v)
    if alpha < 0 or len(drive) != n or any(len(a) != n or any(len(row) != n for row in a)
                                           for a in (lower, upper)):
        raise ValueError("incompatible heads or negative mobility floor")
    lt_grad = [sum(lower[i][j] * grad_v[i] for i in range(j, n)) for j in range(n)]
    return [drive[i] - alpha * grad_v[i] - sum(lower[i][j] * lt_grad[j] for j in range(i + 1))
            - sum(upper[i][j] * grad_v[j] for j in range(i + 1, n))
            + sum(upper[j][i] * grad_v[j] for j in range(i)) for i in range(n)]


def potential(x, lift, jacobian, beta=0.0):
    """A squared lift, including its linear skip, and its exact input gradient."""
    if beta < 0 or len(jacobian) != len(lift) or any(len(row) != len(x) for row in jacobian):
        raise ValueError("invalid potential head")
    energy = 0.5 * dot(lift, lift) + beta * dot(x, x)
    grad = [sum(r[j] * u for r, u in zip(jacobian, lift)) + 2 * beta * v
            for j, v in enumerate(x)]
    return [energy, grad]


def affine(rows, bias, x):
    return [b + dot(row, x) for row, b in zip(rows, bias, strict=True)]


def neural_field(model, x):
    """One shared tanh feature layer. Return (V, grad V, drift) for a state."""
    n = len(x)
    hidden = [tanh(t) for t in affine(model["hidden"], model["hidden_bias"], x)]
    nonlinear = affine(model["lift"], model["lift_bias"], hidden)
    lift = [a + dot(row, x) for a, row in zip(nonlinear, model["skip"], strict=True)]
    jacobian = [[skip[j] + sum(w * (1-h*h) * feature[j]
                               for w, h, feature in zip(row, hidden, model["hidden"], strict=True))
                 for j in range(n)] for row, skip in zip(model["lift"], model["skip"], strict=True)]
    value, gradient = potential(x, lift, jacobian, model["beta"])
    raw = affine(model["matrix"], model["matrix_bias"], hidden)
    if len(raw) != n*n:
        raise ValueError("need one raw transport head per matrix entry")
    heads = [raw[i*n:(i+1)*n] for i in range(n)]
    force = affine(model["drive"], model["drive_bias"], x)
    return value, gradient, drift(gradient, heads, heads, force, model["alpha"])


def heun(field, x, dt):
    first = field(x)
    predictor = [v + dt*f for v, f in zip(x, first, strict=True)]
    second = field(predictor)
    return [v + dt*(a+b)/2 for v, a, b in zip(x, first, second, strict=True)]


def pair_loss(field, pairs, substeps=1):
    if not pairs or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("need observations and a positive integer substep count")
    total = 0.0
    for start, end, dt in pairs:
        if dt <= 0:
            raise ValueError("elapsed times must be positive")
        prediction = start
        for _ in range(substeps):
            prediction = heun(field, prediction, dt / substeps)
        total += sum(((a-b)/dt)**2 for a, b in zip(prediction, end, strict=True))
    return total / len(pairs)


def model_loss(model, pairs, substeps=1):
    return pair_loss(lambda x: neural_field(model, x)[2], pairs, substeps)
