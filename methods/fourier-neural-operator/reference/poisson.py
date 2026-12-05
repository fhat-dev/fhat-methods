"""Analytic periodic Poisson families for a resolution-transfer experiment."""

import numpy as np

from fno import fit, initialize, predict


LINEAR_ERROR_LIMITS = (0.06, 0.18)


def samples(seed, count, size, nonlinear):
    """Use -u''/(2 pi)^2 = f and zero mean, with explicit Fourier coefficients."""
    rng = np.random.default_rng(seed)
    harmonics = (1, 2) if nonlinear else (1, 3)
    coefficients = rng.uniform(-1, 1, (count, 2, 2))
    positive = (coefficients[..., 0] - 1j * coefficients[..., 1]) / 2
    input_modes = {k: positive[:, i] for i, k in enumerate(harmonics)}
    input_modes.update({-k: value.conj() for k, value in tuple(input_modes.items())})

    if nonlinear:
        forcing = {}
        for k, a in input_modes.items():
            for j, b in input_modes.items():
                if k + j != 0:
                    forcing[k + j] = forcing.get(k + j, 0) + a * b
    else:
        forcing = input_modes

    def evaluate(modes):
        x = np.arange(size) / size
        return sum(value[:, None] * np.exp(2j * np.pi * k * x)
                   for k, value in modes.items()).real[..., None]

    target = {k: value / k**2 for k, value in forcing.items()}
    return evaluate(input_modes), evaluate(target)


def errors(prediction, target, retained):
    error = prediction - target
    error_ft = np.fft.rfft(error, axis=1, norm="ortho")[:, retained:]
    target_ft = np.fft.rfft(target, axis=1, norm="ortho")[:, retained:]
    # Real-grid L2 energy counts conjugate partners, with a single Nyquist bin.
    if target.shape[1] % 2 == 0:
        error_ft[:, -1] /= np.sqrt(2)
        target_ft[:, -1] /= np.sqrt(2)
    return (np.linalg.norm(error) / np.linalg.norm(target),
            np.linalg.norm(error_ft) / np.linalg.norm(target_ft))


def train_poisson(nonlinear):
    retained = 4 if nonlinear else 3
    inputs, targets = samples(2, 32, 16, nonlinear)
    model = initialize(7, 1, 8, 1, retained, depth=2)
    fit(model, inputs, targets, steps=1000, rate=0.012)
    return model, retained


def held_out_errors(model, retained, nonlinear):
    for size in (16, 32):
        inputs, targets = samples(23, 16, size, nonlinear)
        yield size, errors(predict(model, inputs), targets, retained)
