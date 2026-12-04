# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Two-stage deterministic closure fit on synthetic point clouds."""

from math import exp
from random import Random

from fit import affine_drift, cloud, fit_drift, fit_encoder, state
from particle import euler_endpoint

EQUILIBRIUM = .9
OBSERVABLE_RATE = -.65
CLOSURE_RATE = -.9
COUPLING = .8


def exact_state(start, time):
    """Solve the triangular linear ODE used to generate the synthetic data."""
    observable, center = start
    observable_decay = exp(OBSERVABLE_RATE*time)
    closure_decay = exp(CLOSURE_RATE*time)
    response = COUPLING*center*(closure_decay-observable_decay)/(CLOSURE_RATE-OBSERVABLE_RATE)
    return [EQUILIBRIUM + (observable-EQUILIBRIUM)*observable_decay + response,
            center*closure_decay]


def deterministic_state(points, scale):
    width, center = state(points, scale)
    return [1+width, center]


def training_frames():
    rng = Random(24)
    frames = []
    for i in range(24):
        start = [rng.uniform(.65, 1.6), rng.uniform(-.55, .55)]
        lag = (.025, .05, .075)[i % 3]
        count = (4, 6)[i % 2]
        end = exact_state(start, lag)
        initial_points = cloud(start[0]-1, start[1], count)
        final_points = cloud(end[0]-1, end[1], count)
        rng.shuffle(initial_points)
        rng.shuffle(final_points)
        frames.append((initial_points, final_points, lag))
    return frames


def train():
    frames = training_frames()
    scale, decoder_sd = fit_encoder([x for x, _, _ in frames], epsilon=.12)
    pairs = [(deterministic_state(x, scale), deterministic_state(y, scale), lag)
             for x, y, lag in frames]
    coefficients = fit_drift(pairs, [1.]*len(pairs))
    return scale, decoder_sd, coefficients


def forecast(points, scale, coefficients, lags):
    """Encode the first frame once, then advance the augmented state by Euler."""
    z = deterministic_state(points, scale)
    predicted = []
    for lag in lags:
        z = euler_endpoint(z, lag, affine_drift(coefficients, z))
        predicted.append(z[:1])
    return predicted
