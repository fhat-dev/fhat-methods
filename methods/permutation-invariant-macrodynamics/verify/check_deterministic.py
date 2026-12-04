# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify deterministic closure forecasts and the source's energy convention."""

import sys
from math import cosh, fsum, log
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from deterministic import deterministic_state, exact_state, forecast, train, training_frames
from fit import affine_drift, cloud, fit_drift
from particle import euler_endpoint, mean_relative_error, normalized_interaction_energy

# Different lags at the same start distinguish endpoint SSE from a fit to rates.
coefficients = fit_drift(
    [([0.], [.2], .2), ([0.], [1.2], .4), ([1.], [1.4], .2), ([1.], [1.8], .4)],
    [1.]*4,
)
assert abs(coefficients[0][0] - 2.6) < 1e-12
assert abs(coefficients[0][1] + .6) < 1e-12

scale, width, coefficients = train()
assert abs(scale - .5) < 1e-12
assert width > .12
assert .7 < coefficients[0][2] < .8
baseline_pairs = [
    (deterministic_state(x, scale)[:1], deterministic_state(y, scale)[:1], lag)
    for x, y, lag in training_frames()
]
baseline = fit_drift(baseline_pairs, [1.]*len(baseline_pairs))

lags = [.04, .06, .05, .07]*3
predictions, observed, reduced = [], [], []
for initial, count in (([1.2, -.45], 9), ([.78, .5], 11)):
    points = cloud(initial[0]-1, initial[1], count)
    shuffled = points.copy()
    Random(count).shuffle(shuffled)
    prediction = forecast(points, scale, coefficients, lags)
    assert prediction == forecast(shuffled, scale, coefficients, lags)
    predictions.append(prediction)

    time, z = 0., initial[:1]
    truth, control = [], []
    for lag in lags:
        time += lag
        truth.append(exact_state(initial, time)[:1])
        z = euler_endpoint(z, lag, affine_drift(baseline, z))
        control.append(z)
    observed.append(truth)
    reduced.append(control)

score = mean_relative_error(predictions, observed)
baseline_score = mean_relative_error(reduced, observed)
assert score < 5e-6
assert baseline_score > 10*score
print(f"deterministic held-out MRE {score:.6g}, observable-only {baseline_score:.6g}")

# Appendix A.3 uses the pair mean. The 3-4-5 triangle has distances .6, .8 and 1.
triangle = [[0., 0.], [.6, 0.], [0., .8]]
expected = fsum(log(cosh(4*d))/4 + .1*d for d in (.4, .2, 0.))/3
assert abs(normalized_interaction_energy(triangle) - expected) < 1e-14
assert normalized_interaction_energy(triangle[::-1]) == normalized_interaction_energy(triangle)
assert abs(normalized_interaction_energy([[0., 0.], [1., 0.]])) < 1e-14
print(f"Appendix A.3 mean pair energy {expected:.8f}")
