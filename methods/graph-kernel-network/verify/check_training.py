# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Check the full GKN gradient and train on varying meshes."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))
from fit_poisson import ERROR_LIMIT, experiment
from gkn import initialize, loss_and_gradient, parameters, predict


def check_gradients():
    points = np.array([[0.0], [0.5], [0.72], [1.0]])
    forcing = np.array([[0.6], [-0.35], [0.9], [0.1]])
    weights = np.array([0.2, 0.31, 0.47, 0.])
    targets = np.array([[0.1], [-0.2], [0.3], [0.0]])
    model = initialize(1, 1, width=2, kernel_width=3, output_channels=1,
                       radius=0.5, steps=2, seed=29)
    loss, gradient = loss_and_gradient(points, forcing, weights, targets, model)
    expected_loss = np.mean((predict(points, forcing, weights, model) - targets)**2)
    assert abs(loss - expected_loss) < 1e-15
    for layer in (gradient["lift"], *gradient["kernel"], gradient["pointwise"], gradient["project"]):
        assert max(np.max(np.abs(array)) for array in layer) > 1e-5

    step = 1e-6
    for array, expected in zip(parameters(model), parameters(gradient), strict=True):
        for index in np.ndindex(array.shape):
            original = array[index]
            array[index] = original + step
            high = np.mean((predict(points, forcing, weights, model) - targets)**2)
            array[index] = original - step
            low = np.mean((predict(points, forcing, weights, model) - targets)**2)
            array[index] = original
            assert abs((high - low) / (2 * step) - expected[index]) < 2e-9, index
    print("PASS finite differences of every parameter with a shared kernel and two graph steps")


if __name__ == "__main__":
    check_gradients()
    error, ablated = experiment()
    print(f"Held-out queries: relative L2 = {error:.6f}, without messages = {ablated:.6f}")
    assert error < ERROR_LIMIT, error
    assert ablated > 2 * error, (error, ablated)
