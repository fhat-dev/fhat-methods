# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Verify the fixtures and every gradient of a small DeepONet."""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("checks", "reference")]
import check_port
from deeponet import loss_and_gradient, parameters
from make_cases import build, reference_port


def scalar_network(vector, layers, last_tanh):
    for i, (weights, biases) in enumerate(layers):
        vector = [math.fsum(x * w for x, w in zip(vector, row, strict=True)) + b
                  for row, b in zip(weights, biases, strict=True)]
        if i < len(layers) - 1 or last_tanh:
            vector = [math.tanh(x) for x in vector]
    return vector


def direct(sensors, queries, model, mistake=None):
    output = []
    for sample in sensors:
        if mistake == "sensor order":
            sample = sample[::-1]
        branch = scalar_network(sample, model["branch"], mistake == "branch activation")
        row = []
        for query in queries:
            trunk = scalar_network(query, model["trunk"], mistake != "trunk activation")
            bias = 0 if mistake == "global bias" else model["bias"][0]
            product = math.fsum(b * t for b, t in zip(branch, trunk, strict=True))
            if mistake == "feature average":
                product /= len(branch)
            row.append(product + bias)
        output.append(row)
    return output


def main():
    stored = json.loads(check_port.CASES.read_text())
    generated = build()
    assert {**stored, "cases": None} == {**generated, "cases": None}
    for actual, expected in zip(stored["cases"], generated["cases"], strict=True):
        assert {**actual, "expected": None} == {**expected, "expected": None}
        assert check_port.close(actual["expected"], expected["expected"], actual["tol"])
        assert check_port.passes(actual, direct), actual["name"]
    assert not check_port.run(reference_port)

    for mistake in ("sensor order", "branch activation", "trunk activation", "global bias", "feature average"):
        assert any(not check_port.passes(case, lambda *args: direct(*args, mistake=mistake))
                   for case in stored["cases"]), mistake
        print(f"PASS detects incorrect {mistake}")

    sensors, queries, model = stored["cases"][0]["args"]
    model = {key: [(np.array(w), np.array(b)) for w, b in model[key]] for key in ("branch", "trunk")} | {
        "bias": np.array(model["bias"])}
    targets = np.arange(6).reshape(2, 3) / 5
    _, gradient = loss_and_gradient(sensors, queries, targets, model)
    step = 1e-6
    for array, expected in zip(parameters(model), parameters(gradient), strict=True):
        for index in np.ndindex(array.shape):
            initial = array[index]
            array[index] = initial + step
            high, _ = loss_and_gradient(sensors, queries, targets, model)
            array[index] = initial - step
            low, _ = loss_and_gradient(sensors, queries, targets, model)
            array[index] = initial
            assert abs((high - low) / (2 * step) - expected[index]) < 2e-9, index
    print("PASS finite differences for all branch, trunk and output bias parameters")


if __name__ == "__main__":
    main()
