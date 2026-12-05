# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Verify the fixtures independently and reject common graph porting mistakes."""

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("checks", "reference")]
import check_port
from make_cases import build, reference_port


def scalar_affine(values, layer):
    return [math.fsum(a * b for a, b in zip(values, row, strict=True)) + bias
            for row, bias in zip(*layer, strict=True)]


def direct(points, features, weights, model, mistake=None):
    states = [scalar_affine(x + a, model["lift"]) for x, a in zip(points, features, strict=True)]
    width = len(states[0])
    for _ in range(model["steps"]):
        next_state = []
        for i, x in enumerate(points):
            neighbors = []
            for j, y in enumerate(points):
                distance = math.dist(x, y)
                if distance > model["radius"] or (mistake == "strict radius" and distance == model["radius"]):
                    continue
                if j != i or mistake != "omitted self edge":
                    neighbors.append(j)
            pointwise = model["pointwise"]
            if mistake == "omit pointwise bias":
                pointwise = (pointwise[0], [0.] * width)
            totals = scalar_affine(states[i], pointwise)
            for j in neighbors:
                src, dst = (i, j) if mistake == "edge endpoint order" else (j, i)
                edge = points[dst] + points[src] + features[dst] + features[src]
                for layer in model["kernel"][:-1]:
                    edge = [math.tanh(z) for z in scalar_affine(edge, layer)]
                flat = scalar_affine(edge, model["kernel"][-1])
                matrix = [flat[k:k + width] for k in range(0, width * width, width)]
                if mistake == "kernel channel order":
                    matrix = list(zip(*matrix, strict=True))
                weight = weights[j] if weights is not None and mistake != "discard quadrature weights" else 1 / len(neighbors)
                if mistake == "omit degree normalization" and weights is None:
                    weight = 1
                for k, row in enumerate(matrix):
                    totals[k] += weight * math.fsum(a * b for a, b in zip(row, states[j], strict=True))
            next_state.append([math.tanh(z) for z in totals])
            if mistake == "in-place update":
                states[i] = next_state[-1]
        states = next_state
    return [scalar_affine(v, model["project"]) for v in states]


def main():
    stored = json.loads(check_port.CASES.read_text())
    generated = build()
    assert {**stored, "cases": None} == {**generated, "cases": None}
    for actual, expected in zip(stored["cases"], generated["cases"], strict=True):
        assert {**actual, "expected": None} == {**expected, "expected": None}
        assert check_port.close(actual["expected"], expected["expected"], actual["tol"])
        assert check_port.passes(actual, direct), actual["name"]
    assert not check_port.run(reference_port)
    original, permuted = stored["cases"][1:]
    assert check_port.close(permuted["expected"], [original["expected"][i] for i in (2, 0, 3, 1)], 1e-12)
    print("PASS permutation equivariance with quadrature weights")

    for mistake in ("edge endpoint order", "omitted self edge", "kernel channel order",
                    "discard quadrature weights", "omit degree normalization", "in-place update",
                    "strict radius", "omit pointwise bias"):
        assert any(not check_port.passes(case, lambda *args: direct(*args, mistake=mistake))
                   for case in stored["cases"]), mistake
        print(f"PASS detects {mistake}")


if __name__ == "__main__":
    main()
