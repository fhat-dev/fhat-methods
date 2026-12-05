# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Verify the fixture values independently and reject typical implementation errors."""

import cmath
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "checks"), str(ROOT / "reference")]
import check_port
from fno import loss_and_gradient
from make_cases import REFERENCE, build, model_from_dict


def direct_spectral(values, modes):
    size = len(values)
    inputs, outputs = len(values[0]), len(modes[0])
    phase = [[cmath.exp(2j * cmath.pi * j * k / size) for j in range(size)]
             for k in range(len(modes))]
    transformed = [[sum(values[j][i] * w.conjugate() for j, w in enumerate(wave)) / size
                    for i in range(inputs)] for wave in phase]
    mixed = [[sum(complex(*pair) * amp for pair, amp in zip(row, coeff, strict=True))
              for row in matrix] for matrix, coeff in zip(modes, transformed, strict=True)]
    return [[mixed[0][o].real
             + 2 * sum((mixed[k][o] * phase[k][j]).real for k in range(1, len(modes)))
             for o in range(outputs)] for j in range(size)]


def affine(values, matrix, bias):
    return [[sum(x * w for x, w in zip(v, row, strict=True)) + b
             for row, b in zip(matrix, bias, strict=True)] for v in values]


def direct_predict(values, weights, skip=None):
    if skip != "lifting":
        values = affine(values, weights["lift"], weights["lift_bias"])
    for block in weights["blocks"]:
        pointwise = affine(values, block["pointwise"], block["bias"])
        filtered = direct_spectral(values, block["modes"])
        values = [[p + f for p, f in zip(row, spec, strict=True)]
                  for row, spec in zip(pointwise, filtered, strict=True)]
        if skip != "activation":
            values = [[float(np.tanh(x)) for x in row] for row in values]
    return values if skip == "projection" else affine(values, weights["project"], weights["project_bias"])


def shifted_modes(values, modes):
    return direct_spectral(values, modes[:1] + modes[:0:-1])


def transposed_channels(values, modes):
    return direct_spectral(values, [list(map(list, zip(*matrix))) for matrix in modes])


def wrong_scaling(values, modes):
    return [[x / len(values) for x in row] for row in direct_spectral(values, modes)]


def check_gradient(case):
    values, parameters = case["args"]
    model = model_from_dict(deepcopy(parameters))
    x = np.asarray([values])
    targets = 0.35 * x[..., ::-1]
    _, gradient = loss_and_gradient(model, x, targets)
    step = 1e-6
    for array, expected in zip(model.arrays(), gradient.arrays(), strict=True):
        for index in np.ndindex(array.shape):
            initial = array[index]
            array[index] = initial + step
            high, _ = loss_and_gradient(model, x, targets)
            array[index] = initial - step
            low, _ = loss_and_gradient(model, x, targets)
            array[index] = initial
            assert abs((high - low) / (2 * step) - expected[index]) < 2e-9, index


def main():
    stored = json.loads(check_port.CASES.read_text())
    regenerated = build()
    for actual, expected in zip(stored["cases"], regenerated["cases"], strict=True):
        assert {**actual, "expected": None} == {**expected, "expected": None}
        assert check_port.close(actual["expected"], expected["expected"], actual["tol"])
    assert {**stored, "cases": None} == {**regenerated, "cases": None}
    assert not check_port.run(REFERENCE)
    cases = [*stored["cases"], *check_port.transfer_cases()]
    direct = {"spectral": direct_spectral, "predict": direct_predict}
    assert all(check_port.passes(case, direct) for case in cases)
    print("PASS direct DFT and independent affine and nonlinear evaluation")

    for name, mutant in (("mode indexing", shifted_modes), ("channel mixing", transposed_channels),
                         ("FFT scaling", wrong_scaling)):
        assert any(not check_port.passes(case, dict(direct, spectral=mutant)) for case in cases)
        print(f"PASS detects broken {name}")
    for stage in ("lifting", "activation", "projection"):
        def broken(values, weights):
            return direct_predict(values, weights, skip=stage)
        assert any(not check_port.passes(case, dict(direct, predict=broken)) for case in cases)
        print(f"PASS detects broken {stage}")
    full_case = next(case for case in cases if case["operation"] == "predict")
    check_gradient(full_case)
    print("PASS finite differences for all lifting, block and projection parameters")


if __name__ == "__main__":
    main()
