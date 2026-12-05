# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Print the portable fixtures as JSON."""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from fno import Block, FNO, predict, spectral


def model_from_dict(parameters):
    return FNO(np.asarray(parameters["lift"]), np.asarray(parameters["lift_bias"]),
               [Block(*(np.asarray(block[key]) for key in ("modes", "pointwise", "bias")))
                for block in parameters["blocks"]],
               np.asarray(parameters["project"]), np.asarray(parameters["project_bias"]))


def spectral_port(values, modes):
    return spectral(np.asarray([values]), np.asarray(modes))[0].tolist()


def predict_port(values, parameters):
    return predict(model_from_dict(parameters), np.asarray([values]))[0].tolist()


REFERENCE = {"spectral": spectral_port, "predict": predict_port}


def build():
    modes = [
        [[[0.2, 0], [-0.3, 0]], [[0.1, 0], [0.5, 0]]],
        [[[0.4, -0.2], [0.3, 0.5]], [[-0.6, 0.1], [-0.2, -0.4]]],
        [[[-0.3, 0.1], [0.2, 0.6]], [[0.8, -0.2], [0.1, 0.3]]],
    ]
    values = [[0.6, -0.4], [-0.2, 0.9], [0.5, 1.1], [-0.7, 0.3],
              [0.4, -0.9], [1.1, 0.1], [0.2, -0.8]]
    parameters = {
        "lift": [[1.1, 0.4], [-0.2, 0.7]], "lift_bias": [0.15, -0.1],
        "blocks": [
            {"modes": modes, "pointwise": [[-0.25, 0.55], [0.3, 0.6]], "bias": [0.3, -0.15]},
            {"modes": modes[:2], "pointwise": [[0.9, -0.65], [0.4, 0.7]], "bias": [-0.2, 0.18]},
        ],
        "project": [[0.6, 0.4], [-0.3, 1.3]], "project_bias": [-0.1, 0.2],
    }
    cases = [
        {"name": "odd grid with complex channel mixing", "operation": "spectral", "args": [values, modes]},
        {"name": "even grid with an omitted Nyquist bin", "operation": "spectral",
         "args": [values + [[0.3, -0.5]], modes]},
        {"name": "two nonlinear blocks with affine lifting and projection", "operation": "predict",
         "args": [values, parameters]},
    ]
    for case in cases:
        case["expected"] = REFERENCE[case["operation"]](*case["args"])
        case["tol"] = 2e-12
    return {
        "format": 1, "method": "fourier-neural-operator", "version": "0.1.0",
        "interface": (
            "A single periodic field is a real [grid, channels] array, sampled at j/N. "
            "Implement spectral(values, modes) and predict(values, parameters). "
            "spectral returns [grid, output_channels]. modes is [M, out, in, 2], "
            "where the last pair gives real and imaginary parts. Store k=0 through M-1, "
            "take k=0 real, set the omitted frequencies to zero, and use conjugate "
            "weights for the negative modes. For predict, lift and project matrices "
            "are [out,in] and their biases are [out]. Lift pointwise first. For each "
            "block apply tanh(spectral(v, modes) + pointwise @ v + bias) at each node. "
            "Project pointwise after the final activation. Return nested real lists. "
            "Each case supplies positional args and an absolute entrywise tolerance."
        ),
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, allow_nan=False))
