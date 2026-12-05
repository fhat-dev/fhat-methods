# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Print the portable DeepONet cases as JSON."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from deeponet import predict


def reference_port(sensors, queries, model):
    return predict(sensors, queries, model).tolist()


def build():
    model = {
        "branch": [
            [[[0.2, -1.4, 0.7], [-0.5, 0.4, 0.7]], [0.25, 0.15]],
            [[[0.8, 0.1], [-0.5, 0.3]], [0.3, -0.27]],
        ],
        "trunk": [
            [[[1.2, 0.4], [-0.5, 1.6]], [-0.19, 0.35]],
            [[[-0.9, 0.6], [1.5, 0.25]], [0.3, -0.4]],
        ],
        "bias": [0.7],
    }
    inputs = [[0.6, -1.1, 0.8], [0.4, 1.3, -0.4]]
    queries = [[0.2, -0.3], [-0.5, 0.9], [0.75, 0.8]]
    cases = [
        {"name": "two functions by three independent queries", "args": [inputs, queries, model]},
        {"name": "one function at a repeated and a new query",
         "args": [inputs[1:], [queries[2], [0.8, -0.3], queries[2]], model]},
        {"name": "sensor vector in the trained sensor order",
         "args": [[inputs[0], inputs[0][::-1]], [queries[1]], model]},
    ]
    for case in cases:
        case.update(expected=reference_port(*case["args"]), tol=1e-12)
    return {
        "format": 1, "method": "deeponet", "version": "0.1.0",
        "interface": (
            "Implement predict(sensors, queries, model). sensors is [functions, input_sensor_count] "
            "with the columns in the training sensor order. queries is [queries, coordinate_dimension]. "
            "model.branch and model.trunk are lists of [weights, bias], with weights [out,in] and bias [out]. "
            "Use tanh after each affine map except the final branch layer. The last trunk layer uses tanh. "
            "Both subnetworks finish with the same width. Return Cartesian-product predictions "
            "[functions, queries] as nested lists. Each entry is the branch/trunk inner product plus "
            "the scalar model.bias[0]. Each case supplies positional args and an absolute entrywise tolerance."
        ),
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, allow_nan=False))
