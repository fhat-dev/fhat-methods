# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""Regenerate portable GKN cases."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from gkn import predict


def reference_port(points, features, weights, model):
    return predict(points, features, weights, model).tolist()


def build():
    model = {
        "radius": 0.5, "steps": 2,
        "lift": [[[0.4, -0.75], [0.2, 0.9]], [0.15, -0.1]],
        "kernel": [
            [[[0.4, 0.1, 0.2, -0.3], [0.8, -0.6, 0.3, 0.1]], [0.2, 0.15]],
            [[[0.32, -0.7], [0.5, 0.6], [-0.9, 0.17], [0.2, 0.4]], [0.2, 0., 0.3, -0.1]],
        ],
        "pointwise": [[[0.6, -0.2], [0.3, 0.35]], [0.12, -0.08]],
        "project": [[[0.7, -1.2]], [0.3]],
    }
    # The edge from 0 to 0.5 is exactly on the inclusive radius.
    nodes, features = [[0.], [0.5], [0.72], [1.]], [[0.6], [-0.35], [0.9], [0.1]]
    weights = [0.2, 0.31, 0.47, 0.]
    permutation = [2, 0, 3, 1]
    cases = [
        {"name": "irregular neighborhoods with unequal degrees",
         "args": [nodes, features, None, model]},
        {"name": "unequal integration weights with a query-only node",
         "args": [nodes, features, weights, model]},
        {"name": "permuted nodes and integration weights",
         "args": [[nodes[i] for i in permutation], [features[i] for i in permutation],
                  [weights[i] for i in permutation], model]},
    ]
    for case in cases:
        case.update(expected=reference_port(*case["args"]), tol=1e-12)
    return {
        "format": 1, "method": "graph-kernel-network", "version": "0.1.0",
        "interface": (
            "Implement predict(points, features, node_weights, model) and return [node, output_channel] "
            "as nested real lists. points and features are [node, physical_coordinate] and [node, input_channel]. "
            "Each affine layer is [weights, bias], with [out,in] weights. Lift [x_i, a_i]. For each receiver i, "
            "include all senders j at Euclidean distance <= radius, including i. Kernel input is [x_i,x_j,a_i,a_j]. "
            "Apply tanh to hidden kernel layers and reshape the linear output row-major to [out,in]. "
            "The edge weight is 1/degree(i) if node_weights is null, or node_weights[j] with no renormalization. "
            "At each step apply tanh to pointwise(old_state[i]) plus the weighted sum of kernel matrices "
            "times old_state[j], updating all nodes simultaneously. Reuse the same model at each step. "
            "Project the final state. Each case gives positional args and an absolute entrywise tolerance."
        ),
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, allow_nan=False))
