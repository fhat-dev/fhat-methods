# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check fixture regeneration, the actual reference and realistic porting mistakes."""
import json
import sys
from cmath import tanh
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))
import check_port
import make_cases

reference = make_cases.reference
stored = json.loads(check_port.CASES.read_text())
rebuilt = json.loads(json.dumps(make_cases.build()))
assert stored.keys() == rebuilt.keys()
assert {k: v for k, v in stored.items() if k != "cases"} == {k: v for k, v in rebuilt.items() if k != "cases"}
for original, fresh in zip(stored["cases"], rebuilt["cases"], strict=True):
    assert {k: v for k, v in original.items() if k != "expected"} == {k: v for k, v in fresh.items() if k != "expected"}
    assert check_port.close(fresh["expected"], original["expected"], original["tol"])
assert check_port.run(reference) == 0


def explicit_spring_loss(weights, pairs, substeps):
    """Independent Heun rollout of the scalar spring and its velocity; allows complex weights."""
    s, a, c = weights

    def acceleration(q, v):
        t = tanh(q)
        return -(s*q + a*t) * (s + a*(1 - t*t)) - c*c*v

    total = 0
    for (q, v), (q_target, v_target), dt in pairs:
        h = dt / substeps
        for _ in range(substeps):
            first = acceleration(q, v)
            q_trial, v_trial = q + h*v, v + h*first
            second = acceleration(q_trial, v_trial)
            q += h * (v + v_trial) / 2
            v += h * (first + second) / 2
        total += ((q-q_target)**2 + (v-v_target)**2) / dt**2
    return total / len(pairs)


case = next(item for item in stored["cases"] if item["operation"] == "spring_loss_gradient")
inputs = case["inputs"]
weights = inputs["weights"]
loss = explicit_spring_loss(weights, inputs["pairs"], inputs["substeps"]).real
derivatives = []
for j in range(len(weights)):
    shifted = weights.copy()
    shifted[j] += 1e-20j
    shifted_loss = explicit_spring_loss(shifted, inputs["pairs"], inputs["substeps"])
    derivatives.append(shifted_loss.imag / 1e-20)
assert check_port.close([loss, derivatives], case["expected"], case["tol"])
print("PASS training loss and three weight derivatives against independent complex-step rollout")

def reverse_skew(grad_v, lower, upper, drive, alpha=0.0):
    return reference.drift(grad_v, lower, [[-v for v in row] for row in upper], drive, alpha)


def omit_force(grad_v, lower, upper, drive, alpha=0.0):
    return reference.drift(grad_v, lower, upper, [0.]*len(drive), alpha)


def omit_floor(x, lift, jacobian, beta=0.0):
    return reference.potential(x, lift, jacobian, 0.)


def detached_lift(weights, pairs, substeps=1):
    loss, derivatives = reference.spring_loss_gradient(weights, pairs, substeps)
    derivatives[1] = 0.0
    return [loss, derivatives]


mutants = [("reversed skew sign", "drift", reverse_skew),
           ("dropped drive", "drift", omit_force), ("dropped potential floor", "potential", omit_floor),
           ("detached nonlinear lift", "spring_loss_gradient", detached_lift)]

for label, operation, mutant in mutants:
    port = SimpleNamespace(**{**vars(reference), operation: mutant})
    caught = check_port.failed_cases(port, stored["cases"])
    assert caught, f"fixed cases missed {label}"
    print(f"PASS caught {label}: {caught[0]}")
