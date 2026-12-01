# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""An order target beyond the stage count: the failure, the warning and the remedy.

Pendulum family x' = y, y' = -a sin(x), three stages, starting from Kutta's RK3.
With order=4 and the paper's unweighted penalty, training gives up exact second and
third order to shrink the fourth-order residual and yields a first-order method that
is worse than RK3 on new tasks. Weighting the lower orders keeps third order and
reduces the error below RK3 on the same tasks.
"""

import math
import random
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from learned_rk import step
from taylor_series import sin
from train_rk import order_residuals, train

RK3 = (((), (0.5,), (-1.0, 2.0)), (1 / 6, 2 / 3, 1 / 6))
LOGITS = (0.0, math.log(4.0), 0.0)  # softmax gives RK3's weights (1/6, 2/3, 1/6)
T_FINAL = 5.0


def pendulum(rate):
    return lambda y: (y[1], -rate * sin(y[0]))


def endpoint(tableau, rate, state, n_steps):
    rhs = pendulum(rate)
    for _ in range(n_steps):
        state = step(rhs, state, T_FINAL / n_steps, *tableau)
    return state


def errors(tableau, rate, state, steps=(100, 200)):
    reference = endpoint(RK3, rate, state, 40_000)
    return [max(abs(x - y) for x, y in zip(endpoint(tableau, rate, state, n), reference)) for n in steps]


def fit(**options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        a, b, _ = train(TASKS, RK3[0], LOGITS, order=4, fit_weight=0.0, **options)
    return (a, b), [w for w in caught if issubclass(w.category, RuntimeWarning)]


if __name__ == "__main__":
    rng = random.Random(1)
    TASKS = [dict(rhs=pendulum(rng.uniform(0.5, 1.5)), state=(rng.uniform(-1, 1), rng.uniform(-0.5, 0.5)))
             for _ in range(12)]
    rng = random.Random(7)
    held_out = [(rng.uniform(0.5, 1.5), (rng.uniform(-1, 1), rng.uniform(-0.5, 0.5))) for _ in range(4)]
    baseline = [errors(RK3, rate, state) for rate, state in held_out]

    plain, warned = fit()
    lost = order_residuals(TASKS, *plain, 4)
    assert warned and "derivative order(s) [2, 3]" in str(warned[0].message), "no warning for lost orders"
    assert min(lost[1:3]) > 1e-8, "expected the unweighted fit to lose second and third order"
    plain_errors = [errors(plain, rate, state) for rate, state in held_out]
    slopes = [math.log2(e[0] / e[1]) for e in plain_errors]
    assert max(slopes) < 1.5, "expected first-order behaviour"
    assert all(e[1] > 5 * r[1] for e, r in zip(plain_errors, baseline)), "expected much larger error than RK3"
    print(f"PASS unweighted order=4 with three stages warns and loses order: slopes {min(slopes):.2f}-{max(slopes):.2f}, "
          f"error {min(e[1] / r[1] for e, r in zip(plain_errors, baseline)):.0f}x RK3 or more")

    weighted, warned = fit(order_weights=(1e6, 1e6, 1e6, 1.0))
    assert not warned, "weighted fit should keep the lower orders"
    weighted_errors = [errors(weighted, rate, state) for rate, state in held_out]
    slopes = [math.log2(e[0] / e[1]) for e in weighted_errors]
    ratios = [e[1] / r[1] for e, r in zip(weighted_errors, baseline)]
    assert all(abs(s - 3.0) <= 0.15 for s in slopes), "weighted fit should stay third order"
    assert max(ratios) < 1.0, "weighted fit should beat RK3 on the held-out tasks"
    print(f"PASS weighted lower orders keep third order (slopes {min(slopes):.2f}-{max(slopes):.2f}) "
          f"and error {min(ratios):.2f}-{max(ratios):.2f} of RK3")
