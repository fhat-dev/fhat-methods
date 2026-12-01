# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""An order target beyond the stage count: the failure, the warnings and the remedy.

Pendulum family x' = y, y' = -a sin(x) with a in (0.5, 1.5), three stages, target
order p=4 (three explicit stages reach order 3 on a general ODE). Errors are measured
on held-out tasks at steps inside the paper's training range (h = 0.05, 0.025) and
at small steps (h = 1e-3, 5e-4), against classical RK3.

1. Taylor term only (fit_weight=0), unweighted as in Eq. (16): the fit gives up exact
   second and third order; the tableau is first order and far worse than RK3 at every
   step. The reference warns, whatever the start.
2. The paper's full objective (finite-step term with h in (0.01, 0.1) and the RK4
   scaling baseline, plus the Taylor term): slightly better than RK3 inside the
   training range, but third order is lost, so it is far worse at small steps. The
   reference warns.
3. keep_order=3 holds the classical third-order conditions exactly: third order at
   every step, error no larger than RK3's, no warning, for both objectives.
"""

import math
import random
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from learned_rk import step
from taylor_series import sin
from train_rk import classical_order_conditions, train

RK3 = (((), (0.5,), (-1.0, 2.0)), (1 / 6, 2 / 3, 1 / 6))
RK4 = (((), (0.5,), (0.0, 0.5), (0.0, 0.0, 1.0)), (1 / 6, 1 / 3, 1 / 3, 1 / 6))
RK3_LOGITS = (0.0, math.log(4.0), 0.0)  # softmax gives RK3's weights (1/6, 2/3, 1/6)
STEPS = (20, 40, 1000, 2000)  # over t in [0, 1]: h = 0.05, 0.025, 1e-3, 5e-4


def pendulum(rate):
    return lambda y: (y[1], -rate * sin(y[0]))


def rollout(tableau, rate, state, n_steps, final_time=1.0):
    rhs = pendulum(rate)
    for _ in range(n_steps):
        state = step(rhs, state, final_time / n_steps, *tableau)
    return state


def error_ratios(tableau):
    """Per held-out task: errors relative to RK3 at STEPS, and the slope at the two smallest steps."""
    out = []
    for rate, state in HELD_OUT:
        exact = rollout(RK4, rate, state, 20_000)
        error = lambda t, n: max(abs(x - y) for x, y in zip(rollout(t, rate, state, n), exact))
        mine, classical = [error(tableau, n) for n in STEPS], [error(RK3, n) for n in STEPS]
        out.append(([m / c for m, c in zip(mine, classical)], math.log2(mine[2] / mine[3])))
    return out


def fit(samples, start, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        a, b, _ = train(samples, start, RK3_LOGITS, order=4, **options)
    return (a, b), [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]


def check_lost(label, tableau, messages, inside):
    """inside: bound on the error ratio to RK3 inside the training range."""
    assert any("does not match derivative order" in m for m in messages), f"{label}: no warning"
    results = error_ratios(tableau)
    slopes = [s for _, s in results]
    small = [r[3] for r, _ in results]
    assert max(slopes) < 1.5, f"{label}: expected first order at small steps, got {slopes}"
    assert min(small) > 50, f"{label}: expected far larger error than RK3 at small steps"
    assert all(max(r[:2]) < inside for r, _ in results), f"{label}: ratio inside the training range"
    lo, hi = min(min(r[:2]) for r, _ in results), max(max(r[:2]) for r, _ in results)
    print(f"PASS {label}: warns; {lo:.2f}-{hi:.2f} of RK3's error at h=0.05, 0.025, "
          f"{min(small):.0f}-{max(small):.0f} times RK3's at h=5e-4, slope {min(slopes):.2f}-{max(slopes):.2f}")


def check_kept(label, tableau, messages):
    assert not messages, f"{label}: unexpected warnings {messages}"
    assert max(map(abs, classical_order_conditions(*tableau, 3))) <= 1e-13
    results = error_ratios(tableau)
    slopes = [s for _, s in results]
    ratios = [x for r, _ in results for x in r]
    assert all(abs(s - 3.0) <= 0.1 for s in slopes), f"{label}: slopes {slopes}"
    assert max(ratios) <= 1.005, f"{label}: worse than RK3 at some step"
    print(f"PASS {label}: no warning, third-order conditions to rounding, slope {min(slopes):.2f}-{max(slopes):.2f} "
          f"at small steps, {min(ratios):.2f}-{max(ratios):.2f} of RK3's error at all four steps")


if __name__ == "__main__":
    rng = random.Random(1)
    taylor_tasks, full_tasks = [], []
    for _ in range(12):
        rate, state, h = rng.uniform(0.5, 1.5), (rng.uniform(-1, 1), rng.uniform(-0.5, 0.5)), rng.uniform(0.01, 0.1)
        taylor_tasks.append(dict(rhs=pendulum(rate), state=state))
        # Accurate one-step target (200 RK4 substeps) and the RK4 scaling baseline of §3.2.
        full_tasks.append(dict(rhs=pendulum(rate), state=state, h=h,
                               target=rollout(RK4, rate, state, 200, h), baseline=rollout(RK4, rate, state, 1, h)))
    rng = random.Random(7)
    HELD_OUT = [(rng.uniform(0.5, 1.5), (rng.uniform(-1, 1), rng.uniform(-0.5, 0.5))) for _ in range(3)]
    random_start = ((), (0.3,), (0.2, 0.9))

    tableau, messages = fit(taylor_tasks, RK3[0], fit_weight=0.0)
    check_lost("Taylor term only, unweighted, from RK3", tableau, messages, inside=math.inf)
    _, messages = fit(taylor_tasks, random_start, fit_weight=0.0)
    assert any("does not match derivative order" in m for m in messages), "no warning from a random start"
    print("PASS Taylor term only from a random start also warns")
    tableau, messages = fit(full_tasks, RK3[0])
    assert any("without converging" in m for m in messages), "expected the iteration cap warning"
    check_lost("full objective, unweighted, from RK3", tableau, messages, inside=1.0)
    print("PASS the unweighted full objective also reports that it stopped at the iteration cap")

    for label, samples, options in (("Taylor term only, keep_order=3", taylor_tasks, dict(fit_weight=0.0)),
                                    ("full objective, keep_order=3", full_tasks, {})):
        for start in (RK3[0], random_start):
            tableau, messages = fit(samples, start, keep_order=3, **options)
            check_kept(f"{label}{' (random start)' if start is random_start else ''}", tableau, messages)
