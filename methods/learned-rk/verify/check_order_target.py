# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Order targets, lost orders, the warnings and the remedy, on a pendulum family.

Pendulum family x' = y, y' = -a sin(x) with a in (0.5, 1.5), three stages (three explicit
stages reach order 3 on a general ODE). Errors are measured on held-out tasks against
classical RK3 at steps inside the paper's training range (h = 0.05, 0.025) and at small
steps (h = 1e-3, 5e-4).

Without keep_order the fitted tableau matches the derivative orders only approximately,
so its error stops falling like h^3 at small steps, and the reference warns:
- Taylor term only (fit_weight=0), target order 4, as in Eq. (16), from RK3 or random;
- the paper's full objective (h in (0.01, 0.1), scaling baseline of the target order),
  with target order 4 and also with the reachable target order 3.
With keep_order=3 every one of these fits keeps third order to rounding, does not warn
and is at most about as inaccurate as RK3 at all four steps. Scaling the states by 1e-5
changes neither the fitted tableau nor the warnings.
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


def pendulum(rate, scale=1.0):
    """States multiplied by scale: x' = y, y' = -rate * scale * sin(x / scale)."""
    if scale == 1.0:
        return lambda y: (y[1], -rate * sin(y[0]))
    return lambda y: (y[1], -rate * scale * sin(y[0] / scale))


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


def fit(samples, start, order=4, **options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        a, b, _ = train(samples, start, RK3_LOGITS, order=order, **options)
    return (a, b), [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]


LOST = "the fitted tableau matches derivative order"


def check_lost(label, tableau, messages, inside):
    """inside: bound on the error ratio to RK3 inside the training range."""
    assert any(LOST in m for m in messages), f"{label}: no warning"
    results = error_ratios(tableau)
    slopes = [s for _, s in results]
    small = [r[3] for r, _ in results]
    assert max(slopes) < 1.5, f"{label}: expected first order at small steps, got {slopes}"
    assert min(small) > 50, f"{label}: expected far larger error than RK3 at small steps"
    capped = any("without converging" in m for m in messages)
    assert all(max(r[:2]) < inside for r, _ in results), f"{label}: ratio inside the training range"
    lo, hi = min(min(r[:2]) for r, _ in results), max(max(r[:2]) for r, _ in results)
    print(f"PASS {label}: warns; {lo:.2f}-{hi:.2f} of RK3's error at h=0.05, 0.025, "
          f"{min(small):.0f}-{max(small):.0f} times RK3's at h=5e-4, slope {min(slopes):.2f}-{max(slopes):.2f}"
          + ("; stopped at the iteration cap and warned" if capped else "; converged"))


def check_kept(label, tableau, messages):
    assert not messages, f"{label}: unexpected warnings {messages}"
    assert max(map(abs, classical_order_conditions(*tableau, 3))) <= 1e-13
    results = error_ratios(tableau)
    slopes = [s for _, s in results]
    ratios = [x for r, _ in results for x in r]
    assert all(abs(s - 3.0) <= 0.1 for s in slopes), f"{label}: slopes {slopes}"
    assert max(ratios) <= 1.002, f"{label}: worse than RK3 at some step"
    print(f"PASS {label}: no warning, third-order conditions to rounding, slope {min(slopes):.2f}-{max(slopes):.2f} "
          f"at small steps, {min(ratios):.2f}-{max(ratios):.2f} of RK3's error at all four steps")


if __name__ == "__main__":
    def tasks(scale=1.0, baseline=RK4):
        rng = random.Random(1)
        out = []
        for _ in range(12):
            rate, h = rng.uniform(0.5, 1.5), None
            state = (scale * rng.uniform(-1, 1), scale * rng.uniform(-0.5, 0.5))
            h = rng.uniform(0.01, 0.1)
            rhs = pendulum(rate, scale)
            # Accurate one-step target (200 RK4 substeps) and the scaling baseline of §3.2.
            target = state
            for _ in range(200):
                target = step(rhs, target, h / 200, *RK4)
            out.append(dict(rhs=rhs, state=state, h=h, target=target, baseline=step(rhs, state, h, *baseline)))
        return out

    full4, full3 = tasks(), tasks(baseline=RK3)
    taylor = [dict(rhs=t["rhs"], state=t["state"]) for t in full4]
    rng = random.Random(7)
    HELD_OUT = [(rng.uniform(0.5, 1.5), (rng.uniform(-1, 1), rng.uniform(-0.5, 0.5))) for _ in range(3)]
    random_start = ((), (0.3,), (0.2, 0.9))

    plain_taylor, messages = fit(taylor, RK3[0], fit_weight=0.0)
    check_lost("Taylor term only, target 4, from RK3", plain_taylor, messages, inside=math.inf)
    _, messages = fit(taylor, random_start, fit_weight=0.0)
    assert any(LOST in m for m in messages), "no warning from a random start"
    print("PASS Taylor term only from a random start also warns")
    tableau, messages = fit(full4, RK3[0])
    check_lost("full objective, target 4, RK4 baseline, from RK3", tableau, messages, inside=1.0)
    tableau, messages = fit(full3, RK3[0], order=3)
    check_lost("full objective, reachable target 3, RK3 baseline, from RK3", tableau, messages, inside=math.inf)

    kept_taylor = None
    for label, samples, order, options in (
            ("Taylor term only, target 4, keep_order=3", taylor, 4, dict(fit_weight=0.0)),
            ("full objective, target 4, keep_order=3", full4, 4, {}),
            ("full objective, target 3, keep_order=3", full3, 3, {})):
        for start in (RK3[0], random_start):
            tableau, messages = fit(samples, start, order=order, keep_order=3, **options)
            check_kept(f"{label}{' (random start)' if start is random_start else ''}", tableau, messages)
            if kept_taylor is None:
                kept_taylor = tableau

    small = [dict(rhs=t["rhs"], state=t["state"]) for t in tasks(scale=1e-5)]
    for label, reference, options in (("unweighted", plain_taylor, {}), ("keep_order=3", kept_taylor, dict(keep_order=3))):
        tableau, messages = fit(small, RK3[0], fit_weight=0.0, **options)
        flat = lambda t: [x for row in t[0] for x in row] + list(t[1])
        gap = max(abs(x - y) for x, y in zip(flat(tableau), flat(reference)))
        assert gap <= 1e-6, f"scaled states changed the {label} fit by {gap}"
        assert any(LOST in m for m in messages) == (label == "unweighted"), f"scaled {label}: warnings {messages}"
        print(f"PASS states scaled by 1e-5, {label}: same tableau (max coefficient change {gap:.1e}) and same warnings")
