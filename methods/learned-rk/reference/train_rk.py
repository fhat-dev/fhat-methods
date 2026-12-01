# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Small autonomous RK trainer for right-hand sides that accept Taylor series."""

import math
import warnings

from learned_rk import _sample_residuals, step
from taylor_series import Series, coefficients

# Highest classical order an explicit RK method with s stages can have (Butcher's barriers).
# A higher target is reachable only through special structure of the family.
GENERIC_ORDER = {1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 5, 7: 6, 8: 6, 9: 7, 10: 7, 11: 8}
DEFAULT_ITERS = 200


def _derivatives(series, order):
    vectors = [coefficients(value, order + 1) for value in series]
    return tuple(tuple(math.factorial(k) * c[k] for c in vectors) for k in range(1, order + 1))


def rk_derivatives(rhs, state, a, b, order):
    """Return the h derivatives of the given tableau's step, of orders 1 through order."""
    h = Series((0.0, 1.0) + (0.0,) * (order - 1))
    return _derivatives(step(rhs, state, h, a, b), order)


def _flow_series(rhs, state, order):
    """Use [h^(k+1)] y = [h^k] f(y)/(k+1) to expand the exact local flow."""
    series = [Series((value,) + (0.0,) * order) for value in state]
    for k in range(order):
        slopes = rhs(tuple(series))
        series = [Series(y.coefficients[:k + 1] + (coefficients(f, order + 1)[k] / (k + 1),)
                         + (0.0,) * (order - k - 1)) for y, f in zip(series, slopes, strict=True)]
    return series


def flow_derivatives(rhs, state, order):
    """Return the exact local flow's h derivatives, of orders 1 through order."""
    return _derivatives(_flow_series(rhs, state, order), order)


def order_residuals(samples, a, b, order):
    """Mean squared derivative residual of each order 1..order, relative to the flow's size.

    Entry k-1 is the mean over samples of ||D_k(exact) - D_k(RK)||^2 / (1 + ||D_k(exact)||^2).
    A value at roundoff level means the tableau matches order k on these samples.
    """
    totals = [0.0] * order
    for sample in samples:
        exact = flow_derivatives(sample["rhs"], sample["state"], order)
        model = rk_derivatives(sample["rhs"], sample["state"], a, b, order)
        for k, (x, y) in enumerate(zip(exact, model, strict=True)):
            totals[k] += (math.fsum((p - q) ** 2 for p, q in zip(x, y, strict=True))
                          / (1.0 + math.fsum(p * p for p in x)))
    return [total / len(samples) for total in totals]


def _softmax(logits):
    shift = max(logits)
    unnormalized = [math.exp(x - shift) for x in logits]
    total = math.fsum(unnormalized)
    return tuple(weight / total for weight in unnormalized)


def _dot(left, right):
    return math.fsum(x * y for x, y in zip(left, right, strict=True))


def _solve_positive_definite(matrix, rhs):
    """Solve with a Cholesky factorization of the small damped normal matrix."""
    lower = []
    forward = []
    for i, row in enumerate(matrix):
        entries = []
        for j in range(i):
            entries.append((row[j] - _dot(entries, lower[j][:j])) / lower[j][j])
        diagonal = math.sqrt(row[i] - _dot(entries, entries))
        lower.append(entries + [diagonal])
        forward.append((rhs[i] - _dot(entries, forward)) / diagonal)
    answer = [0.0] * len(rhs)
    for i in reversed(range(len(rhs))):
        tail = math.fsum(lower[j][i] * answer[j] for j in range(i + 1, len(rhs)))
        answer[i] = (forward[i] - tail) / lower[i][i]
    return answer


def train(samples, a0, logits0, order, fit_weight=1.0, order_weight=1.0, max_iters=None, *,
          order_weights=None):
    """Fit one tableau to raw tasks with deterministic damped Gauss–Newton.

    Each sample has rhs and state, and for an active finite-h loss also h, target
    and baseline. Derive the order targets from rhs. Return (A, b, mean loss).
    max_iters=0 evaluates the initial tableau; None uses DEFAULT_ITERS and stops
    earlier once converged. order_weights (one per derivative order, default all
    ones as in Eq. (16)) can protect lower orders when the target order is above
    what the stage count can reach on the family. If training loses a derivative
    order that the starting tableau matched, a RuntimeWarning says so.
    """
    if not logits0 or tuple(map(len, a0)) != tuple(range(len(logits0))):
        raise ValueError("initial rows must have lengths 0, 1, ..., s-1 with s logits")
    if order < 1 or min(fit_weight, order_weight) < 0 or fit_weight + order_weight <= 0:
        raise ValueError("use positive derivative order and nonnegative weights with an active term")
    if max_iters is None:
        max_iters = DEFAULT_ITERS
    if max_iters < 0:
        raise ValueError("iteration budget cannot be negative")
    if order_weights is not None and (len(order_weights) != order or min(order_weights) < 0):
        raise ValueError("order_weights needs one nonnegative weight per derivative order")
    prepared = [dict(sample) for sample in samples]
    if not prepared:
        raise ValueError("need at least one training task")
    if order_weight:
        for sample in prepared:
            sample["target_derivatives"] = flow_derivatives(sample["rhs"], sample["state"], order)

    stages = len(logits0)
    row_starts = [i * (i - 1) // 2 for i in range(stages + 1)]
    offset = row_starts[-1]
    # Fix the final logit at zero since a common shift leaves the softmax unchanged.
    parameters = [x for row in a0 for x in row] + [z - logits0[-1] for z in logits0[:-1]]

    def unpack(values):
        a = tuple(tuple(values[i:j]) for i, j in zip(row_starts, row_starts[1:]))
        return a, _softmax([*values[offset:], 0.0])

    def residuals(values):
        a, b = unpack(values)
        errors = []
        for sample in prepared:
            rhs, state = sample["rhs"], sample["state"]
            if fit_weight:
                sample["prediction"] = step(rhs, state, sample["h"], a, b)
            if order_weight:
                sample["prediction_derivatives"] = rk_derivatives(rhs, state, a, b, order)
            errors.extend(_sample_residuals(sample, fit_weight, order_weight, order_weights))
        return errors

    start = parameters.copy()
    errors = residuals(parameters)
    loss = _dot(errors, errors)
    if not math.isfinite(loss):
        raise ValueError("initial loss must be finite")
    damping = 1e-3
    for _ in range(max_iters):
        columns = []
        for j, value in enumerate(parameters):
            delta = 1e-5 * max(1.0, abs(value))
            plus, minus = parameters.copy(), parameters.copy()
            plus[j], minus[j] = value + delta, value - delta
            columns.append([(u - v) / (2 * delta)
                            for u, v in zip(residuals(plus), residuals(minus), strict=True)])
        negative_gradient = [-_dot(column, errors) for column in columns]
        if max(map(abs, negative_gradient), default=0.0) <= 1e-11:
            break
        normal = [[_dot(u, v) + (damping if i == j else 0.0) for j, v in enumerate(columns)]
                  for i, u in enumerate(columns)]
        update = _solve_positive_definite(normal, negative_gradient)
        if max(map(abs, update)) <= 1e-10 * max(1.0, *map(abs, parameters)):
            break
        trial = [p + d for p, d in zip(parameters, update, strict=True)]
        trial_errors = residuals(trial)
        trial_loss = _dot(trial_errors, trial_errors)
        if trial_loss < loss:
            parameters, errors, loss = trial, trial_errors, trial_loss
            damping = max(damping / 3.0, 1e-12)
        else:
            damping *= 10.0
    a, b = unpack(parameters)
    if order_weight and order > 1:
        _warn_on_lost_orders(prepared, unpack(start), (a, b), order)
    return a, b, loss / len(prepared)


def _warn_on_lost_orders(samples, start, end, order, matched=1e-20, lost=1e-10):
    """Warn when a lower derivative order matched at the start is no longer matched."""
    before = order_residuals(samples, *start, order)
    after = order_residuals(samples, *end, order)
    dropped = [k for k in range(1, order) if before[k - 1] <= matched and after[k - 1] > lost]
    stages = len(end[1])
    if dropped:
        reach = GENERIC_ORDER.get(stages)
        hint = (f" {stages} explicit stages reach order {reach} in general, below the target {order}."
                if reach is not None and order > reach else "")
        warnings.warn(
            f"training traded exact matching of derivative order(s) {dropped} for the higher ones; "
            f"the fitted tableau can be less accurate than the starting one.{hint} Lower `order`, "
            "weight the lower orders with order_weights, and compare held-out rollouts with a "
            "classical tableau of the same stage count.", RuntimeWarning, stacklevel=2)
