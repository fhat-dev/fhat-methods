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
MAX_ITERS = 2000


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


def _solve(matrix, rhs):
    """Solve a small dense linear system by Gaussian elimination with partial pivoting."""
    n = len(rhs)
    rows = [list(row) + [value] for row, value in zip(matrix, rhs, strict=True)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda i: abs(rows[i][col]))
        if rows[pivot][col] == 0.0:
            raise ZeroDivisionError("singular system")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for i in range(col + 1, n):
            factor = rows[i][col] / rows[col][col]
            if factor:
                rows[i] = [x - factor * y for x, y in zip(rows[i], rows[col], strict=True)]
    answer = [0.0] * n
    for i in reversed(range(n)):
        answer[i] = (rows[i][-1] - math.fsum(rows[i][j] * answer[j] for j in range(i + 1, n))) / rows[i][i]
    return answer


def classical_order_conditions(a, b, order):
    """Residuals of the classical order conditions of orders 2 through order (at most 4).

    These hold for every smooth ODE, with c = A 1: b.c = 1/2; b.c^2 = 1/3, b.Ac = 1/6;
    b.c^3 = 1/4, b.(c*Ac) = 1/8, b.Ac^2 = 1/12, b.AAc = 1/24. Order 1 (sum b = 1)
    always holds through the softmax.
    """
    if not 2 <= order <= 4:
        raise ValueError("classical conditions are provided for orders 2 to 4")
    s = len(b)
    full = [[a[i][j] if j < i else 0.0 for j in range(s)] for i in range(s)]
    c = [math.fsum(row) for row in full]

    def times_a(vector):
        return [math.fsum(row[j] * vector[j] for j in range(s)) for row in full]

    def with_b(vector):
        return _dot(b, vector)

    out = [with_b(c) - 1 / 2]
    if order >= 3:
        c2, ac = [x * x for x in c], times_a(c)
        out += [with_b(c2) - 1 / 3, with_b(ac) - 1 / 6]
    if order >= 4:
        out += [with_b([x**3 for x in c]) - 1 / 4, with_b([x * y for x, y in zip(c, ac)]) - 1 / 8,
                with_b(times_a(c2)) - 1 / 12, with_b(times_a(ac)) - 1 / 24]
    return out


def _jacobian(function, values):
    columns = []
    for j, value in enumerate(values):
        delta = 1e-6 * max(1.0, abs(value))
        plus, minus = list(values), list(values)
        plus[j], minus[j] = value + delta, value - delta
        columns.append([(u - v) / (2 * delta) for u, v in zip(function(plus), function(minus), strict=True)])
    return columns  # one column per parameter


def _project(constraints, values, tol=1e-14, max_steps=50):
    """Move values to the nearest point found by Newton steps with constraints(values) = 0."""
    values = list(values)
    for _ in range(max_steps):
        g = constraints(values)
        if max(map(abs, g)) <= tol:
            return values
        columns = _jacobian(constraints, values)
        rows = list(zip(*columns))  # constraint gradients
        gram = [[_dot(u, v) for v in rows] for u in rows]
        try:
            multipliers = _solve(gram, [-x for x in g])
        except ZeroDivisionError:
            return None
        values = [x + math.fsum(m * row[j] for m, row in zip(multipliers, rows))
                  for j, x in enumerate(values)]
    return values if max(map(abs, constraints(values))) <= 1e-12 else None


def train(samples, a0, logits0, order, fit_weight=1.0, order_weight=1.0, max_iters=None, *,
          order_weights=None, keep_order=None):
    """Fit one tableau to raw tasks with deterministic damped Gauss–Newton.

    Each sample has rhs and state, and for an active finite-h loss also h, target
    and baseline. Derive the order targets from rhs. Return (A, b, mean loss).
    max_iters=0 evaluates the initial tableau. max_iters=None iterates until
    converged, up to MAX_ITERS. A RuntimeWarning reports a fit that used up its
    iterations.

    keep_order=q (2 to 4) holds the classical order conditions up to order q exactly,
    to rounding, during the whole fit; use it when the target order is above what the
    stage count can reach. order_weights (one per derivative order, default all ones
    as in Eq. (16)) only weights the penalty. After training, a RuntimeWarning
    reports derivative orders that the stage count could match on any ODE but the
    fitted tableau does not match on the training tasks.
    """
    stages = len(logits0)
    if not logits0 or tuple(map(len, a0)) != tuple(range(stages)):
        raise ValueError("initial rows must have lengths 0, 1, ..., s-1 with s logits")
    if order < 1 or min(fit_weight, order_weight) < 0 or fit_weight + order_weight <= 0:
        raise ValueError("use positive derivative order and nonnegative weights with an active term")
    budget = MAX_ITERS if max_iters is None else max_iters
    if budget < 0:
        raise ValueError("iteration budget cannot be negative")
    if order_weights is not None and (len(order_weights) != order or min(order_weights) < 0):
        raise ValueError("order_weights needs one nonnegative weight per derivative order")
    reach = GENERIC_ORDER.get(stages, order)
    if keep_order is not None and not (2 <= keep_order <= min(4, reach, order)):
        raise ValueError(f"keep_order must be between 2 and {min(4, reach, order)} for {stages} stages "
                         f"and order {order}")
    prepared = [dict(sample) for sample in samples]
    if not prepared:
        raise ValueError("need at least one training task")
    if order_weight:
        for sample in prepared:
            sample["target_derivatives"] = flow_derivatives(sample["rhs"], sample["state"], order)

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

    constraints = None
    if keep_order:
        def constraints(values):
            return classical_order_conditions(*unpack(values), keep_order)

        projected = _project(constraints, parameters)
        if projected is None:
            raise ValueError(f"could not move the starting tableau onto the order-{keep_order} conditions; "
                             f"start from a classical tableau of order {keep_order}")
        parameters = projected

    errors = residuals(parameters)
    loss = _dot(errors, errors)
    if not math.isfinite(loss):
        raise ValueError("initial loss must be finite")
    damping, converged = 1e-3, budget == 0
    for _ in range(budget):
        columns = _jacobian(residuals, parameters)
        gradient = [_dot(column, errors) for column in columns]
        normal = [[_dot(u, v) + (damping if i == j else 0.0) for j, v in enumerate(columns)]
                  for i, u in enumerate(columns)]
        if constraints is None:
            if max(map(abs, gradient), default=0.0) <= 1e-11:
                converged = True
                break
            update = _solve_positive_definite(normal, [-g for g in gradient])
        else:
            # Gauss–Newton step on the tangent space of the order conditions.
            rows = list(zip(*_jacobian(constraints, parameters)))
            n, m = len(parameters), len(rows)
            kkt = [list(normal[i]) + [rows[k][i] for k in range(m)] for i in range(n)]
            kkt += [list(row) + [0.0] * m for row in rows]
            try:
                update = _solve(kkt, [-g for g in gradient] + [0.0] * m)[:n]
            except ZeroDivisionError:
                damping *= 10.0
                continue
        if max(map(abs, update)) <= 1e-10 * max(1.0, *map(abs, parameters)):
            converged = True
            break
        trial = [p + d for p, d in zip(parameters, update, strict=True)]
        if constraints is not None:
            trial = _project(constraints, trial)
        trial_errors = residuals(trial) if trial is not None else None
        trial_loss = _dot(trial_errors, trial_errors) if trial_errors is not None else math.inf
        if trial_loss < loss:
            if loss - trial_loss <= 1e-15 * loss:
                parameters, errors, loss, converged = trial, trial_errors, trial_loss, True
                break
            parameters, errors, loss = trial, trial_errors, trial_loss
            damping = max(damping / 3.0, 1e-12)
        else:
            damping *= 10.0
    a, b = unpack(parameters)
    if not converged:
        warnings.warn(f"training stopped after {budget} iterations without converging; the tableau "
                      "and the numbers derived from it are not final. Raise max_iters.",
                      RuntimeWarning, stacklevel=2)
    if order_weight and order > 1:
        _warn_on_unmatched_orders(prepared, (a, b), order, reach)
    return a, b, loss / len(prepared)


def _warn_on_unmatched_orders(samples, tableau, order, reach, lost=1e-10):
    """Warn about orders the stage count could match on any ODE but the fit does not match."""
    after = order_residuals(samples, *tableau, order)
    dropped = [k for k in range(1, min(order - 1, reach) + 1) if after[k - 1] > lost]
    if dropped:
        stages = len(tableau[1])
        warnings.warn(
            f"the fitted tableau does not match derivative order(s) {dropped} on the training tasks, "
            f"although {stages} explicit stages can match order {reach} on any ODE; it can be less "
            f"accurate than a classical tableau with the same stages, especially at small steps. "
            f"Use keep_order to hold the lower orders exactly, or lower `order`, and compare held-out "
            f"rollouts with a classical tableau of the same stage count.", RuntimeWarning, stacklevel=3)
