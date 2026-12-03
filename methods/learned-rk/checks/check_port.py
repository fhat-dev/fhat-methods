# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Run the fixed fixtures and integration properties on a user's port_adapter.py."""

import json
import math
import sys
from copy import deepcopy
from pathlib import Path

CASES = Path(__file__).with_name("cases.json")


def affine(y):
    x, z = y
    return (2 * x - z + 1, x + 3 * z - 2)


def nonlinear(y):
    x, z = y
    return (-x**2 + z, x * z - 2 * z)


def square(y):
    return (-0.4 * y[0] ** 2,)


def decay(y):
    return (-0.5 * y[0],)


def decay_quadratic_low(y):
    return (-0.5 * y[0] - 0.15 * y[0] ** 2,)


def decay_quadratic_high(y):
    return (-0.5 * y[0] - 0.4 * y[0] ** 2,)


def duffing(stiffness):
    return lambda y: (y[1], -y[0] - stiffness * y[0] ** 3)


DUFFING_STIFFNESS = {"duffing-0.5": 0.5, "duffing-1": 1.0, "duffing-2": 2.0}
RHS = {"affine": affine, "nonlinear": nonlinear, "square": square, "decay": decay,
       "decay-quadratic-low": decay_quadratic_low, "decay-quadratic-high": decay_quadratic_high,
       **{name: duffing(k) for name, k in DUFFING_STIFFNESS.items()}}
OPERATIONS = ("step", "objective", "rk_derivatives", "flow_derivatives", "train", "order_conditions")


def classical_conditions(a, b, order):
    """The checker's own order-2..4 conditions, written as the rooted-tree sums."""
    s = len(b)
    A = [[a[i][j] if j < i else 0.0 for j in range(s)] for i in range(s)]
    c = [sum(row) for row in A]
    Ac = [sum(A[i][j] * c[j] for j in range(s)) for i in range(s)]
    tree = {
        2: [(sum(b[i] * c[i] for i in range(s)), 1 / 2)],
        3: [(sum(b[i] * c[i] ** 2 for i in range(s)), 1 / 3), (sum(b[i] * Ac[i] for i in range(s)), 1 / 6)],
        4: [(sum(b[i] * c[i] ** 3 for i in range(s)), 1 / 4),
            (sum(b[i] * c[i] * Ac[i] for i in range(s)), 1 / 8),
            (sum(b[i] * A[i][j] * c[j] ** 2 for i in range(s) for j in range(s)), 1 / 12),
            (sum(b[i] * A[i][j] * Ac[j] for i in range(s) for j in range(s)), 1 / 24)],
    }
    return [value - exact for q in range(2, order + 1) for value, exact in tree[q]]


def evaluate_case(case, ports):
    operation = case["operation"]
    port = ports[operation]
    if operation == "objective":
        return port(case["samples"], case["fit_weight"], case["order_weight"])
    if operation == "order_conditions":
        return port(case["a"], case["b"], case["order"])
    if operation == "train":
        samples = [dict(sample, rhs=RHS[sample["rhs"]]) for sample in case["samples"]]
        options = {"keep_order": case["keep_order"]} if "keep_order" in case else {}
        return port(samples, case["a0"], case["logits0"], case["order"], case["fit_weight"],
                    case["order_weight"], case["max_iters"], **options)
    rhs, state = RHS[case["rhs"]], case["state"]
    if operation == "step":
        return port(rhs, state, case["h"], case["a"], case["b"])
    if operation == "rk_derivatives":
        return port(rhs, state, case["a"], case["b"], case["order"])
    return port(rhs, state, case["order"])


def close(actual, expected, tol):
    if isinstance(expected, (tuple, list)):
        actual = tuple(actual)
        return len(actual) == len(expected) and all(close(x, y, tol) for x, y in zip(actual, expected))
    return math.isclose(actual, expected, rel_tol=0.0, abs_tol=tol)


def rhs_coefficient(problem, series):
    """Coefficient of h**n in the fixture RHS evaluated on the state series."""
    n = len(series) - 1
    if n == 0:
        return RHS[problem](series[0])

    def product(i, j):
        return sum(series[k][i] * series[n - k][j] for k in range(n + 1))

    x = series[n][0]
    if problem == "decay":
        return (-0.5 * x,)
    if problem == "square":
        return (-0.4 * product(0, 0),)
    if problem in ("decay-quadratic-low", "decay-quadratic-high"):
        rate = 0.15 if problem == "decay-quadratic-low" else 0.4
        return (-0.5 * x - rate * product(0, 0),)
    z = series[n][1]
    if problem == "affine":
        return (2 * x - z, x + 3 * z)  # constant forcing enters only at degree zero
    if problem == "nonlinear":
        return (-product(0, 0) + z, product(0, 1) - 2 * z)
    cubic = sum(series[i][0] * series[j][0] * series[n - i - j][0]
                for i in range(n + 1) for j in range(n - i + 1))
    return z, -x - DUFFING_STIFFNESS[problem] * cubic


def weighted_slope(weights, slopes, dimension):
    return tuple(sum(w * slopes[j][i] for j, w in enumerate(weights)) for i in range(dimension))


def squared_distance(left, right):
    return math.fsum((x - y) ** 2 for x, y in zip(left, right, strict=True))


def finite_step_loss(sample, a, b):
    state, h = sample["state"], sample["h"]
    slopes = []

    def advance(weights):
        increment = weighted_slope(weights, slopes, len(state))
        return tuple(x + h * dx for x, dx in zip(state, increment, strict=True))

    for row in a:
        slopes.append(RHS[sample["rhs"]](advance(row)))
    return squared_distance(advance(b), sample["target"]) / squared_distance(sample["baseline"], sample["target"])


def taylor_loss(sample, a, b, order):
    state, problem = sample["state"], sample["rhs"]
    exact = [state]
    stages = [[state] for _ in a]
    errors = []
    for k in range(1, order + 1):
        # y' = f(y) gives k * y[k] = f(y)[k-1] for the exact flow.
        exact.append(tuple(value / k for value in rhs_coefficient(problem, exact)))
        # Each RK stage and the output use h times a weighted sum of slopes.
        slopes = [rhs_coefficient(problem, stage) for stage in stages]
        for stage, row in zip(stages, a, strict=True):
            stage.append(weighted_slope(row, slopes, len(state)))
        predicted = weighted_slope(b, slopes, len(state))
        errors.append(math.factorial(k) ** 2 * squared_distance(predicted, exact[k]))
    return math.fsum(errors)


def tableau_loss(case, a, b):
    """Measure the returned tableau on the original samples using each active loss term."""
    errors = []
    for sample in case["samples"]:
        if case["fit_weight"]:
            errors.append(case["fit_weight"] * finite_step_loss(sample, a, b))
        if case["order_weight"]:
            errors.append(case["order_weight"] * taylor_loss(sample, a, b, case["order"]))
    return math.fsum(errors) / len(case["samples"])


def passes_case(case, ports):
    try:
        actual = evaluate_case(deepcopy(case), ports)
        if case.get("compare") == "loss and order conditions":
            # Different tableaus can satisfy the same loss tolerance.
            a, b, reported = actual
            if (len(b) != len(case["logits0"]) or len(a) != len(b)
                    or any(len(row) != i for i, row in enumerate(a))
                    or not all(w > 0 for w in b) or not close(sum(b), 1.0, 1e-12)):
                return False
            held = all(abs(r) <= 1e-12 for r in classical_conditions(a, b, case["keep_order"]))
            measured = tableau_loss(case, a, b)
            optimum, tol = case["expected"][2], case["tol"]
            return (held and close(reported, measured, tol) and close(measured, optimum, tol)
                    and close(reported, optimum, tol))
        return close(actual, case["expected"], case["tol"])
    except Exception:  # a port that raises or returns a malformed result fails the case
        return False


def constant_rhs_check(step):
    calls = []

    def rhs(y):
        calls.append(tuple(y))
        return (2.0, -4.0)

    result = tuple(step(rhs, (1.0, 2.0), 0.25, ((), (2.0,)), (0.75, 0.25)))
    return result == (1.5, 1.0) and calls == [(1.0, 2.0), (2.0, 0.0)]


def square_order_check(step):
    errors = []
    for n_steps in (25, 50):
        state = (2.0,)
        h = 1.0 / n_steps
        for _ in range(n_steps):
            state = step(square, state, h, ((), (2.0,)), (0.75, 0.25))
        errors.append(abs(state[0] - 2.0 / 1.8))
    return errors[1] > 0 and 7.5 < errors[0] / errors[1] < 8.6


def run_checks(ports, out=print):
    data = json.loads(CASES.read_text())
    failures = 0
    for case in data["cases"]:
        passed = passes_case(case, ports)
        out(f"{'PASS' if passed else 'FAIL'} {case['name']}")
        failures += not passed
    for check, name in ((constant_rhs_check, "consistent constant-RHS step with two stages"),
                        (square_order_check, "third-order convergence on the square family")):
        passed = check(ports["step"])
        out(f"{'PASS' if passed else 'FAIL'} {name}")
        failures += not passed
    out(f"{len(data['cases']) + 2 - failures} passed, {failures} failed")
    return failures


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    adapter_path = Path.cwd() / "port_adapter.py"
    if not adapter_path.is_file():
        raise SystemExit("Create port_adapter.py in the working directory. "
                         "See checks/cases.json for the adapter signatures.")
    import port_adapter

    sys.exit(int(run_checks({name: getattr(port_adapter, name) for name in OPERATIONS}) != 0))
