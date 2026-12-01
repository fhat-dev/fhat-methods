# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check symplecticity, long-time invariants, reversibility and force reuse."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reference"))
from yoshida4 import integrate  # noqa: E402


def quartic_force(q):
    x, y = q
    coupled = (x - y) ** 3
    return (-x - coupled, -2 * y + coupled)


def canonical_form(u, v):
    return sum(u[i] * v[i + 2] - u[i + 2] * v[i] for i in range(2))


def check_symplecticity(scheme):
    state, mass = (0.7, -0.2, 0.35, 0.6), (2.0, 0.5)

    def step(z):
        _, q, p = integrate(z[:2], z[2:], 0.2, 1, mass, quartic_force, scheme=scheme)[-1]
        return q + p

    # Test J^T Omega J on four canonical basis vectors, using a central derivative.
    basis = [tuple(float(i == j) for i in range(4)) for j in range(4)]
    eps = 1e-5
    columns = []
    for direction in basis:
        plus = step(tuple(zi + eps * di for zi, di in zip(state, direction, strict=True)))
        minus = step(tuple(zi - eps * di for zi, di in zip(state, direction, strict=True)))
        columns.append(tuple((a - b) / (2 * eps) for a, b in zip(plus, minus, strict=True)))
    residual = max(
        abs(canonical_form(columns[i], columns[j]) - canonical_form(basis[i], basis[j]))
        for i in range(4) for j in range(4)
    )
    assert residual < 1e-8, (scheme, residual)
    print(f"PASS {scheme}: canonical two-form residual {residual:.1e} on a coupled quartic system")


def check_kepler_invariants(scheme):
    def force(q):
        r3 = math.hypot(*q) ** 3
        return tuple(-qi / r3 for qi in q)

    q, p = (0.5, 0.0), (0.0, math.sqrt(3))
    initial_energy = -0.5
    initial_momentum = q[0] * p[1]
    steps = 160
    momentum_error = 0.0
    peaks = []
    for _ in range(1000):
        orbit = integrate(q, p, math.tau / steps, steps, (1.0, 1.0), force, scheme=scheme)
        energy_peak = 0.0
        for _, q, p in orbit[1:]:
            energy = (p[0] ** 2 + p[1] ** 2) / 2 - 1 / math.hypot(*q)
            angular_momentum = q[0] * p[1] - q[1] * p[0]
            energy_peak = max(energy_peak, abs(energy - initial_energy))
            momentum_error = max(momentum_error, abs(angular_momentum - initial_momentum))
        peaks.append(energy_peak)
    first, last = max(peaks[:100]), max(peaks[-100:])
    assert max(peaks) < 3e-4 and last < 1.1 * first, (scheme, first, last, max(peaks))
    assert momentum_error < 1e-11, (scheme, momentum_error)
    print(f"PASS {scheme}: first/last 100-orbit energy peaks {first:.2e}, {last:.2e}")
    print(f"PASS {scheme}: angular momentum error over 1,000 orbits {momentum_error:.1e}")


def check_reversibility_and_cost(scheme):
    calls = 0

    def counted_force(q):
        nonlocal calls
        calls += 1
        return quartic_force(q)

    q0, p0, mass = (0.7, -0.2), (0.35, 0.6), (2.0, 0.5)
    n, h = 137, 0.04
    sampled = integrate(q0, p0, h, n, mass, counted_force, scheme=scheme, every=10)
    expected_calls = 3 * n + (scheme == "kdk")
    assert calls == expected_calls, (scheme, calls)
    assert [step for step, _, _ in sampled] == [*range(0, n, 10), n]
    full = integrate(q0, p0, h, n, mass, quartic_force, scheme=scheme)
    assert all(entry == full[entry[0]] for entry in sampled)

    _, q, p = sampled[-1]
    _, q_back, p_back = integrate(q, p, -h, n, mass, quartic_force, scheme=scheme, every=n)[-1]
    gap = math.dist(q_back + p_back, q0 + p0)
    assert gap < 1e-12, (scheme, gap)
    print(f"PASS {scheme}: reversal gap {gap:.1e}, {calls} force calls for {n} steps, output stride leaves states identical")


if __name__ == "__main__":
    for scheme in ("kdk", "dkd"):
        check_symplecticity(scheme)
        check_kepler_invariants(scheme)
        check_reversibility_and_cost(scheme)
