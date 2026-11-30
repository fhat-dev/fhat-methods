"""Störmer–Verlet (leapfrog) for separable Hamiltonians H(q, p) = sum p_i^2 / (2 m_i) + V(q).

stormer-verlet v0.1.0, Hairer, Lubich & Wanner, Geometric Numerical Integration (2006)

Conventions
- `force(q)` returns F(q) = -grad V(q). It must depend on position only.
- States are (q, p) with canonical momentum p_i = m_i * v_i; `mass` holds one
  positive mass per coordinate (repeat an atom's mass for x, y and z).
- Vectors are tuples of floats so the file runs on the standard library alone.
  Port the arithmetic to NumPy, JAX or PyTorch unchanged.
"""

from typing import Callable, Sequence

Vector = tuple[float, ...]
Force = Callable[[Vector], Sequence[float]]


def kick(p: Vector, f: Sequence[float], dt: float) -> Vector:
    """Momentum update p <- p + dt * F."""
    return tuple(pi + dt * fi for pi, fi in zip(p, f, strict=True))


def drift(q: Vector, p: Vector, dt: float, mass: Vector) -> Vector:
    """Position update q <- q + dt * M^-1 p."""
    return tuple(qi + dt * pi / mi for qi, pi, mi in zip(q, p, mass, strict=True))


def kdk_step(q: Vector, p: Vector, f: Sequence[float], h: float, mass: Vector, force: Force):
    """One velocity-Verlet (kick-drift-kick) step.

    `f` is the force at `q`. Returns (q, p, f) at the new time; pass the returned
    force into the next step so each step costs one force evaluation.
    """
    p_half = kick(p, f, h / 2)
    q_new = drift(q, p_half, h, mass)
    f_new = tuple(force(q_new))
    return q_new, kick(p_half, f_new, h / 2), f_new


def dkd_step(q: Vector, p: Vector, h: float, mass: Vector, force: Force):
    """One position-Verlet (drift-kick-drift) step. One force evaluation."""
    q_half = drift(q, p, h / 2, mass)
    p_new = kick(p, force(q_half), h)
    return drift(q_half, p_new, h / 2, mass), p_new


def integrate(q0, p0, h: float, n_steps: int, mass, force: Force, *, scheme: str = "kdk", every: int = 1):
    """Advance n_steps fixed steps of size h (negative h integrates backwards).

    Returns a list of (step, q, p) at steps 0, every, 2*every, ..., n_steps.
    `every` must divide n_steps. Output never changes the trajectory.
    Force evaluations: n_steps + 1 for "kdk" (the initial force is computed once),
    n_steps for "dkd".
    """
    if n_steps < 0 or every < 1 or n_steps % every:
        raise ValueError("need n_steps >= 0 and every >= 1 dividing n_steps")
    if scheme not in ("kdk", "dkd"):
        raise ValueError('scheme must be "kdk" or "dkd"')
    q, p, mass = tuple(q0), tuple(p0), tuple(mass)
    if any(m <= 0 for m in mass):
        raise ValueError("masses must be positive")
    f = tuple(force(q)) if scheme == "kdk" else None
    out = [(0, q, p)]
    for n in range(1, n_steps + 1):
        if scheme == "kdk":
            q, p, f = kdk_step(q, p, f, h, mass, force)
        else:
            q, p = dkd_step(q, p, h, mass, force)
        if n % every == 0:
            out.append((n, q, p))
    return out


def kinetic_energy(p: Vector, mass: Vector) -> float:
    return sum(pi * pi / (2 * mi) for pi, mi in zip(p, mass, strict=True))
