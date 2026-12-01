# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Fixed-step integration of H(q, p) = sum(p_i**2 / (2*m_i)) + V(q).

yoshida4 v0.2.0, Forest & Ruth (1990), Yoshida (1990)

Use canonical momenta p_i = m_i*v_i and a position-only force F(q) = -grad V(q).
"""

from collections.abc import Callable, Sequence
from math import isfinite

Vector = tuple[float, ...]
Force = Callable[[Vector], Sequence[float]]

CUBE_ROOT_TWO = 2.0 ** (1.0 / 3.0)
W1 = 1.0 / (2.0 - CUBE_ROOT_TWO)
W0 = -CUBE_ROOT_TWO * W1
END = W1 / 2
INNER = (W0 + W1) / 2


def kick(p, f, dt):
    return tuple(pi + dt * fi for pi, fi in zip(p, f, strict=True))


def drift(q, p, dt, mass):
    return tuple(qi + dt * pi / mi for qi, pi, mi in zip(q, p, mass, strict=True))


def kdk_step(q: Vector, p: Vector, f: Sequence[float], h: float, mass: Vector, force: Force):
    """One step with merged interior kicks. Pass F(q) in and receive F(q_new)."""
    p = kick(p, f, END * h)
    for drift_weight in (W1, W0):
        q = drift(q, p, drift_weight * h, mass)
        p = kick(p, force(q), INNER * h)
    q = drift(q, p, W1 * h, mass)
    f = tuple(force(q))
    return q, kick(p, f, END * h), f


def dkd_step(q: Vector, p: Vector, h: float, mass: Vector, force: Force):
    """One step with merged interior drifts and three force evaluations."""
    q = drift(q, p, END * h, mass)
    for kick_weight in (W1, W0):
        p = kick(p, force(q), kick_weight * h)
        q = drift(q, p, INNER * h, mass)
    p = kick(p, force(q), W1 * h)
    return drift(q, p, END * h, mass), p


def integrate(q0, p0, h: float, n_steps: int, mass, force: Force, *, scheme="kdk", every=1):
    """Return (step, q, p) at step 0, every steps, and at the final step.

    A negative h integrates backwards. For n_steps > 0, KDK evaluates F
    3*n_steps + 1 times, and DKD evaluates it 3*n_steps times.
    """
    if n_steps < 0 or every < 1:
        raise ValueError("need n_steps >= 0 and every >= 1")
    if not isfinite(h):
        raise ValueError("h must be finite")
    if scheme not in ("kdk", "dkd"):
        raise ValueError('scheme must be "kdk" or "dkd"')
    q, p, mass = tuple(q0), tuple(p0), tuple(mass)
    if not q or len(q) != len(p) or len(q) != len(mass):
        raise ValueError("q0, p0 and mass must have equal nonzero length")
    if any(not isfinite(m) or m <= 0 for m in mass):
        raise ValueError("masses must be finite and positive")

    out = [(0, q, p)]
    if n_steps == 0:
        return out
    f = tuple(force(q)) if scheme == "kdk" else None
    for n in range(1, n_steps + 1):
        if scheme == "kdk":
            q, p, f = kdk_step(q, p, f, h, mass, force)
        else:
            q, p = dkd_step(q, p, h, mass, force)
        if n % every == 0 or n == n_steps:
            out.append((n, q, p))
    return out
