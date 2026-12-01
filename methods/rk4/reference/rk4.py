# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Classical four-stage Runge–Kutta for y' = f(t,y).

rk4 v0.2.0, Kutta (1901), Hairer, Nørsett & Wanner (1993)
"""

from math import isfinite


def _shift(y, h, slope):
    return tuple(yi + h*ki for yi, ki in zip(y, slope, strict=True))


def step(fun, t, y, h):
    """Return the endpoint of one signed step with unscaled slopes."""
    y = tuple(y)
    if not y or not all(map(isfinite, (*y, t, h))):
        raise ValueError("need a nonempty finite state, time and step")
    if h == 0:
        return y
    middle = t + h/2
    k1 = tuple(fun(t, y))
    k2 = tuple(fun(middle, _shift(y, h/2, k1)))
    k3 = tuple(fun(middle, _shift(y, h/2, k2)))
    k4 = tuple(fun(t + h, _shift(y, h, k3)))
    result = tuple(yi + h*(a + 2*b + 2*c + d)/6
                   for yi, a, b, c, d in zip(y, k1, k2, k3, k4, strict=True))
    if not all(map(isfinite, result)):
        raise RuntimeError("nonfinite RK4 endpoint")
    return result


def integrate(fun, t0, y0, h, n_steps):
    """Yield (time, state) at the initial point and each fixed-grid endpoint."""
    if n_steps < 0:
        raise ValueError("n_steps must be nonnegative")
    y = tuple(y0)
    yield t0, y
    for n in range(n_steps):
        y = step(fun, t0 + n*h, y, h)
        yield t0 + (n + 1)*h, y
