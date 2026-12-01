# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Fixed-step implicit midpoint with an analytic Jacobian and dense Newton.

implicit-midpoint v0.2.0, Hairer, Lubich & Wanner (2006)
"""

from math import fsum, isfinite


def _linear_solve(matrix, rhs):
    """Gaussian elimination with partial pivoting for small dense systems."""
    n = len(rhs)
    rows = [list(row) + [b] for row, b in zip(matrix, rhs, strict=True)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(rows[row][col]))
        rows[col], rows[pivot] = rows[pivot], rows[col]
        diagonal = rows[col][col]
        if diagonal == 0 or not isfinite(diagonal):
            raise RuntimeError("singular or nonfinite Newton matrix")
        for row in rows[col + 1:]:
            factor = row[col] / diagonal
            for j in range(col + 1, n + 1):
                row[j] -= factor * rows[col][j]

    result = [0.0] * n
    for i in range(n - 1, -1, -1):
        result[i] = (rows[i][-1] - fsum(rows[i][j] * result[j] for j in range(i + 1, n))) / rows[i][i]
    return result


def _newton(fun, jac, t, y, coefficient, tol, max_iter):
    """Solve u = y + coefficient*f(t,u), starting at u = y."""
    u = y
    for attempt in range(max_iter + 1):
        slope = tuple(fun(t, u))
        residual = tuple(x - z - coefficient*f for x, z, f in zip(u, y, slope, strict=True))
        if not all(map(isfinite, residual)):
            raise RuntimeError("nonfinite Newton residual")
        if not any(residual):
            return u
        if attempt == max_iter:
            break
        jacobian = tuple(tuple(row) for row in jac(t, u))
        if len(jacobian) != len(y) or any(len(row) != len(y) for row in jacobian):
            raise ValueError("Jacobian must be square with one row per component")
        matrix = [[float(i == j) - coefficient*df for j, df in enumerate(row)]
                  for i, row in enumerate(jacobian)]
        delta = _linear_solve(matrix, residual)
        updated = tuple(x - dx for x, dx in zip(u, delta, strict=True))
        if not all(map(isfinite, updated)):
            raise RuntimeError("nonfinite Newton iterate")
        # Stiff systems can have a rounded residual even at an accurate root.
        scale = max(1.0, *map(abs, y), *map(abs, u), *map(abs, updated))
        if max(map(abs, delta)) <= tol * scale:
            return updated
        u = updated
    raise RuntimeError("Newton iteration failed to reach the correction tolerance")


def step(fun, jac, t, y, h, *, tol=1e-13, max_iter=20):
    """Advance one signed step. jac(t,y)[i][j] = df_i/dy_j."""
    y = tuple(y)
    if (not y or not all(map(isfinite, (*y, t, h, tol)))
            or tol <= 0 or max_iter < 0):
        raise ValueError("need finite data, tol > 0 and max_iter >= 0")
    if h == 0:
        return y
    midpoint = _newton(fun, jac, t + h/2, y, h/2, tol, max_iter)
    # Reconstruct from the stage value without amplifying its rounded residual.
    return tuple(u + (u - x) for x, u in zip(y, midpoint, strict=True))


def integrate(fun, jac, t0, y0, h, n_steps, *, tol=1e-13, max_iter=20):
    """Yield (time, state) on the fixed grid, including the initial state."""
    if n_steps < 0:
        raise ValueError("n_steps must be nonnegative")
    y = tuple(y0)
    yield t0, y
    for n in range(n_steps):
        y = step(fun, jac, t0 + n*h, y, h, tol=tol, max_iter=max_iter)
        yield t0 + (n + 1)*h, y
