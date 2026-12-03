# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Small dense PCA for already-centered training samples, Eqs. (17)–(18)."""
from math import atan2, cos, sin, sqrt
from fit import dot


def whitening(samples, count):
    """Use empirical second moments with divisor N. Return P and its pseudoinverse."""
    if not samples or not 1 <= count <= len(samples[0]):
        raise ValueError("invalid closure dimension")
    columns = list(zip(*samples, strict=True))
    n = len(columns)
    cov = [[dot(a, b)/len(samples) for b in columns] for a in columns]
    vec = [[float(i == j) for j in range(n)] for i in range(n)]
    scale = max(cov[i][i] for i in range(n))
    if n > 1:
        for _ in range(50*n*n):
            p, q = max(((i,j) for j in range(n) for i in range(j)), key=lambda ij: abs(cov[ij[0]][ij[1]]))
            if abs(cov[p][q]) <= 1e-14*scale:
                break
            a, b, d = cov[p][p], cov[p][q], cov[q][q]
            angle = atan2(2*b, d-a)/2
            c, s = cos(angle), sin(angle)
            for k in range(n):
                if k != p and k != q:
                    u, v = cov[k][p], cov[k][q]
                    cov[k][p] = cov[p][k] = c*u-s*v
                    cov[k][q] = cov[q][k] = s*u+c*v
                u, v = vec[k][p], vec[k][q]
                vec[k][p], vec[k][q] = c*u-s*v, s*u+c*v
            cov[p][p], cov[q][q] = c*c*a-2*s*c*b+s*s*d, s*s*a+2*s*c*b+c*c*d
            cov[p][q] = cov[q][p] = 0.
        else:
            raise ArithmeticError("PCA diagonalization failed to converge")
    order = sorted(range(n), key=lambda i: cov[i][i], reverse=True)[:count]
    if any(cov[i][i] <= 1e-12*scale for i in order):
        raise ValueError("requested a null or numerically singular PCA direction")
    roots = [sqrt(cov[i][i]) for i in order]
    # Orient each retained eigenvector by its largest-magnitude component.
    directions = []
    for i in order:
        axis = [row[i] for row in vec]
        pivot = max(axis, key=abs)
        directions.append([-v for v in axis] if pivot < 0 else axis)
    projection = [[v/r for v in axis] for axis, r in zip(directions, roots)]
    inverse = [[v*r for v, r in zip(row, roots)] for row in zip(*directions)]
    return projection, inverse
