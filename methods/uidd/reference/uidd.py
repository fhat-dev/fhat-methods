# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Unit-temperature UIDD on a vector state. Columns of sigma multiply independent Brownian motions."""
from math import fsum, log, pi, sqrt, tanh
from fit import dot


def mobility(sigma):
    return [[0.5*dot(a,b) for b in sigma] for a in sigma]


def band_matrix(bands):
    n = len(bands)+1
    w = [[0.0]*n for _ in range(n)]
    for i,b in enumerate(bands):
        w[i][i+1], w[i+1][i] = b, -b
    return w


def decompose(grad_v, sigma, bands, div_m, div_w):
    """Return [reversible, irreversible, total] in the forward-time convention."""
    m, w = mobility(sigma), band_matrix(bands)
    rev = [div-dot(row,grad_v) for row,div in zip(m,div_m,strict=True)]
    irr = [div-dot(row,grad_v) for row,div in zip(w,div_w,strict=True)]
    return [rev, irr, [a+b for a,b in zip(rev,irr,strict=True)]]


def evaluate(x, potential, diffusion, band_values, step=1e-5):
    """Compute spatial derivatives of all three functions with centered differences."""
    if not x or step <= 0:
        raise ValueError("need a state and positive difference scale")
    n = len(x)
    gradient, div_m, div_w = [], [0.0]*n, [0.0]*n
    for j in range(n):
        h = step*max(1.,abs(x[j]))
        plus, minus = x.copy(), x.copy()
        plus[j] += h
        minus[j] -= h
        gradient.append((potential(plus)-potential(minus))/(2*h))
        mp, mm = mobility(diffusion(plus)), mobility(diffusion(minus))
        wp, wm = band_matrix(band_values(plus)), band_matrix(band_values(minus))
        for i in range(n):
            div_m[i] += (mp[i][j]-mm[i][j])/(2*h)
            div_w[i] += (wp[i][j]-wm[i][j])/(2*h)
    sigma = diffusion(x)
    return decompose(gradient,sigma,band_values(x),div_m,div_w), sigma


def variable_drift(state):
    """Evaluate the fixed two-dimensional spatial-derivative port case."""
    def potential(x):
        q, p = x
        return (1.2*q*q + .7*p*p)/2 + .25*q*p

    def diffusion(x):
        q, p = x
        return [[1+.2*q, 0.], [.3+.1*p, .8+.15*q]]

    def bands(x):
        q, p = x
        return [.4+.2*q-.3*p]

    parts, _ = evaluate(state, potential, diffusion, bands)
    return parts


def whiten(matrix, vector):
    """Solve the lower Cholesky system and return the whitened vector and log determinant."""
    n = len(vector)
    if len(matrix) != n or any(len(row) != n for row in matrix):
        raise ValueError("covariance shape does not match state")
    lower = [[0.0]*n for _ in range(n)]
    result, log_det = [], 0.
    for i in range(n):
        for j in range(i+1):
            entry = matrix[i][j]-dot(lower[i][:j],lower[j][:j])
            if i == j:
                if entry <= 0:
                    raise ValueError("positive definite mobility required")
                lower[i][j] = sqrt(entry)
            else:
                lower[i][j] = entry/lower[j][j]
        result.append((vector[i]-dot(lower[i][:i],result))/lower[i][i])
        log_det += 2*log(lower[i][i])
    return result, log_det


def local_epr(irreversible, sigma):
    solved, _ = whiten(mobility(sigma),irreversible)
    return dot(solved,solved)


def stationary_epr(states, dynamics):
    """Estimate the global EPR from equally weighted samples of the stationary law."""
    if not states:
        raise ValueError("need stationary samples")
    rates = []
    for x in states:
        parts,sigma = dynamics(x)
        rates.append(local_epr(parts[1],sigma))
    return fsum(rates)/len(rates)


def transition(start, end, dt, total, sigma):
    if dt <= 0 or not start:
        raise ValueError("positive time lag and nonempty state required")
    residual = [b-a-dt*f for a,b,f in zip(start,end,total,strict=True)]
    white, log_det_m = whiten(mobility(sigma), residual)
    return (len(start)*log(4*pi*dt) + log_det_m + dot(white,white)/(2*dt))/2


def pair_loss(pairs, dynamics):
    """dynamics(x) returns ([reversible, irreversible, total], sigma)."""
    if not pairs:
        raise ValueError("no independent transitions")
    values = []
    for x,y,dt in pairs:
        parts, sigma = dynamics(x)
        values.append(transition(x,y,dt,parts[2],sigma))
    return fsum(values)/len(values)


def diffusion_loss_gradient(pairs, weights):
    """Fixed scalar UIDD model with a trainable state-dependent noise factor."""
    stiffness, noise = weights

    def dynamics(x):
        q = x[0]
        t = tanh(q)
        amplitude = noise*(1+.2*t)
        div_m = amplitude*noise*.2*(1-t*t)
        sigma = [[amplitude]]
        return decompose([stiffness*q], sigma, [], [div_m], [0.]), sigma

    loss = pair_loss(pairs, dynamics)
    derivatives = []
    for x, y, lag in pairs:
        parts, sigma = dynamics(x)
        force = parts[2][0]
        variance_rate = sigma[0][0]**2
        residual = y[0]-x[0]-lag*force
        d_force = -residual/variance_rate
        d_stiffness = d_force*(-.5*variance_rate*x[0])
        d_noise = d_force*2*force/noise + (1-residual**2/(lag*variance_rate))/noise
        derivatives.append([d_stiffness, d_noise])
    return [loss, [fsum(column)/len(pairs) for column in zip(*derivatives)]]
