# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Dense CPU reference for DynGMA Algorithm 1 with point observations."""

from math import exp, fsum, isfinite, log, pi, sqrt


def dot(a, b):
    return fsum(x*y for x, y in zip(a, b, strict=True))


def transpose(matrix):
    return list(zip(*matrix, strict=True))


def multiply(a, b):
    columns = transpose(b)
    return [[dot(row, col) for col in columns] for row in a]


def gram(factor):
    return [[dot(a, b) for b in factor] for a in factor]


def cholesky(covariance):
    n = len(covariance)
    factor = [[0.]*n for _ in range(n)]
    for i, row in enumerate(covariance):
        for j in range(i+1):
            remainder = row[j]-dot(factor[i][:j], factor[j][:j])
            if i == j:
                if not isfinite(remainder) or remainder <= 0:
                    raise ValueError("transition covariance must be positive definite")
                factor[i][j] = sqrt(remainder)
            else:
                factor[i][j] = remainder/factor[j][j]
    return factor


def gaussian_step(start, duration, substeps, drift, jacobian, diffusion):
    """Advance a conditional mean and covariance from a point using Eq. (14)."""
    if not start or duration <= 0 or substeps < 1:
        raise ValueError("need a nonempty state, positive duration and at least one substep")
    d = len(start)
    dt = duration/substeps
    mean = list(start)
    covariance = [[0.]*d for _ in range(d)]
    for _ in range(substeps):
        middle = [x+dt*v/2 for x, v in zip(mean, drift(mean), strict=True)]
        mean = [x+dt*v for x, v in zip(mean, drift(middle), strict=True)]
        jac = jacobian(middle)
        a = [[float(i == j)+dt*jac[i][j] for j in range(d)] for i in range(d)]
        b = [[float(i == j)+dt*jac[i][j]/2 for j in range(d)] for i in range(d)]
        transported = multiply(multiply(a, covariance), transpose(a))
        noise = gram(multiply(b, diffusion(middle)))
        covariance = [[transported[i][j]+dt*noise[i][j] for j in range(d)] for i in range(d)]
    return [mean, covariance]


def cubature(mean, lower):
    """Center, then positive and negative axes of the symmetric cubature rule."""
    d = len(mean)
    center_weight = 1/(d+1)
    yield center_weight, mean
    for sign in (1, -1):
        radius = sign*sqrt(d+1)
        for column in transpose(lower):
            yield center_weight/2, [m+radius*v for m, v in zip(mean, column, strict=True)]


def transition(start, lag, steps, substeps, drift, jacobian, diffusion):
    """Return [weight, mean, covariance] for the conditional Gaussian mixture."""
    if steps < 1:
        raise ValueError("need at least one mixture stage")
    h = lag/steps
    kernel = (h, substeps, drift, jacobian, diffusion)
    # All cubature points of the initial point mass coincide.
    components = [[1., *gaussian_step(start, *kernel)]]
    for _ in range(1, steps):
        next_components = []
        for weight, mean, covariance in components:
            lower = cholesky(covariance)
            for node_weight, node in cubature(mean, lower):
                next_components.append([weight*node_weight, *gaussian_step(node, *kernel)])
        components = next_components
    return components


def mixture_density(components):
    """Factorize covariances once and return a log-density function of the endpoint."""
    terms = []
    for weight, mean, covariance in components:
        lower = cholesky(covariance)
        normalizer = log(weight)-len(mean)*log(2*pi)/2
        normalizer -= fsum(log(row[i]) for i, row in enumerate(lower))
        terms.append((mean, lower, normalizer))

    def log_density(end):
        values = []
        for mean, lower, normalizer in terms:
            white = []
            for i, (obs, location) in enumerate(zip(end, mean, strict=True)):
                white.append((obs-location-dot(lower[i][:i], white))/lower[i][i])
            values.append(normalizer-dot(white, white)/2)
        peak = max(values)
        if peak == float("-inf"):
            return peak
        return peak+log(fsum(exp(value-peak) for value in values))

    return log_density
