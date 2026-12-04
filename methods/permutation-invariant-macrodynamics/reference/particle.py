# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Set encoding, smoothed density reconstruction and timed-pair likelihood."""

from math import exp, fsum, isfinite, log, pi, sqrt, tanh


def dot(a, b):
    return fsum(x*y for x, y in zip(a, b, strict=True))


def affine(rows, bias, x):
    return [dot(row, x)+b for row, b in zip(rows, bias, strict=True)]


def mean_features(points, particle_map):
    if not points:
        raise ValueError("a particle set needs at least one point")
    features = [particle_map(x) for x in points]
    return [fsum(column)/len(points) for column in zip(*features, strict=True)]


def encode(groups, point_weights, point_bias, set_weights, set_bias):
    """Apply shared maps per species in the supplied species order."""
    def features(point):
        return [tanh(v) for v in affine(point_weights, point_bias, point)]

    return [v for group in groups
            for v in affine(set_weights, set_bias, mean_features(group, features))]


def target_logpdf(points, query, epsilon):
    if not points or not query or epsilon <= 0:
        raise ValueError("need points, a query and positive smoothing standard deviation")
    exponents = [-fsum(((a-b)/epsilon)**2 for a, b in zip(query, x, strict=True))/2
                 for x in points]
    peak = max(exponents)
    return (peak+log(fsum(exp(v-peak) for v in exponents)/len(points))
            - len(query)*(log(2*pi)/2+log(epsilon)))


def reconstruction_gradient(points, queries, epsilon, weights):
    """Fixed scalar encoder and Gaussian decoder. Queries stay fixed under differentiation."""
    if not queries:
        raise ValueError("need fixed reconstruction queries")
    scale, bias, log_noise = weights
    pooled = fsum(x[0] for x in points)/len(points)
    center = scale*pooled+bias
    var = exp(2*log_noise)
    difference = [y[0]-center for y in queries]
    squared = fsum(v*v for v in difference)/len(queries)
    log_target = fsum(target_logpdf(points, y, epsilon) for y in queries)/len(queries)
    gradient_mean = -fsum(difference)/(len(queries)*var)
    loss = log_target+log(2*pi)/2+log_noise+squared/(2*var)
    return [loss, [pooled*gradient_mean, gradient_mean, 1-squared/var]]


def cholesky(matrix):
    n = len(matrix)
    factor = [[0.]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            entry = matrix[i][j]-dot(factor[i][:j], factor[j][:j])
            if i == j:
                if not isfinite(entry) or entry <= 0:
                    raise ValueError("need a positive definite matrix")
                factor[i][j] = sqrt(entry)
            else:
                factor[i][j] = entry/factor[j][j]
    return factor


def forward_solve(lower, vector):
    solved = []
    for i, x in enumerate(vector):
        solved.append((x-dot(lower[i][:i], solved))/lower[i][i])
    return solved


def transpose_solve(lower, vector):
    solved = [0.]*len(vector)
    for i in range(len(vector)-1, -1, -1):
        remainder = vector[i]-fsum(lower[j][i]*solved[j] for j in range(i+1, len(vector)))
        solved[i] = remainder/lower[i][i]
    return solved


def transition_nll(start, end, lag, drift, lower):
    """Return normalized endpoint NLL and derivative with respect to the drift."""
    if lag <= 0 or not start:
        raise ValueError("need a positive lag and an observed state")
    residual = [y-x-lag*g for x, y, g in zip(start, end, drift, strict=True)]
    white = forward_solve(lower, residual)
    nll = len(start)*log(2*pi*lag)/2+fsum(log(row[i]) for i, row in enumerate(lower))
    nll += dot(white, white)/(2*lag)
    return [nll, [-v for v in transpose_solve(lower, white)]]


def mmd_squared(predicted, observed, sigmas):
    """Biased, multiscale squared MMD for ensembles at one time."""
    if not predicted or not observed or not sigmas or min(sigmas) <= 0:
        raise ValueError("need two ensembles and positive kernel scales")

    def kernel_mean(a, b, scale):
        return fsum(exp(-fsum((x-y)**2 for x, y in zip(u, v, strict=True))/scale)
                    for u in a for v in b)/(len(a)*len(b))

    return fsum(kernel_mean(predicted, predicted, 2*s*s)
                + kernel_mean(observed, observed, 2*s*s)
                - 2*kernel_mean(predicted, observed, 2*s*s) for s in sigmas)/len(sigmas)
