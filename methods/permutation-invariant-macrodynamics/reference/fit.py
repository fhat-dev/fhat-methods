# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Two-stage CPU fit for small unlabelled one-dimensional point clouds."""

from math import exp, fsum, log, sqrt
from random import Random

from particle import affine, cholesky, dot, forward_solve, mean_features, transpose_solve

TRUE_MATRIX = [[-.6, .85], [-.25, -.7]]
TRUE_NOISE = [[.22, 0.], [.095, .28]]


def cloud(q, center, count):
    """Use the logarithm of the standard deviation as the observable."""
    grid = [j-(count-1)/2 for j in range(count)]
    width = sqrt(dot(grid, grid)/count)
    return [[center+exp(q)*v/width] for v in grid]


def feature(points):
    return mean_features(points, lambda p: [2*p[0]])[0]


def moments(points):
    positions = [p[0] for p in points]
    center = fsum(positions)/len(positions)
    variance = fsum((p-center)**2 for p in positions)/len(positions)
    return center, variance


def fit_encoder(frames, epsilon):
    """Minimize exact cross-entropy with a Gaussian of mean a*mean(2x) and shared variance."""
    features = [feature(x) for x in frames]
    stats = [moments(x) for x in frames]
    scale = dot(features, [m for m, _ in stats])/dot(features, features)
    decoder_sd = sqrt(fsum((m-scale*f)**2+v+epsilon**2
                           for (m, v), f in zip(stats, features, strict=True))/len(frames))
    return scale, decoder_sd


def state(points, scale):
    _, variance = moments(points)
    return [log(variance)/2, scale*feature(points)]


def fit_affine(pairs):
    """Endpoint likelihood fit with a constant full covariance and a state-affine drift."""
    d = len(pairs[0][0])
    data = [([1., *x], [b-a for a,b in zip(x,y,strict=True)], lag) for x,y,lag in pairs]
    gram = [[fsum(lag*h[i]*h[j] for h,_,lag in data) for j in range(d+1)] for i in range(d+1)]
    factor = cholesky(gram)
    coefficients = []
    for output in range(d):
        rhs = [fsum(h[i]*delta[output] for h,delta,_ in data) for i in range(d+1)]
        coefficients.append(transpose_solve(factor, forward_solve(factor, rhs)))
    white_time = [[(delta[i]-lag*dot(row,h))/sqrt(lag) for i,row in enumerate(coefficients)]
                  for h,delta,lag in data]
    covariance = [[fsum(r[i]*r[j] for r in white_time)/len(data)
                   for j in range(d)] for i in range(d)]
    return coefficients, cholesky(covariance)


def advance(x, drift, noise, lag, innovation):
    return [v+lag*f+sqrt(lag)*dot(row, innovation)
            for v,f,row in zip(x,drift,noise,strict=True)]


def training_pairs():
    rng = Random(41)
    samples = []
    for i in range(14):
        x = [rng.uniform(-.65,.65), rng.uniform(-.7,.7)]
        lag = [.08,.13,.20][i%3]
        count = [4,6][i%2]
        start = cloud(*x, count)
        drift = affine(TRUE_MATRIX, [0.,0.], x)
        # The four innovations have exactly zero mean and identity covariance.
        root = sqrt(2.)
        for innovation in ([root,0.],[-root,0.],[0.,root],[0.,-root]):
            end = cloud(*advance(x, drift, TRUE_NOISE, lag, innovation), count)
            rng.shuffle(end)
            samples.append((start,end,lag))
    return samples


def train():
    data = training_pairs()
    scale, decoder_sd = fit_encoder([x for x,_,_ in data], epsilon=.12)
    pairs = [(state(x,scale),state(y,scale),lag) for x,y,lag in data]
    coefficients, noise = fit_affine(pairs)
    return scale, decoder_sd, coefficients, noise


def forecast(points, scale, coefficients, noise, lags, rng):
    """Encode one initial frame and advance the fitted state without particle inputs."""
    x = state(points, scale)
    observable = []
    for lag in lags:
        drift = [dot(row,[1.,*x]) for row in coefficients]
        x = advance(x, drift, noise, lag, [rng.gauss(0.,1.) for _ in x])
        observable.append([x[0]])
    return observable
