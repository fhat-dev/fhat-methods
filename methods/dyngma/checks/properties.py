# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Independently check correlated Brownian motion's mean and covariance."""

from math import fsum


def check_properties(port):
    start, bias, lag = [.7, -.6], [.13, -.34], .9
    noise = [[.5, .2], [-.37, .64]]
    zero = [[0., 0.], [0., 0.]]
    mix = port.affine_mixture(start, lag, 3, 2, zero, bias, noise, zero)
    if len(mix) != 25 or abs(fsum(w for w, _, _ in mix)-1) > 1e-12:
        return ["cubature component count or mass after three stages"]
    mean = [fsum(w*x[i] for w, x, _ in mix) for i in range(2)]
    if any(abs(m-x-lag*b) > 1e-12 for m, x, b in zip(mean, start, bias)):
        return ["Brownian mean with constant drift"]
    for i in range(2):
        for j in range(2):
            mixture_cov = fsum(w*(c[i][j]+(x[i]-mean[i])*(x[j]-mean[j])) for w, x, c in mix)
            exact_cov = lag*fsum(a*b for a, b in zip(noise[i], noise[j]))
            if abs(mixture_cov-exact_cov) > 1e-12:
                return ["Brownian covariance with correlated noise"]
    return []
