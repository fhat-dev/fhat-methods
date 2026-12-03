# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Tiny trainable spectral factorization fitted to independent analytic wave trajectories."""
from math import cos, exp, pi, sqrt
from random import Random
from fit import minimize
from spectral import step, window_loss


LENGTH = 2*pi
DT = 0.012


def series(seed, count, n=9, frames=5):
    """Exact continuous-time modal solutions with random starting phases and amplitudes."""
    rng = Random(seed)
    paths = []
    for _ in range(count):
        amplitudes = [rng.uniform(.3,1.) for _ in range(4)]
        phases = [rng.uniform(-pi,pi) for _ in range(4)]
        states = []
        for frame in range(frames):
            t = frame*DT
            states.append([sum(amp*exp(-.45*(1+.12*k*k)*t) *
                               cos(k*LENGTH*j/n + phase - .7*k*(1+.12*k*k)*t/(1+k*k))
                               for k,(amp,phase) in enumerate(zip(amplitudes,phases)))
                           for j in range(n)])
        paths.append(states)
    return paths


def predictor(parameters, n):
    mobility, beta = exp(parameters[0]), exp(parameters[1])
    skew = parameters[2]
    real = [sqrt(mobility)]*(n//2+1)
    imag = [skew*k/(1+k*k) for k in range(n//2+1)]
    def advance(u):
        return step(u,DT,LENGTH,1.,beta,lambda _: (0.,0.),
                    lambda c,l: (0.,[0j]*len(c)),lambda _: (real,imag))
    return advance


def train(paths):
    def objective(parameters):
        predict = predictor(parameters,len(paths[0][0]))
        # Constant scaling keeps finite difference gradients well resolved.
        return sum(window_loss(states,2,predict) for states in paths)/(DT*DT*len(paths))
    return minimize(objective,[-.3,-1.5,.3],steps=50,tol=2e-7)
