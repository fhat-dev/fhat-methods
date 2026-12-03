# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Train a small UIDD on vector transitions with known conditional moments."""
from math import exp, sqrt
from random import Random
from fit import minimize
from uidd import decompose, pair_loss


def model(parameters):
    s1, s2, m1, m2 = (exp(v) for v in parameters[:4])
    band = parameters[4]
    sigma = [[sqrt(2*m1), 0.], [0., sqrt(2*m2)]]
    def dynamics(x):
        gradient = [s1*x[0], s2*x[1]]
        return decompose(gradient,sigma,[band],[0.,0.],[0.,0.]), sigma
    return dynamics


def samples(seed, count):
    """Four paired innovations integrate the Gaussian one-step loss exactly at each start."""
    rng = Random(seed)
    pairs = []
    for index in range(count):
        x, y = rng.uniform(-2,2), rng.uniform(-1.5,1.5)
        dt = (0.04,0.08)[index%2]
        for a,b in ((sqrt(2),0),(-sqrt(2),0),(0,sqrt(2)),(0,-sqrt(2))):
            # Planted precision diag(1.5,2.5), mobility diag(0.35,0.60), upper band 0.4.
            next_x = x + dt*(-0.525*x-y) + sqrt(0.70*dt)*a
            next_y = y + dt*(0.60*x-1.50*y) + sqrt(1.20*dt)*b
            pairs.append(([x,y],[next_x,next_y],dt))
    return pairs


def train(pairs):
    return minimize(lambda p: pair_loss(pairs,model(p)), [0.,0.,-0.6,-0.1,0.05],
                    steps=65, tol=1e-8)
