# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check the scaled variational derivative and signed conservative transport independently."""
from math import cos, pi, sin


def check_properties(port):
    u = [.21,-.45,.72,.33,-.61]
    v = [.6,-.3,.9,.1,-.4]
    args = (2.4,.3,.02,.4,.7)
    h = 1e-6
    plus = port.energy_force([x+h*a for x,a in zip(u,v)],*args)[0]
    minus = port.energy_force([x-h*a for x,a in zip(u,v)],*args)[0]
    _,mu = port.energy_force(u,*args)
    if abs((plus-minus)/(2*h)-args[0]*sum(a*b for a,b in zip(v,mu))/len(u)) > 5e-8:
        return ["variational derivative in the physical L2 metric"]
    wave = [.25+cos(2*pi*j/6)+.35*(-1)**j for j in range(6)]
    drift = port.transport(wave,[0.]*4,[.8,.75,0.,.4])
    if max(abs(a-.75*sin(2*pi*j/6)) for j,a in enumerate(drift)) > 1e-10:
        return ["positive-frequency phase or self-conjugate mode"]
    return []
