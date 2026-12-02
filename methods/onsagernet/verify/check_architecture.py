# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check the published parameter counts and transfer the authors' lift normalization."""
from math import sqrt, tanh
from pathlib import Path
from random import Random
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"reference"))
from fit import dot
from onsager import affine, neural_field


def verify(n, width, forced, expected_count):
    rng = Random(7)
    count = 0
    def layer(inputs,outputs):
        nonlocal count
        count += outputs*(inputs+1)
        return ([[rng.uniform(-.4,.4) for _ in range(inputs)] for _ in range(outputs)],
                [rng.uniform(-.4,.4) for _ in range(outputs)])

    hidden,hb = layer(n,width)
    matrix,mb = layer(width,n*n)
    lift,lb = layer(width,n)
    skip,sb = layer(n,n)
    drive,db = layer(n,n) if forced else ([[0.]*n for _ in range(n)],[0.]*n)
    assert count == expected_count
    alpha, beta = (.01,.02) if forced else (0.,0.)
    x = [rng.uniform(-.7,.7) for _ in range(n)]

    # Archived PyTorch forward sums lift² and keeps a bias on each of the two linear maps.
    def original_energy(v):
        features = [tanh(a) for a in affine(hidden,hb,v)]
        z = [a+b for a,b in zip(affine(lift,lb,features),affine(skip,sb,v))]
        return dot(z,z)+beta*dot(v,v)

    model = dict(hidden=hidden, hidden_bias=hb, matrix=matrix, matrix_bias=mb,
                 lift=[[a*sqrt(2) for a in row] for row in lift],
                 lift_bias=[sqrt(2)*(a+b) for a,b in zip(lb,sb)],
                 skip=[[a*sqrt(2) for a in row] for row in skip],
                 drive=drive, drive_bias=db, alpha=alpha, beta=beta)
    energy,grad,velocity = neural_field(model,x)
    assert abs(energy-original_energy(x)) < 1e-12
    independent = []
    for j in range(n):
        plus,minus = x.copy(),x.copy()
        plus[j] += 1e-6
        minus[j] -= 1e-6
        independent.append((original_energy(plus)-original_energy(minus))/2e-6)
    assert max(abs(a-b) for a,b in zip(grad,independent)) < 1e-8
    raw = affine(matrix,mb,[tanh(a) for a in affine(hidden,hb,x)])
    lower = [[raw[i*n+j] if j <= i else 0. for j in range(n)] for i in range(n)]
    for i,force in enumerate(affine(drive,db,x)):
        vals = []
        for j in range(n):
            skew = raw[i*n+j] if j>i else (-raw[j*n+i] if j<i else 0.)
            vals.append(dot(lower[i],lower[j])+skew+alpha*(i==j))
        assert abs(velocity[i] - (force-dot(vals,independent))) < 1e-8
    print(f"state dimension {n}, hidden width {width}, trainable parameters {count}: energy and drift agree")


verify(2,12,False,120)
verify(3,20,True,356)
