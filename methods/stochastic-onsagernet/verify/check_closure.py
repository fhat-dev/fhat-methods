# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Test held-out conditional means, identifiable coupling and the Itô energy balance."""
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"reference"))
from closure_demo import model,samples,train
from stochastic import joint_loss

theta, value = train(samples(81,10))
test = samples(66,18)
encoder, decoder, baseline, dynamics = model(theta)
loss = joint_loss(test,encoder,decoder,baseline,dynamics,weight=.01,penalty=.1)
initial = joint_loss(test,*model([0.,0.,-0.1,0.8,-1.5,-1.5,0.]),weight=.01,penalty=.1)
curvature = math.exp(theta[6])
sse, q_only = 0.,0.
for i in range(0,len(test),4):
    group = test[i:i+4]
    x, _, dt = group[0]
    observed,hidden = encoder(x)
    z = observed+hidden
    f,sigma = dynamics(z)
    mean_rate = sum((y[0]-x[0])/dt for _,y,_ in group)/4
    sse += (mean_rate-f[0])**2
    q_only += (mean_rate+0.6*z[0])**2
    # V=(q²+curvature*h²)/2 has a constant diagonal Hessian.
    inc = []
    for a,b in ((2**0.5,0),(-2**0.5,0),(0,2**0.5),(0,-2**0.5)):
        step = [v+dt*rate+math.sqrt(dt)*noise
                for v,rate,noise in zip(z,f,[sigma[0][0]*a,sigma[1][1]*b])]
        inc.append((step[0]**2-z[0]**2+curvature*(step[1]**2-z[1]**2))/2)
    generator = z[0]*f[0]+curvature*z[1]*f[1]+(sigma[0][0]**2+curvature*sigma[1][1]**2)/2
    assert abs(sum(inc)/4 - dt*generator - dt*dt*(f[0]**2+curvature*f[1]**2)/2) < 1e-12
print(f"held-out joint loss {initial:.4f} -> {loss:.4f}, closure/observable-only mean-rate RMSE ratio {math.sqrt(sse/q_only):.4f}")
print(f"fitted encoder {theta[0]:.4f}, rotation {theta[3]:.4f}, noise {math.exp(theta[4]):.4f}, {math.exp(theta[5]):.4f}")
assert loss < initial and sse < 0.05*q_only
assert abs(curvature-1.) < .02 and abs(theta[0]-.4) < .01 and abs(theta[3]-1.3) < .01
assert abs(math.exp(theta[4])-.12) < .003 and abs(math.exp(theta[5])-.19) < .003
print(f"fitted potential curvature {curvature:.4f}")
print("PASS quadratic-energy Itô correction and finite-step remainder")
