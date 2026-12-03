# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Independent analytic solutions and blind, trajectory-level holdout for §IV.A."""
import math
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from onsager import heun, neural_field, pair_loss
from spring import exact, pairs, spring_model, train_spring

weights, _ = train_spring(pairs(19, 8))
model = spring_model(weights)
stiffness, friction = weights[0]**2, weights[2]**2
print(f"learned spring stiffness {stiffness:.7f} and friction {friction:.7f}")
assert abs(stiffness-4) < 0.01 and abs(friction-3) < 0.003
rhs = lambda state: neural_field(model, state)[2]
holdout = pairs(104, 15)
assert pair_loss(rhs, holdout) < 1e-8
energy_errors, energies = [], []
for x, _, _ in holdout:
    energy = 0.5*(4*x[0]**2+x[1]**2)
    energy_errors.append((neural_field(model, x)[0]-energy)**2)
    energies.append(energy**2)
relative = math.sqrt(sum(energy_errors)/sum(energies))
print(f"relative energy error (fixed kinetic scale, no post-fit alignment) {relative:.3e}")
assert relative < 1e-5
state = [0.6, -0.3]
for _ in range(100):
    state = heun(rhs, state, 0.01)
endpoint = exact(0.6, -0.3, 1)
assert math.dist(state, endpoint) < 1e-4
print(f"held-out t=1 state error {math.dist(state, endpoint):.3e}")
# A skew sign error leaves grad(V) . f unchanged but reverses x' and spring acceleration.
g = [4., 0.]
from onsager import drift
assert drift(g, [[0., 0.], [0., 3**0.5]], [[0., 1.], [0., 0.]], [0., 0.])[1] == 4

# With V=x²/2 and unit mobility, dV/dt=-x². Heun's amplification is 1-h+h²/2.
def relax(x):
    return drift(x, [[1.]], [[0.]], [0.])


initial = [1.]
large = heun(relax, initial, 3.)[0]
small = heun(relax, initial, 0.5)[0]
assert 0.5*small**2 < 0.5 < 0.5*large**2 == 3.125
print(f"unforced relaxation, Heun h=3: energy 0.5 to {0.5*large**2}")
