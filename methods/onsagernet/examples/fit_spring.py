# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Identify elasticity and damping from independent spring trajectories."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from onsager import neural_field, pair_loss
from spring import pairs, spring_model, train_spring

weights, loss = train_spring(pairs(19, 8))
model = spring_model(weights)
test = pair_loss(lambda x: neural_field(model, x)[2], pairs(73, 6))
print(f"stiffness={weights[0]**2:.3f}, friction={weights[2]**2:.3f}")
print(f"held-out derivative-scaled loss below 1e-8: {test < 1e-8}")
