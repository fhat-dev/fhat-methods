# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Cartesian pendulum on the unit circle."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from rattle import step

q, v = (0, -1), (0.9, 0)
for _ in range(50):
    q, v = step(q, v, 0.08, (1, 1), lambda q: (0, -1),
                lambda q: (sum(x*x for x in q)-1,), lambda q: (tuple(2*x for x in q),))
print("Unit pendulum at t=4")
print(f"q={q[0]:.6f}, {q[1]:.6f}; v={v[0]:.6f}, {v[1]:.6f}")
print(f"Position and tangency errors below 1e-12: "
      f"{abs(sum(x*x for x in q)-1) < 1e-12 and abs(sum(x*u for x,u in zip(q,v))) < 1e-12}")
