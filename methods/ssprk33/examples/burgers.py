# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Preserve bounds on periodic Burgers at CFL one."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"checks"),str(ROOT/"reference")]
from check_port import burgers,tv
from ssprk33 import step

u = (0,0,1,1,0,0)
initial_tv = tv(u)
for n in range(10):
    u = step(burgers(1),n,u,1)
print("Periodic Burgers, 10 steps at initial CFL 1")
print(f"Initial/final TV: {initial_tv:.6f}/{tv(u):.6f}")
print(f"Final range: [{min(u):.6f}, {max(u):.6f}]; mass: {sum(u):.6f}")
