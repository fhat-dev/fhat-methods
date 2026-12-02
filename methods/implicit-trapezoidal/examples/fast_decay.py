# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Compare raw and damped startup for one unresolved decaying mode."""

from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"reference"))
from implicit_trapezoidal import step

f = lambda t,y: (-1000*y[0],)
J = lambda t,y: ((-1000,),)
plain,damped=(1,), (1,)
print("Unresolved scalar decay with h*lambda=-1000")
for n in range(4):
    plain = step(f,J,n,plain,1)
    if n == 0:
        damped = (damped[0]/(1+500)**2,)
    else:
        damped = step(f,J,n,damped,1)
    print(f"t={n+1}: trapezoid {plain[0]:+.5f}, damped startup {damped[0]:+.3e}")
