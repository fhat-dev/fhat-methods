# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify order, SSP behaviour and a non-SSP third-order counterexample."""

from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"checks"),str(ROOT/"reference")]
from check_port import burgers,fixtures,read_cases,run_checks,tv
from make_cases import build
from ssprk33 import step


def non_ssp_rk3(fun,t,y,h):
    k1 = fun(t,y)
    k2 = fun(t+3*h/4,tuple(a+3*h*b/4 for a,b in zip(y,k1,strict=True)))
    q = tuple(a+h*(7*b-4*c)/3 for a,b,c in zip(y,k1,k2,strict=True))
    k3 = fun(t+h,q)
    return tuple(a+h*(5*b/18+8*c/9-d/6) for a,b,c,d in zip(y,k1,k2,k3,strict=True))


def counterexample():
    # The four third-order RK conditions hold exactly for this tableau.
    b = (Fraction(5,18),Fraction(8,9),Fraction(-1,6))
    c = (0,Fraction(3,4),1)
    assert sum(b) == 1
    assert sum(x*y for x,y in zip(b,c)) == Fraction(1,2)
    assert sum(x*y*y for x,y in zip(b,c)) == Fraction(1,3)
    assert b[2]*Fraction(-4,3)*c[1] == Fraction(1,6)
    y = (0,0,1)
    f = burgers(dx=1)
    euler = tuple(a+b for a,b in zip(y,f(0,y),strict=True))
    good = step(f,0,y,1)
    bad = non_ssp_rk3(f,0,y,1)
    assert min(euler) >= 0 and max(euler) <= 1 and tv(euler) <= tv(y)
    assert min(good) >= 0 and max(good) <= 1 and tv(good) <= tv(y)
    assert abs(min(bad)+1/48) < 1e-14
    print(f"PASS CFL 1: initial/SSP TV {tv(y):.6f}/{tv(good):.6f}; "
          f"min Euler/SSP/non-SSP {min(euler):.6f}/{min(good):.6f}/{min(bad):.6f}")


def autonomous_times(f,t,y,h):
    return step(lambda _,x:f(t,x),t,y,h)


def wrong_final_weight(f,t,y,h):
    end = step(f,t,y,h)
    return tuple((a+b)/2 for a,b in zip(y,end,strict=True))


if __name__ == "__main__":
    a,b = json.loads(json.dumps(build())),read_cases()
    for inputs in (a,b):
        for case in inputs["cases"]:
            del case["expected"]
    assert a == b
    assert run_checks(step) == 0
    counterexample()
    for wrong in (non_ssp_rk3,autonomous_times,wrong_final_weight):
        count = sum(not ok for ok,_ in fixtures(wrong))
        assert count
        print(f"PASS {wrong.__name__}: rejected by {count} fixture(s)")
