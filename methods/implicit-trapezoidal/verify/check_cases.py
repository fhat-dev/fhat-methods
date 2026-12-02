# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check trapezoid, distinguish it from midpoint and expose misuse on fast decay."""

import json
from math import dist
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"checks"),str(ROOT/"reference")]
from check_port import callbacks,fixtures,read_cases,run_checks
from implicit_trapezoidal import _endpoint,step
from make_cases import build


def midpoint(f,J,t,y,h):
    stage = _endpoint(f,J,t+h/2,tuple(y),h/2,y,1e-13,20)
    return tuple(2*a-b for a,b in zip(stage,y,strict=True))


def backward_euler(f,J,t,y,h):
    return _endpoint(f,J,t+h,tuple(y),h,y,1e-13,20)


def wrong_time(f,J,t,y,h):
    return step(lambda _,v:f(t,v),lambda _,v:J(t,v),t,y,h)


def linear_and_nonlinear():
    f,J = callbacks("affine")
    y = (0.3,-0.2)
    affine_gap = dist(step(f,J,0,y,0.45),midpoint(f,J,0,y,0.45))
    assert affine_gap < 1e-14
    f,J = callbacks("rotation")
    y = (1,0.2)
    q = step(f,J,0,y,0.5)
    m = midpoint(f,J,0,y,0.5)
    squared_error = lambda q: abs(sum(a*a for a in q)-sum(a*a for a in y))
    assert squared_error(q) > 1e-3 and squared_error(m) < 1e-13
    assert dist(step(f,J,0.5,q,-0.5),y) < 1e-12
    print(f"PASS affine midpoint equality gap {affine_gap:.2e}")
    print(f"PASS nonlinear squared-norm error trapezoid/midpoint {squared_error(q):.3e}/{squared_error(m):.3e}")


def canonical_area():
    def f(t,y):
        q,p = y
        P = p+q*q/2
        return P,-q-q*P

    def J(t,y):
        q,p = y
        return (q,1),(-1-p-1.5*q*q,-q)

    def determinant(method):
        columns = []
        eps = 1e-5
        for q,p in ((eps,0),(0,eps)):
            pos = method(f,J,0,(0.7+q,0.3+p),0.5)
            neg = method(f,J,0,(0.7-q,0.3-p),0.5)
            columns.append([(a-b)/(2*eps) for a,b in zip(pos,neg,strict=True)])
        (a,b),(c,d) = columns
        return a*d-b*c

    defect = abs(determinant(step)-1)
    assert defect > 1e-4 and abs(determinant(midpoint)-1) < 1e-8
    print(f"PASS trapezoid canonical area defect {defect:.3e}")


if __name__ == "__main__":
    a,b = json.loads(json.dumps(build())),read_cases()
    for fixtures_set in (a,b):
        for case in fixtures_set["cases"]:
            del case["expected"]
    assert a == b
    assert run_checks(step) == 0
    linear_and_nonlinear()
    canonical_area()
    for wrong in (midpoint,backward_euler,wrong_time):
        count = sum(not ok for ok,_ in fixtures(wrong))
        assert count
        print(f"PASS {wrong.__name__}: rejected by {count} fixture(s)")
