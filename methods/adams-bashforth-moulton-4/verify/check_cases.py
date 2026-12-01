# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify order, cost and the ability of fixed fixtures to reject porting errors."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"checks"),str(ROOT/"reference")]
from adams_bashforth_moulton_4 import integrate,predict,step
from check_port import fixed_cases,read_cases,run_checks
from make_cases import build


def reversed_history(f,t,y,h,history):
    return step(f,t,y,h,history[::-1])


def predicted_slope(f,t,y,h,history):
    corrected,_,estimate = step(f,t,y,h,history)
    return corrected,f(t+h,predict(y,h,history)),estimate


def no_correction(f,t,y,h,history):
    y1 = predict(y,h,history)
    return y1,f(t+h,y1),[0]*len(y1)


def wrong_error_sign(f,t,y,h,history):
    y1,slope,e = step(f,t,y,h,history)
    return y1,slope,[-a for a in e]


if __name__ == "__main__":
    generated,stored = json.loads(json.dumps(build())),read_cases()
    assert generated.keys() == stored.keys()
    for a,b in zip(generated["cases"],stored["cases"],strict=True):
        for row, expected in zip(a["history"], b["history"], strict=True):
            assert max(abs(x-y) for x,y in zip(row,expected,strict=True)) < 1e-14
        for case in (a,b):
            del case["expected"]
            del case["history"]  # analytic fixture inputs may differ by one ulp in another libm
    assert generated == stored
    assert run_checks(step,integrate) == 0
    for mutant in (reversed_history,predicted_slope,no_correction,wrong_error_sign):
        failed = sum(not ok for ok,_ in fixed_cases(mutant))
        assert failed
        print(f"PASS {mutant.__name__}: caught by {failed} fixture(s)")
