# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify fixture regeneration and reject deliberately broken implementations."""

import json
import sys
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "checks"), str(ROOT / "reference")]
import check_port
import dopri5
import make_cases


def step(fun, t, y, h):
    trial = dopri5.step(fun, t, y, h)
    return trial.y5, trial.y4


def solve(*args, **kwargs):
    result = dopri5.solve(*args, **kwargs)
    return result.times, result.values, result.rejected


def linear_sample(trial, y, h, theta):
    return tuple(a + theta*(b - a) for a, b in zip(y, trial.y5, strict=True))


def unchecked_step(*args, **kwargs):
    trial = original_step(*args, **kwargs)
    return replace(trial, error=(0.0,) * len(trial.y5))


if __name__ == "__main__":
    assert check_port.load_cases() == json.loads(json.dumps(make_cases.build()))
    print("PASS regenerated cases match the stored fixtures")
    port = SimpleNamespace(step=step, solve=solve)
    assert check_port.run_checks(port) == 0

    original_step = dopri5.step
    rows = list(dopri5.A)
    rows[3] = (44/45, 56/15, 32/9)
    mutants = (
        ("wrong sign in stage four", patch.object(dopri5, "A", tuple(rows)), True),
        ("all stages evaluated at the initial time", patch.object(dopri5, "C", (0,) * 7), True),
        ("stage seven omitted from the embedded endpoint",
         patch.object(dopri5, "B4", (*dopri5.B4[:-1], 0)), True),
        ("fifth-order weights used for the fourth-order endpoint",
         patch.object(dopri5, "B4", dopri5.B5), True),
        ("linear interpolation in place of the quartic", patch.object(dopri5.Trial, "sample", linear_sample), True),
        ("disabled rejection through zero error estimate", patch.object(dopri5, "step", unchecked_step), False),
    )
    for name, modification, fixed_only in mutants:
        log = []
        with modification:
            failures = check_port.run_checks(port, out=log.append, fixed_only=fixed_only)
        assert failures > 0, name
        if not fixed_only:
            assert any(line.startswith("FAIL rejection") for line in log), log
        print(f"PASS caught {name} ({failures} failures)")

    def ignore_absolute_tol(fun, t0, y0, t_end, first_step, rtol, atol, output_times):
        return solve(fun, t0, y0, t_end, first_step, rtol, 1e-300, output_times)

    for name, broken_port, modification in (
        ("using only the first component of the error norm", port,
         patch.object(dopri5, "hypot", lambda first, *rest: abs(first))),
        ("ignoring absolute tolerances", SimpleNamespace(step=step, solve=ignore_absolute_tol),
         nullcontext()),
    ):
        log = []
        with modification:
            assert check_port.run_checks(broken_port, out=log.append) > 0, name
        assert any(line.startswith("FAIL componentwise absolute tolerance") for line in log), log
        print(f"PASS componentwise check caught {name}")
