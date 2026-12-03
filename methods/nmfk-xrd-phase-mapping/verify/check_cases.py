# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Verify NMFk portable cases, regeneration, and representative broken ports."""

import copy
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "reference"))
sys.path.insert(0, str(ROOT / "checks"))
import nmfk
import check_port
import make_cases

stored = json.loads((ROOT / "checks" / "cases.json").read_text())
regenerated = make_cases.regenerate(copy.deepcopy(stored))

assert len(regenerated["cases"]) == len(stored["cases"])
for regenerated_case, stored_case in zip(regenerated["cases"], stored["cases"], strict=True):
    assert regenerated_case["name"] == stored_case["name"]
    assert regenerated_case["operation"] == stored_case["operation"]
    assert regenerated_case["args"] == stored_case["args"]
    diff = check_port._diff(regenerated_case["expected"], stored_case["expected"])
    assert math.isfinite(diff) and diff <= stored_case["tol"], (
        stored_case["name"],
        diff,
        stored_case["tol"],
    )

assert check_port.run_checks(nmfk, out=lambda *_: None) == 0


class BrokenShift:
    multiplicative_step = staticmethod(nmfk.multiplicative_step)
    relative_reconstruction_error = staticmethod(nmfk.relative_reconstruction_error)
    equal_size_cluster = staticmethod(nmfk.equal_size_cluster)
    silhouette_score = staticmethod(nmfk.silhouette_score)

    @staticmethod
    def best_shift_correlation(a, b, max_shift):
        shift, corr = nmfk.best_shift_correlation(a, b, max_shift)
        return [-shift, corr]


class BrokenClustering:
    multiplicative_step = staticmethod(nmfk.multiplicative_step)
    relative_reconstruction_error = staticmethod(nmfk.relative_reconstruction_error)
    silhouette_score = staticmethod(nmfk.silhouette_score)
    best_shift_correlation = staticmethod(nmfk.best_shift_correlation)

    @staticmethod
    def equal_size_cluster(run_bases):
        clusters = [[basis] for basis in run_bases[0]]
        assignments = [list(range(len(clusters)))]
        for run in run_bases[1:]:
            assignments.append(list(range(len(clusters))))
            for i, basis in enumerate(run):
                clusters[i].append(basis)
        return [clusters, assignments]


class BrokenSilhouette:
    multiplicative_step = staticmethod(nmfk.multiplicative_step)
    relative_reconstruction_error = staticmethod(nmfk.relative_reconstruction_error)
    equal_size_cluster = staticmethod(nmfk.equal_size_cluster)
    best_shift_correlation = staticmethod(nmfk.best_shift_correlation)

    @staticmethod
    def silhouette_score(clusters):
        return 0.0


assert check_port.run_checks(BrokenShift, out=lambda *_: None) > 0
assert check_port.run_checks(BrokenClustering, out=lambda *_: None) > 0
assert check_port.run_checks(BrokenSilhouette, out=lambda *_: None) > 0
print("PASS stored cases regenerate within their declared tolerances and the reference passes all portable checks")
print("PASS cases reject reversed shift, unconstrained cluster assignment, and broken silhouette ports")
