# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Observed-prime Hanawalt-style lookup with a portable confirmation score."""

from math import fsum, isfinite


def _lines(peaks):
    lines = [(float(d), float(intensity)) for d, intensity in peaks]
    if any(not isfinite(d) or not isfinite(i) or d <= 0 or i <= 0 for d, i in lines):
        raise ValueError("d-spacings and intensities must be finite and positive")
    if len({d for d, _ in lines}) != len(lines):
        raise ValueError("each peak list must have distinct d-spacings")
    return sorted(lines, key=lambda line: (-line[1], -line[0]))


def _match(observed, reference, tolerance):
    measured = sorted(observed)
    expected = sorted(reference)
    pairs = []
    i = j = 0
    while i < len(measured) and j < len(expected):
        d_observed = measured[i][0]
        d_reference = expected[j][0]
        if d_observed < d_reference - tolerance:
            i += 1
        elif d_observed > d_reference + tolerance:
            j += 1
        else:
            pairs.append((measured[i], expected[j]))
            i += 1
            j += 1
    return pairs


def _coverage(matched, total):
    scale = total[0][1]
    return fsum(i / scale for _, i in matched) / fsum(i / scale for _, i in total)


def search_match(observed, references, tolerance):
    """Return candidates ranked by balanced peak-intensity coverage."""
    if not isfinite(tolerance) or tolerance <= 0:
        raise ValueError("d-spacing tolerance must be finite and positive")
    observed = _lines(observed)
    if len(observed) < 3:
        return []

    prime = observed[0]
    candidates = []
    for name, peaks in references.items():
        reference = _lines(peaks)
        if len(reference) < 3 or abs(prime[0] - reference[0][0]) > tolerance:
            continue
        gate = _match(observed[1:], reference[1:3], tolerance)
        if len(gate) != 2:
            continue
        used = {measured for measured, _ in gate}
        remaining = [peak for peak in observed[1:] if peak not in used]
        pairs = [(prime, reference[0]), *gate, *_match(remaining, reference[3:], tolerance)]
        measured_coverage = _coverage((p[0] for p in pairs), observed)
        reference_coverage = _coverage((p[1] for p in pairs), reference)
        score = 2 * measured_coverage * reference_coverage / (measured_coverage + reference_coverage)
        candidates.append({
            "phase": name,
            "score": score,
            "observed_coverage": measured_coverage,
            "reference_coverage": reference_coverage,
            "matched": len(pairs),
        })
    return sorted(candidates, key=lambda c: (-c["score"], c["phase"]))
