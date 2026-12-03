# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Minimal Hanawalt-style XRD search-match reference implementation."""


def _peaks(peaks):
    out = []
    for item in peaks:
        if len(item) != 2:
            raise ValueError("each peak must be [d, intensity]")
        d, intensity = float(item[0]), float(item[1])
        if d <= 0 or intensity < 0:
            raise ValueError("d must be positive and intensity nonnegative")
        out.append((d, intensity))
    if not out:
        raise ValueError("peak list must not be empty")
    return sorted(out, key=lambda p: (-p[1], -p[0]))


def _nearest_delta(d, observed):
    return min(abs(d - od) for od, _ in observed)


def goodness_of_match(observed, reference, window, search_lines=3, confirm_lines=8):
    """Return an unweighted Hanawalt-style GOM; zero means the search gate failed."""
    observed = _peaks(observed)
    reference = _peaks(reference)
    window = float(window)
    if window <= 0:
        raise ValueError("window must be positive")
    if search_lines < 1 or confirm_lines < search_lines:
        raise ValueError("require 1 <= search_lines <= confirm_lines")

    search = reference[: min(search_lines, len(reference))]
    if len(search) < search_lines:
        return 0.0
    if any(_nearest_delta(d, observed) > window for d, _ in search):
        return 0.0

    score = 0.0
    for d, _ in reference[:confirm_lines]:
        delta = _nearest_delta(d, observed)
        if delta <= window:
            score += 1000.0 * (1.0 - delta / window) ** 2
    return score


def rank_candidates(observed, library, window, search_lines=3, confirm_lines=8):
    """Return [[name, score], ...] sorted by decreasing score then name."""
    if not isinstance(library, dict) or not library:
        raise ValueError("library must be a nonempty mapping")
    ranked = []
    for name, reference in library.items():
        score = goodness_of_match(
            observed, reference, window, search_lines, confirm_lines
        )
        ranked.append([str(name), score])
    ranked.sort(key=lambda item: (-item[1], item[0]))
    return ranked


def identify_phases(
    observed,
    library,
    window,
    *,
    search_lines=3,
    confirm_lines=8,
    min_score=2000.0,
    max_phases=8,
):
    """Qualitative phase-by-phase search using residual peak removal.

    This simple residual operation is for demonstration. In real mixtures preserve
    shared/overlapped peaks and validate every accepted phase against the full pattern.
    """
    residual = _peaks(observed)
    found = []
    remaining = dict(library)
    while residual and remaining and len(found) < max_phases:
        ranked = rank_candidates(
            residual, remaining, window, search_lines, confirm_lines
        )
        name, score = ranked[0]
        if score < min_score:
            break
        found.append([name, score])
        ref = _peaks(remaining.pop(name))[:confirm_lines]
        residual = [
            peak
            for peak in residual
            if all(abs(peak[0] - d) > window for d, _ in ref)
        ]
    return found
