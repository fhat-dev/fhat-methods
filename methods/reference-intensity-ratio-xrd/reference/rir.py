# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Single-line reference-intensity-ratio powder XRD quantification."""

from math import fsum, isfinite


def _signals(areas, rirs, relative_intensities):
    if not areas or len(areas) != len(rirs) or len(areas) != len(relative_intensities):
        raise ValueError("supply one peak area, RIR and relative intensity per phase")
    signals = []
    for area, rir, relative in zip(areas, rirs, relative_intensities, strict=True):
        if not isfinite(area) or area < 0:
            raise ValueError("peak areas must be finite and nonnegative")
        if not isfinite(rir) or rir <= 0:
            raise ValueError("RIRs must be finite and positive")
        if not isfinite(relative) or not 0 < relative <= 1:
            raise ValueError("relative intensities must be fractions in (0, 1]")
        signal = (area / rir) / relative
        if not isfinite(signal):
            raise ValueError("corrected peak area must be finite")
        signals.append(signal)
    return signals


def phase_fractions(areas, rirs, relative_intensities):
    """Return mass fractions within the included phases, in input order.

    The areas argument can also contain consistently calibrated net heights.
    """
    signals = _signals(areas, rirs, relative_intensities)
    largest = max(signals)
    if largest == 0:
        raise ValueError("at least one peak area must be positive")
    scaled = [value / largest for value in signals]
    total = fsum(scaled)
    return [value / total for value in scaled]


def spiked_fractions(areas, rirs, relative_intensities, standard_area,
                     standard_relative, standard_fraction, standard_rir=1.0):
    """Return analyte mass fractions of the measured, spiked mixture.

    The analyte RIRs and standard_rir must share a common reference phase.
    """
    signals = _signals(areas, rirs, relative_intensities)
    if not isfinite(standard_fraction) or not 0 < standard_fraction < 1:
        raise ValueError("the added standard fraction must be between zero and one")
    standard = _signals([standard_area], [standard_rir], [standard_relative])[0]
    if standard == 0:
        raise ValueError("the standard peak area must be positive")
    fractions = [(value * standard_fraction) / standard for value in signals]
    if not all(map(isfinite, fractions)):
        raise ValueError("mass fractions must be finite")
    return fractions
