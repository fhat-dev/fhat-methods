# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Cancel a leading C*h**p error term in scalar approximations.

richardson-extrapolation v0.2.0, Richardson (1911), Richardson & Gaunt (1927)
"""

import math


def extrapolate(coarse, fine, ratio, order):
    """Return (improved value, estimated fine-minus-exact error)."""
    if not all(map(math.isfinite, (coarse, fine, ratio, order))) or ratio <= 1 or order <= 0:
        raise ValueError("need finite samples, coarse/fine ratio > 1 and order > 0")
    difference = fine - coarse
    if not math.isfinite(difference):
        raise ValueError("sample difference overflowed; rescale the values")
    if difference == 0:
        return fine, 0.0

    exponent = order * math.log(ratio)
    if exponent == 0:
        raise ValueError("order times log of the ratio is too small to resolve")
    if exponent > 700:
        # Evaluate in log space before the denominator overflows.
        correction = math.copysign(math.exp(math.log(abs(difference)) - exponent), difference)
    else:
        correction = difference / math.expm1(exponent)
    improved = fine + correction
    if not math.isfinite(improved):
        raise ValueError("extrapolation overflowed; rescale the values")
    return improved, -correction


def observed_order(coarse, middle, fine, ratio):
    """Estimate p from three samples with the same successive grid ratio."""
    if not all(map(math.isfinite, (coarse, middle, fine, ratio))) or ratio <= 1:
        raise ValueError("need finite samples and a common refinement ratio > 1")
    first, second = coarse - middle, middle - fine
    if (not math.isfinite(first) or not math.isfinite(second) or abs(first) <= abs(second)
            or second == 0 or (first < 0) != (second < 0)):
        raise ValueError("successive differences must have the same sign and shrink without vanishing")

    large, small = abs(first), abs(second)
    growth = (large - small) / small
    log_ratio = math.log1p(growth) if math.isfinite(growth) else math.log(large) - math.log(small)
    return log_ratio / math.log(ratio)
