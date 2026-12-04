# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Fit a deterministic closure and forecast a new cloud."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reference"))
from deterministic import forecast, train
from fit import cloud

scale, decoder_sd, coefficients = train()
initial = cloud(.2, -.45, 9)
prediction = forecast(initial, scale, coefficients, [.04, .06, .05, .07])
print(f"encoder scale {scale:.3f}, decoder standard deviation {decoder_sd:.3f}")
print(f"observable drift coupling {coefficients[0][2]:.3f}")
print("nine-particle observable forecast", " ".join(f"{value:.4f}" for [value] in prediction))
