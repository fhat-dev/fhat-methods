# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Check fixture regeneration, the actual reference and realistic porting mistakes."""
import json
import sys
from math import cos, pi, tanh
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "checks"))
import check_port
import make_cases

reference = make_cases.reference
stored = json.loads(check_port.CASES.read_text())
rebuilt = json.loads(json.dumps(make_cases.build()))
assert stored.keys() == rebuilt.keys()
assert {k: v for k, v in stored.items() if k != "cases"} == {k: v for k, v in rebuilt.items() if k != "cases"}
for original, fresh in zip(stored["cases"], rebuilt["cases"], strict=True):
    assert {k: v for k, v in original.items() if k != "expected"} == {k: v for k, v in fresh.items() if k != "expected"}
    assert check_port.close(fresh["expected"], original["expected"], original["tol"])
assert check_port.run(reference) == 0

fixture = next(case for case in stored["cases"] if case["operation"] == "wave_loss_gradient")
inputs = fixture["inputs"]
weights = inputs["weights"]
for j, expected in enumerate(fixture["expected"][1]):
    plus, minus = weights.copy(), weights.copy()
    epsilon = 1e-5
    plus[j] += epsilon
    minus[j] -= epsilon
    forward = reference.wave_loss_gradient(**{**inputs, "weights": plus})[0]
    backward = reference.wave_loss_gradient(**{**inputs, "weights": minus})[0]
    assert abs((forward-backward)/(2*epsilon)-expected) < 2e-8
print("PASS weight derivatives against centered differences of the training loss")

def skew_sign(mu,real_head,imag_head):
    return reference.transport(mu,real_head,[-x for x in imag_head])


def grid_gradient(u,length,alpha,beta,local,spectral):
    energy,mu = reference.energy_force(u,length,alpha,beta,local,spectral)
    return [energy,[v*length/len(u) for v in mu]]


def last_window(states,horizon,**kwargs):
    return reference.rollout_loss(states[-horizon-1:],horizon,**kwargs)


def unnormalized_fft(mu, real_head, imag_head):
    # Omit 1/n from the forward transform while keeping the unscaled inverse.
    return [len(mu)*v for v in reference.transport(mu, real_head, imag_head)]


def integer_wavenumber(u, length, alpha, beta, local, spectral):
    return reference.energy_force(u, length, alpha, beta*(length/(2*pi))**2, local, spectral)


def undoubled_rfft_energy(u, length, alpha, beta, local, spectral):
    _, mu = reference.energy_force(u, length, alpha, beta, local, spectral)
    half_spectrum = reference.forward(u)[:len(u)//2+1]
    # One real FFT coefficient represents each interior pair of full-spectrum modes.
    quadratic = sum((alpha+beta*(2*pi*k/length)**2)*abs(c)**2
                    for k, c in enumerate(half_spectrum))
    power = sum((k*k/(1+k*k))*abs(c)**2 for k, c in enumerate(half_spectrum))/2
    pointwise = sum(local*(1-cos(v)) for v in u)/len(u)
    return [length*(quadratic/2+pointwise+spectral*tanh(power)), mu]


def detached_steps(amplitudes, horizon, dt, length, weights):
    # The authors' training: each step's input is detached, so the prediction at offset n
    # contributes s'(theta) * s**(n-1) * mode instead of the full n * s**(n-1) * s'(theta) * mode.
    loss, _ = reference.wave_loss_gradient(amplitudes, horizon, dt, length, weights)
    beta, mobility_head, skew = weights
    wavenumber_squared = (2*pi/length)**2
    energy_symbol = 1+beta*wavenumber_squared
    transport_symbol = complex(mobility_head**2, skew)
    step_factor = 1-dt*energy_symbol*transport_symbol
    factor_derivatives = [-dt*transport_symbol*wavenumber_squared,
                          -dt*energy_symbol*2*mobility_head, -dt*energy_symbol*1j]
    mode = [complex(a, -b) for a, b in amplitudes]
    gradient = [0., 0., 0.]
    for i in range(len(mode)-horizon):
        for offset in range(1, horizon+1):
            residual = step_factor**offset*mode[i]-mode[i+offset]
            scale = 4*residual.conjugate()*step_factor**(offset-1)*mode[i]
            for j, derivative in enumerate(factor_derivatives):
                gradient[j] += (scale*derivative).real
    return [loss, gradient]


mutants = [
    ("reversed wave", "transport", skew_sign),
    ("grid gradient as force", "energy_force", grid_gradient),
    ("only last training window", "rollout_loss", last_window),
    ("unnormalized forward FFT", "transport", unnormalized_fft),
    ("integer instead of physical wavenumber", "energy_force", integer_wavenumber),
    ("undoubled paired modes in rFFT energy", "energy_force", undoubled_rfft_energy),
    ("detached step violates the full-gradient fixture", "wave_loss_gradient", detached_steps),
]
for label, operation, mutant in mutants:
    port = SimpleNamespace(**{**vars(reference), operation: mutant})
    caught = check_port.failed_cases(port, stored["cases"])
    assert caught, f"fixed cases missed {label}"
    print(f"PASS caught {label}: {caught[0]}")
