# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy==2.2.6", "torch==2.9.1"]
# ///
"""Planned Table 3 reproduction. All data are generated in memory."""

import argparse
import math
import time

import numpy as np

VISCOSITY = 0.1
FINAL_TIME = 1.0
EVALUATION_GRID = 256
GENERATOR_GRID = 8192
DATA_SEED = 2026
TRAIN_COUNT = 1000
TEST_COUNT = 200
BATCH_SIZE = 20
EPOCHS = 500
WIDTH = 64
MODES = 16
SEEDS = (0, 1, 2)
ACCEPT = (0.011, 0.019)
SOLVER_TOLERANCE = 1e-4


def sample_coefficients(rng, count):
    # A real orthonormal basis has one constant and a cosine/sine pair for k > 0.
    max_mode = GENERATOR_GRID // 2 - 1
    k = np.arange(1, max_mode + 1)
    std = 25 / ((2 * np.pi * k) ** 2 + 25)
    standard = rng.standard_normal((count, 2, max_mode))
    positive = (standard[:, 0] - 1j * standard[:, 1]) * std / np.sqrt(2)
    return np.concatenate((rng.standard_normal((count, 1)), positive), axis=1)


def burgers(coefficients, size, time_point=FINAL_TIME):
    """Cole–Hopf on the zero-mean field, with a Galilean shift for the mean."""
    spectrum = np.zeros((len(coefficients), size // 2 + 1), dtype=np.complex128)
    spectrum[:, :coefficients.shape[1]] = coefficients
    initial = np.fft.irfft(spectrum, n=size, axis=1, norm="forward")
    mean = spectrum[:, :1].real.copy()
    wave = 2 * np.pi * np.arange(size // 2 + 1)
    primitive = np.zeros_like(spectrum)
    primitive[:, 1:] = spectrum[:, 1:] / (1j * wave[1:])
    exponent = -np.fft.irfft(primitive, n=size, axis=1, norm="forward") / (2 * VISCOSITY)
    phi = np.exp(exponent - exponent.max(axis=1, keepdims=True))
    heat = np.fft.rfft(phi, axis=1, norm="forward")
    heat *= np.exp(-VISCOSITY * wave**2 * time_point - 1j * wave * mean * time_point)
    heat[:, -1] = 0  # Exclude the unpaired Nyquist mode before the signed derivative.
    phi = np.fft.irfft(heat, n=size, axis=1, norm="forward")
    if not np.all(phi > 0):
        raise ValueError("Cole–Hopf heat field lost positivity.")
    derivative = np.fft.irfft(1j * wave * heat, n=size, axis=1, norm="forward")
    return initial, mean - 2 * VISCOSITY * derivative / phi


def check_solver():
    # A heat field with one cosine gives an exact viscous solution via Cole–Hopf.
    x = np.arange(128) / 128
    amplitude, mean = 0.3, 0.2
    wave = 2 * np.pi
    factor = 2 * VISCOSITY * wave

    def exact(angle, scale):
        return mean + factor * scale * np.sin(angle) / (1 + scale * np.cos(angle))

    initial = exact(wave * x, amplitude)
    coefficients = np.fft.rfft(initial, norm="forward")[None, :-1]
    _, result = burgers(coefficients, 128)
    angle = wave * (x - mean * FINAL_TIME)
    decay = amplitude * np.exp(-VISCOSITY * wave**2 * FINAL_TIME)
    assert np.max(np.abs(result[0] - exact(angle, decay))) < 1e-12

    coefficients = sample_coefficients(np.random.default_rng(DATA_SEED + 1), 16)
    _, coarse = burgers(coefficients, GENERATOR_GRID)
    _, fine = burgers(coefficients, 2 * GENERATOR_GRID)
    stride = GENERATOR_GRID // EVALUATION_GRID
    coarse, fine = coarse[:, ::stride], fine[:, ::2 * stride]
    errors = np.linalg.norm(coarse - fine, axis=1) / np.linalg.norm(fine, axis=1)
    maximum = float(errors.max())
    print(f"Maximum solver refinement difference: {maximum:.3e}", flush=True)
    if not maximum < SOLVER_TOLERANCE:
        raise SystemExit(f"Reference solver failed the {SOLVER_TOLERANCE:g} tolerance.")


def build_dataset():
    rng = np.random.default_rng(DATA_SEED)
    stride = GENERATOR_GRID // EVALUATION_GRID
    inputs, targets = [], []
    for start in range(0, TRAIN_COUNT + TEST_COUNT, 16):
        count = min(16, TRAIN_COUNT + TEST_COUNT - start)
        a, u = burgers(sample_coefficients(rng, count), GENERATOR_GRID)
        inputs.append(a[:, ::stride].astype(np.float32))
        targets.append(u[:, ::stride].astype(np.float32))
    return np.concatenate(inputs), np.concatenate(targets)


def build_model(torch):
    nn = torch.nn

    class FourierBlock(nn.Module):
        def __init__(self):
            super().__init__()
            scale = 1 / math.sqrt(WIDTH)
            modes = scale * torch.randn(MODES, WIDTH, WIDTH, 2)
            modes[0, ..., 1] = 0
            self.modes = nn.Parameter(modes)
            self.pointwise = nn.Linear(WIDTH, WIDTH)
            self.norm = nn.BatchNorm1d(WIDTH)

        def forward(self, values):
            spectrum = torch.fft.rfft(values, dim=1, norm="ortho")
            weights = torch.view_as_complex(self.modes)
            low = torch.einsum("koi,bki->bko", weights, spectrum[:, :MODES])
            filtered = torch.cat((low, torch.zeros_like(spectrum[:, MODES:])), dim=1)
            local = self.pointwise(values)
            global_term = torch.fft.irfft(filtered, n=values.size(1), dim=1, norm="ortho")
            return torch.relu(self.norm((global_term + local).transpose(1, 2))).transpose(1, 2)

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.lift = nn.Linear(2, WIDTH)
            self.blocks = nn.Sequential(*(FourierBlock() for _ in range(4)))
            self.project = nn.Sequential(nn.Linear(WIDTH, 128), nn.ReLU(), nn.Linear(128, 1))

        def forward(self, values):
            size = values.size(1)
            grid = torch.arange(size, dtype=values.dtype, device=values.device) / size
            channels = torch.stack((values, grid.expand_as(values)), dim=-1)
            return self.project(self.blocks(self.lift(channels))).squeeze(-1)

    return Network()


def train(torch, device, inputs, targets, seed):
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = build_model(torch).to(device)
    adam = torch.optim.Adam(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.StepLR(adam, step_size=100, gamma=0.5)

    def relative_error(prediction, target):
        return (prediction - target).norm(dim=1) / target.norm(dim=1)

    for epoch in range(EPOCHS):
        model.train()
        for cpu_index in torch.randperm(TRAIN_COUNT, generator=shuffle).split(BATCH_SIZE):
            index = cpu_index.to(device)
            adam.zero_grad()
            relative_error(model(inputs[index]), targets[index]).mean().backward()
            adam.step()
        schedule.step()
        if (epoch + 1) % 100 == 0:
            print(f"seed={seed} epoch={epoch + 1}", flush=True)

    model.eval()
    with torch.no_grad():
        errors = [relative_error(model(x), y)
                  for x, y in zip(inputs[TRAIN_COUNT:].split(BATCH_SIZE),
                                  targets[TRAIN_COUNT:].split(BATCH_SIZE), strict=True)]
    return float(torch.cat(errors).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-solver", action="store_true", help="Only check the data generator.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    check_solver()
    if args.check_solver:
        return

    import torch

    start = time.monotonic()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    inputs, targets = (torch.tensor(x, device=args.device) for x in build_dataset())
    observed = [train(torch, args.device, inputs, targets, seed) for seed in SEEDS]
    mean = sum(observed) / len(observed)
    print(f"seeds={SEEDS} observed={observed} mean={mean:.8f}")
    print(f"minutes={(time.monotonic() - start) / 60:.2f}")
    if args.device == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1e9
        print(f"peak CUDA allocation in GB={peak:.3f}")
    if not ACCEPT[0] <= mean <= ACCEPT[1]:
        raise SystemExit(f"Mean test error is outside {ACCEPT}.")


if __name__ == "__main__":
    main()
