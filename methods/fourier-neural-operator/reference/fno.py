# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.2.6"]
# ///
"""A real, one-dimensional FNO for periodic grids, with a small NumPy trainer."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Block:
    modes: np.ndarray
    pointwise: np.ndarray
    bias: np.ndarray

    def arrays(self):
        return (self.modes, self.pointwise, self.bias)


@dataclass
class FNO:
    lift: np.ndarray
    lift_bias: np.ndarray
    blocks: list[Block]
    project: np.ndarray
    project_bias: np.ndarray

    def arrays(self):
        return (self.lift, self.lift_bias,
                *(array for block in self.blocks for array in block.arrays()),
                self.project, self.project_bias)


def spectral(values, modes):
    """Apply R[k, out, in] to [batch, grid, in] using conjugate partners."""
    size = values.shape[1]
    count, outputs, _ = modes.shape[:3]
    if not 1 <= count <= (size + 1) // 2:
        raise ValueError("Retained modes must include DC and stay below even-grid Nyquist.")
    weights = modes[..., 0] + 1j * modes[..., 1]
    spectrum = np.fft.rfft(values, axis=1, norm="ortho")
    result = np.zeros((values.shape[0], size // 2 + 1, outputs), dtype=complex)
    result[:, :count] = np.einsum("koi,bki->bko", weights, spectrum[:, :count])
    return np.fft.irfft(result, n=size, axis=1, norm="ortho")


def initialize(seed, in_channels, width, out_channels, count, depth):
    rng = np.random.default_rng(seed)
    blocks = []
    for _ in range(depth):
        modes = rng.normal(0, 0.2 / width**0.5, (count, width, width, 2))
        modes[0, :, :, 1] = 0
        pointwise = rng.normal(0, 0.5 / width**0.5, (width, width))
        blocks.append(Block(modes, pointwise, np.zeros(width)))
    return FNO(rng.normal(0, 0.5 / in_channels**0.5, (width, in_channels)),
               np.zeros(width), blocks,
               rng.normal(0, 0.5 / width**0.5, (out_channels, width)),
               np.zeros(out_channels))


def _features(model, inputs):
    values = [inputs @ model.lift.T + model.lift_bias]
    for block in model.blocks:
        current = values[-1]
        values.append(np.tanh(spectral(current, block.modes)
                              + current @ block.pointwise.T + block.bias))
    return values


def predict(model, inputs):
    return _features(model, inputs)[-1] @ model.project.T + model.project_bias


def _affine_grad(cotangent, values):
    weights = np.einsum("bxo,bxi->oi", cotangent, values)
    return weights, cotangent.sum(axis=(0, 1))


def _block_grad(cotangent, values, block):
    count = block.modes.shape[0]
    size = values.shape[1]
    weights = block.modes[..., 0] + 1j * block.modes[..., 1]
    transformed = np.fft.rfft(values, axis=1, norm="ortho")[:, :count]
    cotangent_ft = np.fft.rfft(cotangent, axis=1, norm="ortho")[:, :count]

    # Each positive mode represents two full DFT bins. DC has no partner.
    weight_grad = np.einsum("bko,bki->koi", cotangent_ft, transformed.conj())
    weight_grad[1:] *= 2
    mode_grad = np.stack((weight_grad.real, weight_grad.imag), axis=-1)

    input_ft = np.zeros((values.shape[0], size // 2 + 1, values.shape[2]), dtype=complex)
    input_ft[:, :count] = np.einsum("koi,bko->bki", weights.conj(), cotangent_ft)
    spectral_grad = np.fft.irfft(input_ft, n=size, axis=1, norm="ortho")
    return spectral_grad + cotangent @ block.pointwise, Block(
        mode_grad, *_affine_grad(cotangent, values))


def loss_and_gradient(model, inputs, targets):
    features = _features(model, inputs)
    error = features[-1] @ model.project.T + model.project_bias - targets
    cotangent = 2 * error / error.size
    project, project_bias = _affine_grad(cotangent, features[-1])
    cotangent = cotangent @ model.project
    blocks = []
    for i in range(len(model.blocks) - 1, -1, -1):
        cotangent *= 1 - features[i + 1] ** 2
        cotangent, gradient = _block_grad(cotangent, features[i], model.blocks[i])
        blocks.append(gradient)
    lift, lift_bias = _affine_grad(cotangent, inputs)
    return np.mean(error**2), FNO(lift, lift_bias, blocks[::-1], project, project_bias)


def fit(model, inputs, targets, steps, rate):
    """In-place full-batch Adam, used for the small offline examples."""
    arrays = model.arrays()
    means = [np.zeros_like(array) for array in arrays]
    squares = [np.zeros_like(array) for array in arrays]
    for step in range(1, steps + 1):
        _, gradient = loss_and_gradient(model, inputs, targets)
        for parameter, mean, square, grad in zip(arrays, means, squares, gradient.arrays(), strict=True):
            mean[:] = 0.9 * mean + 0.1 * grad
            square[:] = 0.999 * square + 0.001 * grad**2
            direction = mean / (1 - 0.9**step)
            scale = np.sqrt(square / (1 - 0.999**step))
            parameter -= rate * direction / (scale + 1e-8)
