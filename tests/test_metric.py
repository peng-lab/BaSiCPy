import numpy as np

import pytest
import torch

from basicpy import metrics_numpy
from basicpy.metrics import entropy, fourier_L0_norm


def test_entropy():
    rand_vals = np.random.rand(1000000) * 0.5
    rand_vals = torch.from_numpy(rand_vals.astype(np.float32))
    _ = entropy(rand_vals, torch.tensor([0]), torch.tensor([0.5]), bins=100)
    rand_vals = np.random.normal(scale=1.5, size=1000000)
    rand_vals = torch.from_numpy(rand_vals.astype(np.float32))
    _ = entropy(rand_vals, torch.tensor([-10]), torch.tensor([10]), bins=1000)


def test_fourier_L0_norm():
    for shape in [(128, 128), (100, 200)]:
        img = np.random.rand(*shape)
        img = torch.from_numpy(img.astype(np.float32))
        _ = fourier_L0_norm(img)


# --- numpy / scipy implementations (basicpy.metrics_numpy) -------------------
# These are the only code paths in BaSiCPy that depend on scipy (scipy.fft.dctn).


def _cosine_mode(shape, ky, kx):
    """Return a single DCT-II basis function with frequencies (ky, kx)."""
    y = np.arange(shape[0])[:, None]
    x = np.arange(shape[1])[None, :]
    return np.cos(np.pi * (2 * y + 1) * ky / (2 * shape[0])) * np.cos(
        np.pi * (2 * x + 1) * kx / (2 * shape[1])
    )


def test_numpy_entropy():
    rng = np.random.default_rng(0)
    # uniform density on [0, 1] -> p(x) = 1 -> differential entropy = 0
    vals = rng.random(1000000)
    ent = metrics_numpy.entropy(vals, vmin=0.0, vmax=1.0, bins=100)
    assert abs(ent) < 1e-2
    # uniform density on [0, 0.5] -> p(x) = 2 -> entropy = -log(2)
    ent = metrics_numpy.entropy(vals * 0.5, vmin=0.0, vmax=0.5, bins=100)
    assert ent == pytest.approx(-np.log(2), abs=1e-2)


@pytest.mark.parametrize("shape", [(128, 128), (100, 200)])
def test_numpy_fourier_L0_norm(shape):
    # a constant image only has the DC component
    assert metrics_numpy.fourier_L0_norm(np.ones(shape)) == 0

    # a low-frequency component inside the radius is ignored
    low = np.ones(shape) + _cosine_mode(shape, 2, 3)
    assert metrics_numpy.fourier_L0_norm(low, fourier_radius=10) == 0

    # a single high-frequency basis function gives exactly one coefficient
    ky, kx = 20, 30
    high = np.ones(shape) + _cosine_mode(shape, ky, kx)
    yy, xx = np.meshgrid(*[range(s) for s in shape], indexing="ij")
    n_outside = np.sum((yy**2 + xx**2 > 10**2) & (yy > 0) & (xx > 0))
    assert metrics_numpy.fourier_L0_norm(high, fourier_radius=10) == pytest.approx(
        1 / n_outside
    )


def test_numpy_autotune_cost():
    rng = np.random.default_rng(0)
    image = rng.random((128, 128))
    smooth = np.ones((128, 128)) + 0.1 * _cosine_mode((128, 128), 1, 1)
    noisy = smooth + 0.05 * rng.standard_normal(smooth.shape)

    ent = metrics_numpy.entropy(image, vmin=0.0, vmax=1.0, bins=1000)
    cost_smooth = metrics_numpy.autotune_cost_numpy(image, smooth, 0.0, 1.0)
    cost_noisy = metrics_numpy.autotune_cost_numpy(image, noisy, 0.0, 1.0)

    # no high-frequency content: the cost is just the entropy
    assert cost_smooth == pytest.approx(ent)
    # a noisy flatfield is penalised
    assert np.isfinite(cost_noisy)
    assert cost_noisy > cost_smooth + 1
