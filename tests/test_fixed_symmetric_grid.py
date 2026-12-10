# tests/test_fixed_symmetric_grid.py
"""The symmetric grid, checked against a reference written here from the validator's decode (w = (u - z0) * scale,
z0 = 2**(bits-1), codes 0 .. 2**bits - 1), not from the code under test. The numpy floor, the torch grid and the
latent and frozen codes put every weight on the nearest code of the whole range, both ends included; a frozen module
computes with the offset z0. A range narrowed the same way in every copy (the top code or the bottom code never
used) or a frozen forward that drops the offset passes every round trip and every structural check, not these."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.fixed import floor
from src.fixed.quantizer import QuantLinear, init_grid

SYMMETRIC = [(2, 64), (3, 128)]


def _two_sided(group: int, out: int = 6, seed: int = 3) -> torch.Tensor:
    """BF16 weights [out, 2 * group]. In the first group of every row the positive extreme is many times the
    negative one, in the second the reverse: whatever clip ratio (at most 1) the search keeps, the nearest code of
    the first extreme is the top code and that of the second is the bottom code."""
    w = np.random.default_rng(seed).standard_normal((out, 2 * group)).astype(np.float32) * 0.02
    w[:, 0] = 0.4
    w[:, group] = -0.4
    return torch.from_numpy(w).to(torch.bfloat16)


def _f32_of_bf16_bits(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _nearest_codes(w: np.ndarray, scale: np.ndarray, bits: int, group: int) -> np.ndarray:
    """clip(rint(w / scale) + z0, 0, 2**bits - 1) per (row, group), in float32: the nearest code of the whole range."""
    out, n = w.shape
    z0, qmax = np.float32(2 ** (bits - 1)), np.float32(2 ** bits - 1)
    wg = w.astype(np.float32).reshape(out, n // group, group)
    u = np.clip(np.rint(wg / scale.astype(np.float32)[..., None]) + z0, np.float32(0), qmax)
    return u.reshape(out, n).astype(np.uint8)


@pytest.mark.parametrize("bits,group", SYMMETRIC)
def test_floor_codes_are_the_nearest_of_the_whole_symmetric_range(bits, group):
    w = _two_sided(group)
    u, scale_bits, zp = floor.quantise_linear(w.view(torch.int16).numpy().view(np.uint16), bits, group, symmetric=True)
    want = _nearest_codes(w.float().numpy(), _f32_of_bf16_bits(scale_bits), bits, group)
    assert np.array_equal(u, want)
    assert (u[:, 0] == 2 ** bits - 1).all() and (u[:, group] == 0).all()   # both ends of the range in use


@pytest.mark.parametrize("bits,group", SYMMETRIC)
def test_torch_grid_latent_and_frozen_codes_are_the_nearest_of_the_whole_symmetric_range(bits, group):
    w = _two_sided(group)
    scale, zp = init_grid(w, bits, group, symmetric=True)
    want = _nearest_codes(w.float().numpy(), scale.numpy(), bits, group)
    assert (want[:, 0] == 2 ** bits - 1).all() and (want[:, group] == 0).all()
    q = QuantLinear(w, None, bits, group, scale, zp, symmetric=True)
    assert np.array_equal(q.current_codes().numpy(), want)          # latent mode
    q.freeze(None)
    assert np.array_equal(q.codes.numpy(), want)                    # frozen mode


@pytest.mark.parametrize("bits,group", SYMMETRIC)
def test_a_frozen_symmetric_module_computes_with_the_offset(bits, group):
    """The forward of a frozen module is F.linear with the weight (u - z0) * scale, rounded to BF16, built here from
    its uint8 codes and its scale; it is also exactly the forward of the same module before freeze()."""
    w = _two_sided(group)
    scale, zp = init_grid(w, bits, group, symmetric=True)
    q = QuantLinear(w, None, bits, group, scale, zp, symmetric=True)
    x = torch.randn(5, 2 * group, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    latent = q(x).detach()
    q.freeze(None)
    s = scale.to(torch.bfloat16).to(torch.float32).repeat_interleave(group, dim=1)
    weight = ((q.codes.to(torch.float32) - 2 ** (bits - 1)) * s).to(torch.bfloat16)
    frozen = q(x).detach()
    assert torch.equal(frozen, F.linear(x, weight))
    assert torch.equal(frozen, latent)
