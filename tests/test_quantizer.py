# tests/test_quantizer.py
import numpy as np, pytest, torch
from src.core import stio
from src.fixed import floor
from src.fixed.quantizer import QuantLinear, bf16_ste, init_grid, round_ste

def weights(out=48, inp=256, seed=0):
    return torch.from_numpy(np.random.default_rng(seed).standard_normal((out, inp)).astype(np.float32) * 0.02).to(torch.bfloat16)

def bf16_bits(t): return t.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)

@pytest.mark.parametrize("bits,group", [(2, 64), (3, 128)])
def test_init_grid_equals_the_numpy_floor(bits, group):
    w = weights(); scale, zp = init_grid(w, bits, group)
    u_np, scale_np, zp_np = floor.quantise_linear(bf16_bits(w), bits, group)
    assert scale.dtype == torch.float32 and zp.dtype == torch.int64 and scale.shape == zp.shape == (48, 256 // group)
    assert np.array_equal(bf16_bits(scale), scale_np) and np.array_equal(zp.numpy(), zp_np)
    q = QuantLinear(w, None, bits, group, scale, zp)
    assert q.mode == "latent" and np.array_equal(q.current_codes().numpy(), u_np)

def test_latent_forward_is_the_served_arithmetic():
    w = weights(); scale, zp = init_grid(w, 2, 64); q = QuantLinear(w, None, 2, 64, scale, zp)
    u = q.current_codes().float(); s = scale.repeat_interleave(64, 1); z = zp.float().repeat_interleave(64, 1)
    served = ((u - z) * s).to(torch.bfloat16)                       # product rounded to BF16
    assert torch.equal(q.quantised_weight(), served.float())
    x = torch.randn(5, 256, dtype=torch.bfloat16)
    assert torch.equal(q(x), torch.nn.functional.linear(x, served))
    x32 = torch.randn(5, 256)
    assert torch.equal(q(x32), torch.nn.functional.linear(x32, served.float()))

def test_ste_gradients_reach_latent_scale_and_zero_point():
    w = weights(); scale, zp = init_grid(w, 3, 128); q = QuantLinear(w, None, 3, 128, scale, zp)
    loss = (q(torch.randn(7, 256)) ** 2).sum(); loss.backward()
    for p in (q.latent, q.scale, q.zero_point):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0

def test_scale_is_rounded_to_bf16_in_the_forward():
    w = weights(); scale, zp = init_grid(w, 2, 64); q = QuantLinear(w, None, 2, 64, scale, zp)
    with torch.no_grad(): q.scale.mul_(1.0001)
    s, _ = q.grid()
    assert torch.equal(s.to(torch.bfloat16).float(), s) and not torch.equal(s, q.scale.detach())
    x = torch.tensor([1.0001, -3.3], requires_grad=True); y = bf16_ste(x); y.sum().backward()
    assert torch.equal(y.detach(), x.detach().to(torch.bfloat16).float()) and torch.equal(x.grad, torch.ones(2))
    x = torch.tensor([0.4, 1.6], requires_grad=True); round_ste(x).sum().backward(); assert torch.equal(x.grad, torch.ones(2))

def test_degenerate_groups_stay_finite():
    w = weights(); w[:4] = 0; scale, zp = init_grid(w, 2, 64); q = QuantLinear(w, None, 2, 64, scale, zp)
    assert (q.grid()[0] > 0).all() and torch.equal(q.quantised_weight()[:4], torch.zeros(4, 256))
    with torch.no_grad(): q.scale[5:9] = 0.0; q.scale[9:12] = -1.0; q.zero_point[0] = 99.0
    out = q(torch.randn(3, 256)); out.sum().backward()
    assert torch.isfinite(out).all() and torch.isfinite(q.scale.grad).all() and torch.isfinite(q.latent.grad).all()
    s, z = q.grid()
    assert (s > 0).all() and z.max() <= 3 and z.min() >= 0

def test_indivisible_in_features():
    with pytest.raises(ValueError):
        init_grid(weights(inp=200), 2, 64)

def test_bias_is_kept_and_not_trained():
    w = weights(); scale, zp = init_grid(w, 2, 64); b = torch.randn(48).to(torch.bfloat16)
    q = QuantLinear(w, b, 2, 64, scale, zp)
    assert "bias" not in dict(q.named_parameters()) and torch.equal(q(torch.zeros(1, 256, dtype=torch.bfloat16))[0], b)
