# tests/test_quantizer_frozen.py
import numpy as np, pytest, torch
from src.fixed import export
from src.fixed.quantizer import QuantLinear, bf16_ste, frozen_from_floor, init_grid, trainable_scales
from tests.test_quantizer import bf16_bits, weights

def latent(bits=2, group=64, seed=0, bias=False):
    w = weights(seed=seed); scale, zp = init_grid(w, bits, group)
    return QuantLinear(w, torch.randn(48).to(torch.bfloat16) if bias else None, bits, group, scale, zp), w

@pytest.mark.parametrize("bits,group", [(2, 64), (3, 128)])
def test_freeze_keeps_the_function(bits, group):
    q, w = latent(bits, group, bias=True); x = torch.randn(6, 256, dtype=torch.bfloat16)
    before, w_before, u_before = q(x), q.quantised_weight(), q.current_codes()
    flips = q.freeze(w.float())
    assert flips == 0.0 and q.mode == "frozen" and q.latent is None and q.codes.dtype == torch.uint8 and q.zero_point.dtype == torch.uint8
    assert torch.equal(q(x), before) and torch.equal(q.quantised_weight(), w_before) and torch.equal(q.current_codes(), u_before)
    assert [n for n, _ in q.named_parameters()] == ["scale"] and trainable_scales([q])[0] is q.scale

def test_freeze_counts_codes_that_left_nearest_rounding():
    q, w = latent(2, 64)
    with torch.no_grad(): q.latent[:, :32] += q.grid()[0][:, :1] * 1.0        # shift one full level in the first half of the first group
    flips = q.freeze(w.float())
    assert 0.05 < flips < 0.13                                                # 32 of 256 columns, some clamped at the range edge

def test_thaw_returns_to_latent_with_the_same_grid():
    q, w = latent(3, 128); s0, z0 = q.grid(); q.freeze(None); q.thaw(w.float())
    s1, z1 = q.grid()
    assert q.mode == "latent" and torch.equal(s0, s1) and torch.equal(z0, z1) and q.codes is None
    assert {n for n, _ in q.named_parameters()} == {"latent", "scale", "zero_point"}

def test_frozen_backward_matches_plain_autograd():
    q, _ = latent(2, 64, bias=True); q.freeze(None)
    x = torch.randn(4, 9, 256, requires_grad=True)
    seen = {}
    q.on_weight_grad = lambda g: seen.setdefault("g", g.clone())
    out = q(x); (out ** 2).sum().backward()
    s = q.scale.detach().clone().requires_grad_(True)
    u, z = q.codes.float(), q.zero_point.float().repeat_interleave(64, 1)
    w_plain = bf16_ste((u - z) * s.repeat_interleave(64, 1))
    x2 = x.detach().clone().requires_grad_(True)
    plain = torch.nn.functional.linear(x2, w_plain, q.bias.float()); (plain ** 2).sum().backward()
    assert torch.allclose(out, plain, rtol=1e-5, atol=1e-6)
    assert torch.allclose(q.scale.grad, s.grad, rtol=1e-4, atol=1e-6) and torch.allclose(x.grad, x2.grad, rtol=1e-4, atol=1e-6)
    g_w = torch.autograd.grad((torch.nn.functional.linear(x.detach(), w_plain, q.bias.float()) ** 2).sum(), w_plain)[0]
    assert seen["g"].dtype == torch.float32 and torch.allclose(seen["g"], g_w, rtol=1e-4, atol=1e-6)

def test_frozen_forward_saves_no_weight_sized_tensor():
    q, _ = latent(2, 64); q.freeze(None); x = torch.randn(2, 256, requires_grad=True)
    out = q(x)
    assert hasattr(out.grad_fn, "saved_tensors")                             # node of our own autograd.Function, not a plain F.linear
    saved = [t for t in out.grad_fn.saved_tensors if isinstance(t, torch.Tensor)]
    assert saved and all(t.numel() < 48 * 256 for t in saved)

def test_export_is_what_the_forward_uses():
    q, _ = latent(3, 128)
    with torch.no_grad(): q.scale.mul_(1.03)
    q.freeze(None); u, scale_bits, zp = q.export()
    assert u.dtype == np.uint8 and scale_bits.dtype == np.uint16 and zp.dtype == np.uint8
    assert u.shape == (48, 256) and scale_bits.shape == zp.shape == (48, 2)
    s = torch.from_numpy(scale_bits.view(np.int16)).view(torch.bfloat16).float().repeat_interleave(128, 1)
    w = (torch.from_numpy(u).float() - torch.from_numpy(zp).float().repeat_interleave(128, 1)) * s
    assert torch.equal(w.to(torch.bfloat16).float(), q.quantised_weight())
    words = export.pack_codes(u, 3); assert np.array_equal(export.unpack_codes(words, 3, 256), u)

def test_frozen_from_floor_and_bf16_run():
    lin = torch.nn.Linear(256, 48, bias=True).to(torch.bfloat16)
    q = frozen_from_floor(lin, 2, 64)
    out = q(torch.randn(3, 256, dtype=torch.bfloat16))
    assert q.mode == "frozen" and out.dtype == torch.bfloat16 and torch.isfinite(out).all()
    out.float().sum().backward(); assert torch.isfinite(q.scale.grad).all()

def test_codes_are_a_buffer_and_follow_the_module():
    import copy
    q, w = latent(2, 64); q.freeze(None)
    assert "codes" in dict(q.named_buffers()) and "zero_point" in dict(q.named_buffers())
    twin = copy.deepcopy(q)
    assert torch.equal(twin.codes, q.codes) and twin.codes is not q.codes
    q.thaw(w.float()); assert q.codes is None and "codes" not in dict(q.named_buffers())

def test_grid_search_and_both_modes_stay_on_the_weights_device():
    w = weights().to("meta")                                   # no data, but every operation still checks devices
    scale, zp = init_grid(w, 2, 64)
    assert scale.device.type == "meta" and zp.device.type == "meta"
    q = QuantLinear(w, None, 2, 64, scale, zp)
    x = torch.empty(3, 256, dtype=torch.bfloat16, device="meta")
    assert q(x).device.type == "meta"
    q.freeze(None)
    assert q.codes.device.type == "meta" and q(x).device.type == "meta"
