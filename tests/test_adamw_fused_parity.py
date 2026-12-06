"""C2: make_adamw's fused AdamW follows the plain one over 20 steps of the same gradients (open loop, no model)."""
import math

import pytest
import torch

from src.core import blocktrain

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="fused AdamW needs CUDA")

SHAPES = [(2048, 2048), (512, 2048)]
STEPS, LR = 20, 1e-4


def _run(fused: bool, monkeypatch):
    from src.core import ablate
    monkeypatch.setenv("QT_ABLATE", "" if fused else "adamw_fused")
    ablate.reset()
    init = torch.Generator(device="cuda").manual_seed(0)
    params = [torch.nn.Parameter(0.05 * torch.randn(s, generator=init, device="cuda", dtype=torch.float32)) for s in SHAPES]
    start = [p.detach().clone() for p in params]
    opt, why = blocktrain.make_adamw(params, LR)
    assert bool(opt.defaults.get("fused")) is fused, why
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(i, STEPS) / STEPS)))
    g = torch.Generator(device="cuda").manual_seed(123)
    for _ in range(STEPS):
        for p in params:
            p.grad = torch.randn(p.shape, generator=g, device="cuda", dtype=torch.float32)
        opt.step()
        sched.step()
    ablate.reset()
    return [p.detach().clone() for p in params], start


def test_fused_follows_plain_adamw_in_the_open_loop(monkeypatch):
    fused, start = _run(True, monkeypatch)
    plain, start2 = _run(False, monkeypatch)
    ratios = []
    for f, p, s0, s1 in zip(fused, plain, start, start2):
        assert torch.equal(s0, s1)
        ratios.append(float(torch.linalg.vector_norm(f - p) / torch.linalg.vector_norm(p - s0)))
    print(f"INFO C2 open-loop parity ratios (fused vs plain, per parameter): {ratios}; largest {max(ratios):.3e}")
    assert all(r <= 1e-4 for r in ratios)
