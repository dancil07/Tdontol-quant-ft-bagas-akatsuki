import numpy as np, pytest, torch
from src.freeform import sic, stats
from src.freeform.gridlinear import GridLinear
from tests.test_ff_sic import problem

def quantised(seed=0, step=0.012):
    w, x, h = problem(seed=seed); u, dead, _ = stats.prepare_hessian(h)
    t = torch.full((24,), step); a = torch.exp(torch.randn(96, generator=torch.Generator().manual_seed(seed)) * 0.2)
    return w, x, sic.zsic(w, u, dead, t, a, keep_residual=True)

def test_residual_is_the_sub_step_part_of_the_working_weight():
    w, x, q = quantised()
    assert q.residual.shape == (24, 96) and q.residual.dtype == torch.float32 and float(q.residual.abs().max()) <= 0.5 + 1e-4
    plain = sic.zsic(w, *stats.prepare_hessian(problem()[2])[:2], torch.full((24,), 0.012), torch.ones(96))
    assert plain.residual is None
    r = sic.round_only(w, torch.full((24,), 0.012), torch.ones(96), keep_residual=True)
    grid = sic.round_bf16(torch.full((24,), 0.012))[:, None]
    assert torch.allclose(r.residual, w / grid - r.levels.float(), atol=1e-5)

def test_grid_linear_starts_on_the_gptq_solution():
    w, x, q = quantised(); q.residual[0, 0] = 0.5; q.residual[0, 1] = -0.5          # exactly at the rounding boundary
    m = GridLinear(q, None)
    assert torch.equal(m.levels(), q.levels) and m.levels().dtype == torch.int32
    assert torch.equal(m.weight().to(torch.bfloat16), sic.reconstruct(q))
    xin = torch.randn(5, 96, dtype=torch.bfloat16)
    assert torch.equal(m(xin), torch.nn.functional.linear(xin, sic.reconstruct(q)))
    assert [n for n, _ in m.named_parameters()] == ["latent"]

def test_latent_moves_change_levels_and_gradients_reach_the_latent():
    w, x, q = quantised(seed=1); m = GridLinear(q, torch.zeros(24, dtype=torch.bfloat16))
    out = m(torch.randn(7, 96)); out.pow(2).sum().backward()
    assert m.latent.grad is not None and torch.isfinite(m.latent.grad).all() and m.latent.grad.abs().sum() > 0
    grid = q.row_scale[:, None] * q.col_scale[None, :]
    with torch.no_grad(): m.latent[2, 3] = grid[2, 3] * (q.levels[2, 3].float() + 1.2)      # more than one step up
    assert int(m.levels()[2, 3] - q.levels[2, 3]) == 1 and int((m.levels() != q.levels).sum()) == 1
    back = m.quantised()
    assert back.residual is None and torch.equal(back.levels, m.levels()) and torch.equal(back.row_scale, q.row_scale)
    assert torch.equal(back.col_scale, q.col_scale)

def test_grid_linear_stays_on_its_device():
    w, x, q = quantised()
    meta = sic.Quantised(q.levels.to("meta"), q.row_scale.to("meta"), q.col_scale.to("meta"), q.residual.to("meta"))
    m = GridLinear(meta, None)
    assert m(torch.empty(3, 96, dtype=torch.bfloat16, device="meta")).device.type == "meta"
