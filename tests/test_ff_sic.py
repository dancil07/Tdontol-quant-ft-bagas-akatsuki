import numpy as np, pytest, torch
from src.freeform import sic, stats
from src.freeform.codec import container

def problem(out=24, n=96, rank_inputs=400, seed=0, correlated=True):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(out, n, generator=g) * 0.02
    x = torch.randn(rank_inputs, n, generator=g)
    if correlated: x = x @ (torch.eye(n) + 0.6 * torch.randn(n, n, generator=g) / n ** 0.5) + 0.8 * x[:, :1]
    return w, x, x.T @ x / rank_inputs

def out_err(w, w_hat, x): return float(((w - w_hat.float()) @ x.T).pow(2).mean())

def test_identity_hessian_equals_rounding():
    w, x, _ = problem(correlated=False); u, dead, _ = stats.prepare_hessian(torch.eye(96))
    t, a = torch.full((24,), 0.01), torch.ones(96)
    q, r = sic.zsic(w, u, dead, t, a), sic.round_only(w, t, a)
    assert q.levels.dtype == torch.int32 and torch.equal(q.levels, r.levels)
    assert torch.equal(r.levels, torch.round(w / sic.round_bf16(t)[:, None]).int())

def test_feedback_beats_rounding_on_correlated_inputs():
    w, x, h = problem(); u, dead, _ = stats.prepare_hessian(h)
    t, a = torch.full((24,), 0.012), torch.ones(96)
    q, r = sic.zsic(w, u, dead, t, a), sic.round_only(w, t, a)
    assert out_err(w, sic.reconstruct(q), x) < 0.7 * out_err(w, sic.reconstruct(r), x)        # 0.7: planner's estimate

def test_scales_are_bf16_and_reconstruction_matches_the_decoder_formula():
    torch.manual_seed(1); w, x, h = problem(seed=1); u, dead, _ = stats.prepare_hessian(h)
    t = torch.rand(24) * 0.01 + 0.005; a = torch.exp(torch.randn(96) * 0.3)
    q = sic.zsic(w, u, dead, t, a)
    for s in (q.row_scale, q.col_scale):
        assert s.dtype == torch.float32 and torch.equal(s.to(torch.bfloat16).float(), s) and (s > 0).all()
    w_hat = sic.reconstruct(q)
    want = container.reconstruct_bits(q.levels.numpy(), q.row_scale.numpy(), q.col_scale.numpy())
    assert w_hat.dtype == torch.bfloat16 and np.array_equal(w_hat.view(torch.int16).numpy().view(np.uint16), want)

def test_lmmse_gain_helps_at_coarse_steps():
    w, x, h = problem(seed=2); u, dead, _ = stats.prepare_hessian(h)
    t, a = torch.full((24,), 0.035), torch.ones(96)                      # coarse steps: mostly levels 0 and +-1
    q = sic.zsic(w, u, dead, t, a)
    plain = sic.Quantised(q.levels, q.row_scale, sic.round_bf16(a))
    assert (q.col_scale != plain.col_scale).any() and (q.col_scale >= 0.5).all() and (q.col_scale <= 2.0).all()
    assert out_err(w, sic.reconstruct(q), x) <= out_err(w, sic.reconstruct(plain), x)

def test_dead_columns_and_singular_hessians():
    w, x, _ = problem(rank_inputs=40); x[:, 7] = 0; h = x.T @ x / 40
    u, dead, _ = stats.prepare_hessian(h); q = sic.zsic(w, u, dead, torch.full((24,), 0.01), torch.ones(96))
    assert dead[7] and (q.levels[:, 7] == 0).all() and torch.isfinite(sic.reconstruct(q).float()).all()

def test_block_size_does_not_change_the_result():
    w, x, h = problem(seed=3); u, dead, _ = stats.prepare_hessian(h); t, a = torch.full((24,), 0.01), torch.ones(96)
    one, many = sic.zsic(w, u, dead, t, a, block=96), sic.zsic(w, u, dead, t, a, block=16)
    assert (one.levels != many.levels).float().mean() < 0.002           # float32 summation order differs, not the result

def test_a_batch_equals_the_single_calls():
    ws, us, ds = [], [], []
    for seed in (4, 5, 6):
        w, x, h = problem(seed=seed); u, dead, _ = stats.prepare_hessian(h); ws.append(w); us.append(u); ds.append(dead)
    t, a = torch.full((3, 24), 0.01), torch.ones(3, 96)
    q = sic.zsic(torch.stack(ws), torch.stack(us), torch.stack(ds), t, a)
    assert q.levels.shape == (3, 24, 96) and q.row_scale.shape == (3, 24) and q.col_scale.shape == (3, 96)
    assert sic.reconstruct(q).shape == (3, 24, 96)
    for i in range(3):
        one = sic.zsic(ws[i], us[i], ds[i], t[i], a[i])
        assert (q.levels[i] != one.levels).float().mean() < 0.002

def test_rows_without_a_finite_step_become_zero_rows():
    w, x, h = problem(seed=7); t = torch.full((24,), 0.01); t[3] = float("inf"); a = torch.ones(96)
    r = sic.round_only(w, t, a)
    assert (r.levels[3] == 0).all() and r.row_scale[3] == 1.0 and torch.isfinite(r.row_scale).all() and (r.levels[4] != 0).any()
    u, dead, _ = stats.prepare_hessian(h); q = sic.zsic(w, u, dead, t, a)
    assert (q.levels[3] == 0).all() and q.row_scale[3] == 1.0 and torch.isfinite(sic.reconstruct(q).float()).all()
