import math
import numpy as np, pytest, torch
from src.core.clock import Clock
from src.freeform import alloc, kd, measure, route, sic
from src.freeform.codec import container
from tests.test_ff_collect import free_c, ready
from tests.test_ff_sic import problem

def one(seed=0):
    w, x, h = problem(seed=seed)
    return w, sic.round_only(w, torch.full((24,), 0.012), torch.exp(torch.randn(96, generator=torch.Generator().manual_seed(seed)) * 0.1))

def test_scaled_linear_starts_on_the_quantised_weight_and_matches_the_decoder():
    w, q = one(); m = kd.ScaledLinear(q, None)
    assert torch.equal(m.weight(), sic.reconstruct(q)) and {n for n, _ in m.named_parameters()} == {"log_row", "log_col"}
    with torch.no_grad(): m.log_row.add_(0.013); m.log_col.sub_(0.007)
    rs, cs = m.scales()
    want = container.reconstruct_bits(q.levels.numpy(), rs.detach().numpy(), cs.detach().numpy())      # float32 scales, not BF16
    assert np.array_equal(m.weight().view(torch.int16).numpy().view(np.uint16), want)
    back = m.quantised(); assert torch.equal(back.levels, q.levels) and torch.equal(back.row_scale, rs.detach())

def test_scaled_linear_gradients_match_plain_autograd():
    w, q = one(seed=1); m = kd.ScaledLinear(q, torch.zeros(24, dtype=torch.bfloat16)); x = torch.randn(5, 96, requires_grad=True)
    out = m(x)
    saved = [t for t in out.grad_fn.saved_tensors if isinstance(t, torch.Tensor)]      # read before backward frees them
    out.pow(2).sum().backward()
    lr = torch.zeros(24, requires_grad=True); lc = torch.zeros(96, requires_grad=True)
    plain_w = (q.row_scale * lr.exp())[:, None] * (q.col_scale * lc.exp())[None, :] * q.levels.float()
    x2 = x.detach().clone().requires_grad_(True); torch.nn.functional.linear(x2, plain_w).pow(2).sum().backward()
    assert torch.allclose(m.log_row.grad, lr.grad, rtol=2e-2, atol=1e-6) and torch.allclose(m.log_col.grad, lc.grad, rtol=2e-2, atol=1e-6)
    assert torch.allclose(x.grad, x2.grad, rtol=2e-2, atol=1e-6)
    assert saved and all(t.numel() < 24 * 96 for t in saved)

@pytest.fixture(autouse=True)
def small_data(monkeypatch):
    from src.core import constants
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 16)                  # mini model: 300 train rows

def clock_for(seconds_per_step=1.0, hours=1.0):
    t = {"now": 0.0}
    return Clock(hours, started_at=0.0, now=lambda: t["now"]), (lambda step: t.__setitem__("now", t["now"] + seconds_per_step))

def tensors_at(state, ms, c):
    summary = route.quantise_model(state, ms, c, alloc.DEFAULT)
    return {n: sic.Quantised(torch.from_numpy(np.asarray(cd.levels)).int(), torch.from_numpy(cd.row_scale), torch.from_numpy(cd.col_scale))
            for n, cd in summary.coded.items()}

def test_kd_round_keeps_the_best_snapshot_and_the_decoder_invariant(ready):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms) * 30          # coarse enough that there is something to recover
    clock, tick = clock_for(); out = []
    res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, out.append,
                    budget_seconds=40.0, token_budget=256, on_step=tick)
    assert res is not None and res.steps >= 16 and res.price_after <= res.price_before
    assert res.kept_step in {0} | {res.steps * k // 4 for k in range(1, 5)}
    assert all(cd.scale_dtype == "F32" for cd in res.summary.coded.values())
    for name, cd in res.summary.coded.items():                               # student weight = decoder reconstruction with float32 scales
        assert np.array_equal(measure.student_bits(state.student, ms, name),
                              container.reconstruct_bits(cd.levels, cd.row_scale, cd.col_scale)), name
    text = "\n".join(out)
    assert "kd snapshot at step 0:" in text and "kept step" in text and "skipped for a non-finite loss or gradient" in text
    assert not any(isinstance(m, kd.ScaledLinear) for m in state.student.modules())

def test_the_best_snapshot_is_kept(ready, monkeypatch):
    from src.core import constants
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms)
    monkeypatch.setattr(constants, "KD_LR", 50.0)                              # sabotage: every snapshot is worse than step 0
    clock, tick = clock_for()
    res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, lambda l: None,
                    budget_seconds=24.0, token_budget=256, on_step=tick)
    assert res is not None and res.kept_step == 0 and res.price_after == res.price_before

def test_a_non_finite_step_is_skipped(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms); calls = {"n": 0}; real = kd.kd_loss
    def flaky(*a, **k):
        calls["n"] += 1; out = real(*a, **k)
        return out * float("nan") if calls["n"] == 5 else out
    monkeypatch.setattr(kd, "kd_loss", flaky); clock, tick = clock_for()
    res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, lambda l: None,
                    budget_seconds=24.0, token_budget=256, on_step=tick)
    assert res is not None and res.skipped == 1 and math.isfinite(res.price_after)

def test_kd_is_skipped_without_time(ready):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms); clock, tick = clock_for(); out = []
    assert kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, out.append,
                     budget_seconds=1.0, token_budget=256, on_step=tick) is None
    assert any("kd skipped" in l for l in out)

def test_kd_is_skipped_on_too_few_rows_and_capped_by_epochs(ready, monkeypatch):
    from src.core import constants
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms); clock, tick = clock_for(); out = []
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 10 ** 6)
    assert kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, out.append,
                     budget_seconds=40.0, token_budget=256, on_step=tick) is None
    assert any("kd skipped" in l and "at least 1000000" in l for l in out)
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 16); monkeypatch.setattr(constants, "KD_MAX_EPOCHS", 1)
    clock, tick = clock_for(seconds_per_step=0.001)                           # loose time: the epoch cap is what binds
    res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, lambda l: None,
                    budget_seconds=40.0, token_budget=256, on_step=tick)
    assert res is not None and 1 <= res.steps <= 60                          # one pass over 300 short rows
