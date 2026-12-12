"""Latent distillation (lkd), PREREG rilis-1214 RESCOPE-2 #D / #E: the module and its gradient (L4), the end-state rule,
the c law and the step law (L8), rounds on the mini model, the stage under a fake clock (L5) and its armed condition."""
import dataclasses
import gc
import math
import os
import random
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.core import ablate, constants
from src.core.clock import Clock
from src.core.loss import Ratio, price_z
from src.core.probes import Regime
from src.freeform import alloc, kd, latentkd, measure, recovery, rounds, route, sic, stats
from src.freeform.codec import container
from src.freeform.search import Trial
from tests.test_ff_collect import free_c, ready  # noqa: F401  (fixture)
from tests.test_ff_rounds_stage import staged
from tests.test_ff_sic import problem

POINTS = [(9.486e-06, 1.00193), (2.846e-05, 1.01641), (4.306e-05, 1.03911), (4.046e-05, 1.03468)]   # run c1f46a95
KNEE, CURV, SE = 1.04, 2500.0, 0.002
MARKERS = ("Traceback", "stage failed:", "block-ap failed", "e2e failed", "lkd failed", "lkd: aborted",
           "FIXED-EXPORT-BROKEN", "FREEFORM-PUBLISH-BROKEN")


@pytest.fixture(autouse=True)
def fresh_reading(monkeypatch):
    ablate.reset()
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 16)                  # mini model: 300 train rows
    yield
    ablate.reset()


def coded(seed=0, keep_residual=True, gptq=False):
    w, x, h = problem(seed=seed)
    col = torch.exp(torch.randn(96, generator=torch.Generator().manual_seed(seed)) * 0.1)
    if gptq:
        u, dead, _ = stats.prepare_hessian(h)
        return sic.zsic(w, u, dead, torch.full((24,), 0.012), col, keep_residual=keep_residual)
    return sic.round_only(w, torch.full((24,), 0.012), col, keep_residual=keep_residual)


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else torch.int32)


# L4: the starting weight and the gradient

def test_the_latent_module_starts_on_the_quantised_weight_bit_for_bit():
    for seed in range(3):
        for keep, gptq in ((True, False), (False, False), (True, True)):
            q = coded(seed, keep, gptq)
            m = kd.LatentLinear(q, None)
            assert torch.equal(bits(m.weight()), bits(sic.reconstruct(q))), (seed, keep, gptq)
            assert [n for n, _ in m.named_parameters()] == ["latent"] and m.latent.dtype == torch.float32
            assert {n for n, _ in m.named_buffers()} == {"row_scale", "col_scale"}       # frozen scales, no bias here
            back = m.quantised()
            assert torch.equal(back.levels, q.levels) and torch.equal(back.row_scale, q.row_scale)
            if keep:                                     # the level plus LKD_START_RESIDUAL x the residual, within 0.49
                share = constants.LKD_START_RESIDUAL
                want = q.levels.float() + share * q.residual.clamp(-0.49, 0.49) if share != 0.0 else q.levels.float()
                assert torch.equal(bits(m.latent.detach()), bits(want))
                assert (q.residual.abs() > 0.25).any()
    q = coded(5)
    assert ((q.levels == 0) & (q.residual < 0)).any()          # the case where round() gives -0 and the decoder +0


def plain(q, latent, x, bias):
    """The same layer by plain autograd: round and clamp, then the bf16 rounding, each as a straight-through step."""
    lat = latent.detach().clone().requires_grad_(True)
    lo, hi = float(q.levels.min()), float(q.levels.max())
    level = lat + (torch.round(lat).clamp(lo, hi) - lat).detach()
    w32 = (q.row_scale[:, None] * q.col_scale[None, :]) * level
    w = w32 + (w32.to(torch.bfloat16).float() - w32).detach()
    x2 = x.detach().clone().requires_grad_(True)
    return F.linear(x2, w.to(x.dtype), None if bias is None else bias.to(x.dtype)), lat, x2


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).abs().max() / b.double().abs().max().clamp_min(1e-300))


def test_the_latent_gradient_matches_plain_autograd():
    for seed, with_bias in ((1, False), (2, True), (3, True)):
        g = torch.Generator().manual_seed(seed)
        q = coded(seed)
        bias = torch.randn(24, generator=g) * 0.01 if with_bias else None
        m = kd.LatentLinear(q, bias)
        with torch.no_grad():                            # move latents across rounding boundaries and to the range ends
            m.latent.add_(torch.randn(m.latent.shape, generator=g) * 0.7)
            m.latent[0, :4] = torch.tensor([m.hi + 0.3, m.lo - 0.3, m.hi + 5.0, m.lo - 5.0])
            m.clamp_()
        lat0 = m.latent.detach()
        moved = float((m.levels() != q.levels.float()).float().mean())
        assert moved > 0.2 and float(lat0.max()) > m.hi and float(lat0.min()) < m.lo
        x = torch.randn(3, 5, 96, generator=g, requires_grad=True)
        out = m(x)
        saved = [t for t in out.grad_fn.saved_tensors if isinstance(t, torch.Tensor)]    # read before backward frees them
        grad = torch.randn(out.shape, generator=g)
        out.backward(grad)
        ref, lat, x2 = plain(q, m.latent, x, bias)
        ref.backward(grad)
        assert torch.equal(bits(out), bits(ref)), seed                                   # the same output bits
        assert rel(m.latent.grad, lat.grad) <= 1e-6 and rel(x.grad, x2.grad) <= 1e-6, (rel(m.latent.grad, lat.grad),
                                                                                       rel(x.grad, x2.grad))
        assert saved and all(t.numel() < 24 * 96 for t in saved)                        # only x is kept, never a weight
    xb = torch.randn(4, 96, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16)  # a bf16 input: the same bits
    q = coded(4)
    ref, _, _ = plain(q, kd.LatentLinear(q, None).latent, xb, None)
    assert torch.equal(bits(kd.LatentLinear(q, None)(xb)), bits(ref))


def test_the_latent_stays_where_it_rounds_inside_the_starting_range():
    q = coded(6)
    m = kd.LatentLinear(q, None)
    with torch.no_grad():
        m.latent.mul_(40.0)
    m.clamp_()
    assert float(m.latent.max()) <= m.hi + 0.49 and float(m.latent.min()) >= m.lo - 0.49
    lv = m.levels()
    assert float(lv.max()) == m.hi and float(lv.min()) == m.lo and torch.equal(lv, torch.round(lv))
    assert not torch.signbit(lv[lv == 0]).any()


def test_the_start_residual_puts_the_latent_at_level_plus_residual_or_on_the_level(monkeypatch):
    """LKD_START_RESIDUAL 1.0: the latent is the level + the rounding residual within 0.49, bit for bit the start before
    the constant; 0.0: exactly the level (+0 for a zero level). Either way the step-0 weight is the quantised one."""
    for seed in range(3):
        for gptq in (False, True):
            q = coded(seed, True, gptq)
            assert (q.residual.abs() > 0.25).any() and (q.levels == 0).any()
            monkeypatch.setattr(constants, "LKD_START_RESIDUAL", 1.0)
            m = kd.LatentLinear(q, None)
            assert torch.equal(bits(m.latent.detach()), bits(q.levels.float() + q.residual.float().clamp(-0.49, 0.49)))
            assert torch.equal(bits(m.weight()), bits(sic.reconstruct(q))) and torch.equal(m.quantised().levels, q.levels)
            monkeypatch.setattr(constants, "LKD_START_RESIDUAL", 0.0)
            m = kd.LatentLinear(q, None)
            assert torch.equal(bits(m.latent.detach()), bits(q.levels.float())), (seed, gptq)
            assert torch.equal(bits(m.weight()), bits(sic.reconstruct(q))) and torch.equal(m.quantised().levels, q.levels)


def test_from_the_level_start_a_consistent_gradient_flips_a_level_after_half_a_level_of_steps(monkeypatch):
    """The guard against latents that never move, at LKD_START_RESIDUAL 0.0: on a constant gradient Adam moves every
    latent by its rate a step, so from the level start no level flips before 0.5 / lr steps, and right after them every
    level whose neighbour in the direction of the step lies inside the starting range has flipped by one."""
    monkeypatch.setattr(constants, "LKD_START_RESIDUAL", 0.0)
    q = coded(7)
    m = kd.LatentLinear(q, None)
    start = q.levels.float()
    assert torch.equal(bits(m.latent.detach()), bits(start))
    g = torch.Generator().manual_seed(7)
    x, up = torch.randn(6, 96, generator=g), torch.randn(6, 24, generator=g)   # fixed: the latent gradient is constant
    lr = 0.01
    opt = torch.optim.Adam([m.latent], lr=lr)

    def steps(n: int) -> None:
        for _ in range(n):
            opt.zero_grad(set_to_none=True)
            (m(x).float() * up).sum().backward()
            opt.step()
            m.clamp_()
    half = round(0.5 / lr)
    steps(half - 1)
    assert torch.equal(m.levels(), start)                       # 0.49 level at most: no level has flipped yet
    steps(6)                                                    # 0.55 level: past the boundary
    grad = m.latent.grad
    want = (start - torch.sign(grad)).clamp(m.lo, m.hi)
    clear = grad.abs() > 1e-5                                   # Adam's eps (1e-8) slows only a vanishing gradient
    assert float(clear.float().mean()) > 0.99
    assert torch.equal(m.levels()[clear], want[clear])
    assert float((m.levels() != start).float().mean()) > 0.8


# L8: the step law, the end-state rule, the c law

def test_the_step_law_gives_the_four_values_of_the_plan_and_its_bounds():
    want = {(3400, 0.05): 0.0014, (3400, 0.14): 0.0039, (1400, 0.05): 0.0022, (1400, 0.14): 0.0061}
    for (n, walk), lr in want.items():
        got = kd.latent_lr(n, walk)
        assert round(got, 4) == lr and got == pytest.approx(walk / math.sqrt(0.375 * n), rel=1e-12)
    assert kd.latent_lr(1, 0.05) == constants.LKD_LR_MAX == 0.02
    assert kd.latent_lr(10 ** 9, 0.05) == constants.LKD_LR_MIN == 0.00001
    assert constants.LKD_WALK == 0.125 and kd.latent_lr(3400) == kd.latent_lr(3400, 0.125)
    t = (np.arange(100000) + 0.5) / 100000                     # 0.375: the mean square of the round's cosine to zero
    assert float(np.mean((0.5 * (1 + np.cos(np.pi * t))) ** 2)) == pytest.approx(0.375, abs=1e-9)


@pytest.mark.parametrize("prices,kept", [
    ([(0, 1.050), (100, 1.040), (200, 1.030)], 200),                     # 1 the final state is the lowest
    ([(0, 1.050), (100, 1.028), (200, 1.030)], 200),                     # 2 an earlier one is lower by less than the edge
    ([(0, 1.050), (100, 1.025), (200, 1.030)], 100),                     # 3 ... by more than the edge: that one
    ([(0, 1.050), (100, 1.025), (150, 1.020), (200, 1.030)], 150),       # 4 two are: the lowest
    ([(0, 1.020), (100, 1.020), (200, 1.030)], 0),                       # 5 a tie: the earliest
    ([(0, 1.050), (100, 1.040), (200, math.inf)], 100),                  # 6 a final state that is not finite
    ([(0, math.nan), (100, math.inf), (200, 1.030)], 200),               # no earlier finite snapshot
    ([(0, 1.030)], 0),                                                   # no step taken
])
def test_the_end_state_rule(prices, kept):
    assert constants.LKD_SNAPSHOT_EDGE == 0.004
    assert kd.kept_state(prices, constants.LKD_SNAPSHOT_EDGE) == kept


def law(anchor_c, anchor_e, p, e_target, f_hat, c_s, under):
    """Lock 5.3 written out again, independently of latentkd.source_c."""
    e_pre = min(e_target / (1.0 - f_hat), 0.12)
    c = max(anchor_c * (e_pre / anchor_e) ** (1.0 / p), 1.075 * c_s)
    if under and c <= 1.02 * max(under):
        c = math.nextafter(1.02 * max(under), math.inf)
    return c, e_pre


def test_the_c_law_of_one_round():
    c_s, e_s, p = 4.046e-05, 0.03468, recovery.fit_exponent([(c, r) for c, r in POINTS])
    assert p is not None
    for e_target, f_hat, under in ((0.03, 0.5, []), (0.03, 0.88, []), (0.004, 0.5, []), (0.05, 0.6, []),
                                   (0.03, 0.5, [6e-05]), (0.03, -0.4, [])):
        got = latentkd.source_c(c_s, e_s, p, e_target, f_hat, c_s, under)
        assert got == pytest.approx(law(c_s, e_s, p, e_target, f_hat, c_s, under), rel=1e-12), (e_target, f_hat)
    c, e_pre = latentkd.source_c(c_s, e_s, p, 0.05, 0.6, c_s, [])
    assert e_pre == 0.12 and c == pytest.approx(c_s * (0.12 / e_s) ** (1 / p))           # the source cap binds
    c, _ = latentkd.source_c(c_s, e_s, p, 0.004, 0.5, c_s, [])
    assert c == pytest.approx(1.075 * c_s)                                                # at least x1.075 the gptq c
    c, _ = latentkd.source_c(c_s, e_s, p, 0.03, 0.5, c_s, [1.0])
    assert c > 1.02 and c == math.nextafter(1.02, math.inf)                               # never <= 1.02 x an under round
    assert latentkd.recovery_of(1.10, 1.04) == pytest.approx(0.6) and math.isnan(latentkd.recovery_of(0.99, 0.98))
    assert latentkd.recovery_of(1.10, 1.12) == pytest.approx(-0.2)                         # not clamped


def gptq_state(ready, tmp_path, points=POINTS, memorised=True):
    """The staged mini task with a published gptq winner at the last point and the trials of `points`."""
    task, ms, prepared, state, pub = staged(ready, tmp_path, memorised=memorised)
    task = dataclasses.replace(task, target=SimpleNamespace(knee=KNEE, penalty_curvature=CURV, reference_loss=1.0))
    c_s, r_s = points[-1]
    best = measure.Candidate(c=c_s, alloc=alloc.DEFAULT, summary=None, ratio=Ratio(r_s, SE, 100), priced=r_s + 0.003,
                             bytes=10 ** 6, score=1e6, note=f"gptq c={c_s:.4g}", published=True)
    state.best, state.candidates = best, [best]
    state.trials = {alloc.DEFAULT: [Trial(c, r, r, 1e9) for c, r in points]}
    return task, ms, prepared, state, pub


class FakeTime:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def fake_measurer(state, ft, measure_s=5.0, publish_s=3.0, longest=None):
    """The gptq stage's measurer with the clock moved by the given seconds; every candidate is published."""
    def measurer(summary, c, alloc_, seconds, tag="gptq", publish=True):
        ft.now += measure_s
        measurer.longest["measure"] = max(measurer.longest["measure"], measure_s)
        measurer.longest["evaluate"] = max(measurer.longest["evaluate"], seconds + measure_s)
        cand = measure.Candidate(c=c, alloc=alloc_, summary=summary, ratio=Ratio(1.03, SE, 100), priced=1.033,
                                 bytes=10 ** 6, score=1e6 - len(state.candidates), note=f"{tag} c={c:.4g}",
                                 published=True)
        ft.now += publish_s
        measurer.longest["publish"] = max(measurer.longest["publish"], publish_s)
        measurer.calls.append((tag, c))
        state.candidates.append(cand)
        route._keep_best(state)
        return cand
    measurer.longest = dict(longest or {"evaluate": 20.0, "measure": measure_s, "publish": publish_s})
    measurer.calls = []
    measurer.regime = "memorised"
    return measurer


def fake_rounds(ready, tmp_path, monkeypatch, outcomes, extra=0.0, remaining=4000.0, capped=True, used=0.3):
    """run_latent_rounds with the rounds faked: round n reports (r_pre, r_post) = outcomes[n - 1] and spends `used` of its
    budget (all of it when not capped). Returns (c of every quantisation, log lines, candidates)."""
    monkeypatch.setattr(constants, "LKD_EVAL_GAP_EXTRA", extra)
    task, ms, prepared, state, pub = gptq_state(ready, tmp_path)
    ft = FakeTime()
    clock = Clock((remaining + constants.EXIT_RESERVE_SECONDS) / 3600.0, started_at=0.0, now=ft)
    cs, lines = [], []

    def quantise_for_kd(st, ms_, c, alloc_, keep_residual=False):
        assert keep_residual and alloc_ == alloc.DEFAULT
        cs.append(c)
        ft.now += 10.0
        return {}

    def run_kd(st, ms_, prepared_, tensors, teacher, regime, clock_, log, *, budget_seconds, on_plan, train_levels,
               rows, max_epochs, walk, on_step=None, **k):
        assert train_levels and rows == constants.LKD_ROWS and max_epochs == constants.LKD_MAX_EPOCHS
        r_pre, r_post = outcomes[len(cs) - 1]
        on_plan(kd.latent_lr(1000, walk), 1000)
        spent = budget_seconds * (used if capped else 1.0)
        ft.now += spent
        return kd.KdResult(summary=None, steps=1000, skipped=0, price_before=r_pre, price_after=r_post, kept_step=1000,
                           seconds=spent, r_before=r_pre, r_after=r_post, moved=1.0, capped=capped)
    monkeypatch.setattr(route, "quantise_for_kd", quantise_for_kd)
    monkeypatch.setattr(kd, "run_kd", run_kd)
    measurer = fake_measurer(state, ft)
    out = latentkd.run_latent_rounds(task, ms, pub, clock, prepared, state, "memorised", lines.append, measurer=measurer)
    return cs, lines, out, clock


def test_the_c_law_across_rounds_re_anchors_refits_and_respects_the_under_rule(ready, tmp_path, monkeypatch):
    outcomes = [(1.0700, 1.0300), (1.0650, 1.0350), (1.0800, 1.0420)]
    for extra in (0.0, 0.003, 0.006, 0.008):
        monkeypatch.setattr(constants, "LKD_MAX_ROUNDS", 3)
        cs, lines, out, clock = fake_rounds(ready, tmp_path / f"x{extra}", monkeypatch, outcomes, extra=extra)
        assert len(cs) == 3 and len(out) == 3
        z = price_z("memorised")
        e_target = rounds.aim_target(rounds.round_target(KNEE, CURV, SE, z), KNEE) - extra
        pts = [(c, r) for c, r in POINTS]
        c_s, e_s = POINTS[-1][0], POINTS[-1][1] - 1.0
        anchor_c, anchor_e, p = c_s, e_s, recovery.fit_exponent(pts)
        measured, under = [], []
        for n, ((r_pre, r_post), c_got) in enumerate(zip(outcomes, cs), start=1):
            f_hat = min(0.88, (0.5 * 0.5 + sum(measured)) / (0.5 + len(measured)))
            c_want, _ = law(anchor_c, anchor_e, p, e_target, f_hat, c_s, under)
            assert c_got == pytest.approx(c_want, rel=1e-12), (extra, n)
            plan = [l for l in lines if l.startswith(f"lkd round {n}: c=")]
            assert plan == [f"lkd round {n}: c={c_got:.4g} e_target={e_target:.5f} f_hat={f_hat:.4f} "
                            f"lr={kd.latent_lr(1000, 0.125):.6g} steps=1000"]
            f = 1 - (r_post - 1) / (r_pre - 1)
            done = [l for l in lines if l.startswith(f"lkd round {n} done: ")]
            assert done == [f"lkd round {n} done: r_pre={r_pre:.5f} r_post={r_post:.5f} f={f:.4f} moved=1.000% "
                            f"kept_step=1000"]
            measured.append(f)
            if r_post - 1 <= e_target:
                under.append(c_got)
            pts.append((c_got, r_pre))
            p = recovery.fit_exponent(pts) or p
            anchor_c, anchor_e = c_got, r_pre - 1
        assert lines[-2].startswith("lkd: rounds done after round 3: 3 rounds, the most a stage runs; ")
        assert lines[-2].endswith("s unused") and lines[-1].startswith("qc: final: c=")
    monkeypatch.setattr(constants, "LKD_MAX_ROUNDS", 1)
    lows = [fake_rounds(ready, tmp_path / f"y{e}", monkeypatch, outcomes[:1], extra=e)[0][0] for e in (0.0, 0.006)]
    assert lows[1] < lows[0]                                     # the eval-gap extra aims finer


def test_an_under_round_is_never_followed_at_or_below_1_02_its_c(ready, tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "LKD_MAX_ROUNDS", 2)
    # round 1 lands far under its target from a high r_pre (f = 0.95): the law alone would aim round 2 finer than round 1
    cs, lines, out, clock = fake_rounds(ready, tmp_path, monkeypatch, [(1.20, 1.01), (1.05, 1.03)])
    assert len(cs) == 2 and cs[1] == math.nextafter(1.02 * cs[0], math.inf)


def test_rounds_after_the_second_run_only_after_an_early_end_with_300s_left(ready, tmp_path, monkeypatch):
    six = [(1.07, 1.03)] * 6
    cs, lines, out, clock = fake_rounds(ready, tmp_path / "a", monkeypatch, six, capped=False)
    if constants.LKD_FIRST_SHARE >= 1.0:            # round 1 had all the time but the reserve: no second round
        assert len(cs) == 1 and any(l.startswith("lkd: rounds done after round 1: ") and
                                    "s are kept for the end of a round" in l for l in lines)
    else:
        assert len(cs) == 2 and any("lkd: rounds done after round 2: round 2 had the time that was left" in l
                                    for l in lines)
    cs, lines, out, clock = fake_rounds(ready, tmp_path / "b", monkeypatch, six, capped=True, used=0.05)
    assert len(cs) == 6 and any("lkd: rounds done after round 6: 6 rounds, the most a stage runs" in l for l in lines)
    cs, lines, out, clock = fake_rounds(ready, tmp_path / "c", monkeypatch, six, capped=True, used=0.97,
                                        remaining=1500.0)
    assert len(cs) == 2 and any("the epoch cap ended round 2 early with" in l and "under 300s" in l for l in lines)


def test_the_first_round_takes_0_45_of_the_time_left_and_the_second_the_rest(ready, tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "LKD_MAX_ROUNDS", 2)
    cs, lines, out, clock = fake_rounds(ready, tmp_path, monkeypatch, [(1.07, 1.03)] * 2, capped=False)
    budgets = [l for l in lines if " budget " in l and l.startswith("lkd round ")]
    share = constants.LKD_FIRST_SHARE
    b1 = float(budgets[0].split(" budget ")[1].split("s")[0])
    left1 = float(budgets[0].split(" of ")[1].split("s")[0])
    kept1 = float(budgets[0].split("(")[1].split("s")[0])
    assert b1 == pytest.approx(min(share * 4000.0, left1 - kept1), abs=0.05)
    if share >= 1.0:                                 # the first round has all the time: no second round
        assert len(budgets) == 1 and clock.remaining() >= 0
        return
    left2 = float(budgets[1].split(" of ")[1].split("s")[0])
    kept2 = float(budgets[1].split("(")[1].split("s")[0])
    b2 = float(budgets[1].split(" budget ")[1].split("s")[0])
    assert b2 == pytest.approx(left2 - kept2, abs=0.11) and kept2 == pytest.approx(2.0 * (5.0 + 3.0))
    assert clock.remaining() >= 0 and clock.exit_time() - clock._now() >= kept2 - 8.0 - 1e-6


# the armed condition

def test_the_armed_condition_names_why_it_is_off(ready, tmp_path, monkeypatch):
    task, ms, prepared, state, pub = gptq_state(ready, tmp_path)
    long = Clock(1.0)
    lines = []
    assert latentkd.armed(task, ms, prepared, state, long, lines.append) == (True, "") and lines == ["lkd: armed"]

    def why(**changes):
        st = dataclasses.replace(state, **changes.pop("state", {}))
        out = []
        on, reason = latentkd.armed(task, ms, changes.get("prepared", prepared), st, changes.get("clock", long), out.append)
        assert not on and out == [f"lkd: not armed: {reason}"]
        return reason
    monkeypatch.setenv("QT_ABLATE", "latent_kd"); ablate.reset()
    assert why() == "ablation latent_kd"
    monkeypatch.delenv("QT_ABLATE"); ablate.reset()
    normal = dataclasses.replace(prepared, regime=Regime(0.95, 0.5, False))
    assert why(prepared=normal).startswith("calibration ratio 0.950 is not below 0.9")
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 1000)
    assert why().endswith("labelled train rows, at least 1000 are needed")
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 16)
    assert why(state={"candidates": []}) == "no published gptq candidate with a measured ratio"
    blockap_only = dataclasses.replace(state.best, note="blockap c=1")
    assert why(state={"candidates": [blockap_only]}) == "no published gptq candidate with a measured ratio"
    assert why(state={"trials": {alloc.DEFAULT: [Trial(4e-5, 1.03, 1.03, 1e9)]}}).startswith("no usable fit: fewer than 2")
    assert why(clock=Clock(599.0 / 3600 + constants.EXIT_RESERVE_SECONDS / 3600)).endswith("at least 600s are needed")
    from src.core import resources
    teacher = sum(p.numel() * p.element_size() for p in state.teacher.parameters())
    need = latentkd.memory_need(ms, state.teacher)
    latents = sum(l.out_features * l.in_features for l in ms.linears if l.layer is not None)
    assert need == 16 * latents + teacher + 4 * 2 ** 30
    monkeypatch.setattr(resources, "gpu_free_bytes", lambda i: int(need / 0.8) - 100)
    assert "GiB needed, more than 80% of the" in why()
    monkeypatch.setattr(resources, "gpu_free_bytes", lambda i: int(need / 0.8) + 100)
    assert latentkd.armed(task, ms, prepared, state, long, lambda l: None)[0]
    monkeypatch.setattr(resources, "gpu_free_bytes", lambda i: None)                     # no GPU: the memory gate passes
    assert latentkd.armed(task, ms, prepared, state, long, lambda l: None)[0]


def test_the_stage_reads_the_gptq_stages_winner_and_points(ready, tmp_path):
    task, ms, prepared, state, pub = gptq_state(ready, tmp_path)
    assert latentkd.gptq_winner(state) is state.best
    assert latentkd.gptq_points(state, state.best.alloc) == [(t.c, t.r) for t in state.trials[state.best.alloc]]
    assert len(latentkd.gptq_points(state, state.best.alloc)) == len(POINTS)


# a latent round on the mini model

def tensors_at(state, ms, c):
    return route.quantise_for_kd(state, ms, c, alloc.DEFAULT, keep_residual=True)


def clock_for(seconds_per_step=1.0, hours=1.0):
    t = {"now": 0.0}
    return Clock(hours, started_at=0.0, now=lambda: t["now"]), (lambda step: t.__setitem__("now", t["now"] + seconds_per_step))


def test_a_latent_round_trains_the_levels_only_and_keeps_the_decoder_invariant(ready):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms) * 30                                   # coarse enough that there is something to recover
    clock, tick = clock_for()
    tensors = tensors_at(state, ms, c)
    start = {n: q.levels.clone() for n, q in tensors.items()}
    scales = {n: (q.row_scale.clone(), q.col_scale.clone()) for n, q in tensors.items()}
    assert all(q.residual is not None for n, q in tensors.items() if n != ms.embed_name and ".layers." in n)
    teacher_bits = {n: measure.student_bits(state.teacher, ms, n).copy() for n in tensors}
    plans, out = [], []
    res = kd.run_kd(state, ms, prepared, tensors, state.teacher, "memorised", clock, out.append, budget_seconds=400.0,
                    token_budget=256, on_step=tick, train_levels=True, steps=30, walk=0.14,
                    on_plan=lambda lr, steps: plans.append((lr, steps)))
    assert res is not None and res.steps == 30 and plans == [(kd.latent_lr(30, 0.14), 30)] and len(res.kl) == 30
    # the movement follows LKD_START_RESIDUAL: from level + residual some latents start next to a rounding boundary and
    # levels move; from the level itself every latent is half a level from one, further than 30 steps at a rate of at
    # most LKD_LR_MAX reliably go (that start has its own test: a flip after 0.5 / lr steps)
    moves = constants.LKD_START_RESIDUAL != 0.0
    assert (0 < res.moved < 100 if moves else 0 <= res.moved < 100)
    assert math.isfinite(res.r_before) and math.isfinite(res.r_after)
    assert res.kept_step in {30} | {30 * k // 4 for k in range(0, 4)} and not res.capped
    coded_ = res.summary.coded
    assert set(coded_) == set(tensors) and {cd.scale_dtype for cd in coded_.values()} == {"BF16"}
    block = {n for n in coded_ if ".layers." in n}
    assert block and ms.embed_name not in block
    for name, cd in coded_.items():                              # student weight = the decoder's reconstruction
        assert np.array_equal(measure.student_bits(state.student, ms, name),
                              container.reconstruct_bits(cd.levels, cd.row_scale, cd.col_scale)), name
        rs, cs = scales[name]                                    # the scales never move
        assert np.array_equal(cd.row_scale, rs.numpy()) and np.array_equal(cd.col_scale, cs.numpy()), name
        lv = torch.from_numpy(np.asarray(cd.levels)).to(torch.int64)
        s = start[name].to(torch.int64)
        assert int(lv.min()) >= int(s.min()) and int(lv.max()) <= int(s.max()), name     # inside the starting range
        if name not in block:
            assert torch.equal(lv, s), name                      # embedding and head are frozen
    assert any(not torch.equal(torch.from_numpy(np.asarray(coded_[n].levels)).to(torch.int64),
                               start[n].to(torch.int64)) for n in block) or not moves
    assert not any(isinstance(m, kd.LatentLinear) for m in state.student.modules())
    assert all(np.array_equal(measure.student_bits(state.teacher, ms, n), b) for n, b in teacher_bits.items())
    text = "\n".join(out)
    assert "qc: lkd: the teacher teaches" in text and "qc.e2e: lkd snapshot at step 0:" in text and "kept step" in text


def test_a_round_that_only_gets_worse_keeps_its_start(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms) * 30
    # on this random mini model a state further from the teacher can still price lower (its quantised trials land
    # under r = 1), so the sabotage is in the price: every snapshot after step 0 prices 10 worse per snapshot, while
    # the steps throw the levels to their bounds
    real_priced, calls = kd.priced, []

    def climbing(measured, regime):
        calls.append(1)
        return real_priced(measured, regime) + 10.0 * (len(calls) - 1)
    monkeypatch.setattr(kd, "priced", climbing)
    monkeypatch.setattr(constants, "LKD_LR_MAX", 60.0)
    clock, tick = clock_for()
    tensors = tensors_at(state, ms, c)
    start = {n: q.levels.clone() for n, q in tensors.items()}
    res = kd.run_kd(state, ms, prepared, tensors, state.teacher, "memorised", clock, lambda l: None,
                    budget_seconds=400.0, token_budget=256, on_step=tick, train_levels=True, steps=24, walk=1e6)
    assert res is not None and res.kept_step == 0 and res.r_after == res.r_before and res.moved == 0.0
    for name, cd in res.summary.coded.items():
        assert torch.equal(torch.from_numpy(np.asarray(cd.levels)).to(torch.int64), start[name].to(torch.int64))


def test_a_latent_round_without_time_or_rows_is_skipped(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms) * 30
    clock, tick = clock_for(); out = []
    assert kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "memorised", clock, out.append,
                     budget_seconds=1.0, token_budget=256, on_step=tick, train_levels=True) is None
    assert any("qc.e2e: lkd skipped:" in l for l in out)
    assert not any(isinstance(m, kd.LatentLinear) for m in state.student.modules())
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 10 ** 6); out = []
    assert kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "memorised", clock, out.append,
                     budget_seconds=400.0, token_budget=256, on_step=tick, train_levels=True) is None
    assert any("lkd skipped" in l and "at least 1000000" in l for l in out)


def test_the_epoch_cap_ends_a_round_early_and_says_so(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms) * 30
    clock, tick = clock_for(seconds_per_step=0.001)                      # loose time: the epoch cap is what binds
    res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "memorised", clock, lambda l: None,
                    budget_seconds=400.0, token_budget=256, on_step=tick, train_levels=True, max_epochs=1, rows=64)
    assert res is not None and res.capped and 1 <= res.steps <= 20


def test_a_failing_memory_reader_only_skips_its_diagnostic_lines(ready, tmp_path, monkeypatch):
    """The diagnostic lines of a latent round (kl, moved, Adam, tail) all print with the memory reader working, none
    skipped; when the reader raises, the lines that carry memory become `lkd diag skipped`, the round and the stage
    complete, and no line carries a run-legality marker."""
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms) * 30

    def round_lines() -> list[str]:
        clock, tick = clock_for()
        out = []
        res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "memorised", clock, out.append,
                        budget_seconds=400.0, token_budget=256, on_step=tick, train_levels=True, steps=30, walk=0.14)
        assert res is not None and res.steps == 30 and res.summary is not None and math.isfinite(res.moved)
        assert not any(isinstance(m, kd.LatentLinear) for m in state.student.modules())
        assert not any(mk in line for line in out for mk in MARKERS)
        return out
    out = round_lines()
    assert not any("lkd diag skipped" in line for line in out)
    for want in ("qc.e2e: lkd step 1/None: kl ", "qc.e2e: lkd step 5/30: kl ", "qc.e2e: lkd step 25/30: kl ",
                 "qc.e2e: lkd moved at step 5: ", "qc.e2e: lkd moved at step 10: ", "qc.e2e: lkd moved at step 30: ",
                 "qc.e2e: lkd adam at step 25: mean|u| ", "qc.e2e: lkd adam at step 30: mean|u| ",
                 "qc.e2e: lkd tail: begins (rss ", "qc.e2e: lkd tail: summary ", "qc.e2e: lkd tail: moved ",
                 "qc.e2e: lkd tail: install "):
        assert any(line.startswith(want) for line in out), want

    def broken():
        raise RuntimeError("injected into the memory reader")
    monkeypatch.setattr(kd, "memory_line", broken)
    out = round_lines()
    assert [line for line in out if "lkd diag skipped" in line] == [
        f"qc.e2e: lkd diag skipped: {what}: RuntimeError" for what in ("tail begins", "tail summary", "tail install")]
    assert any(line.startswith("qc.e2e: lkd tail: moved ") for line in out)
    assert any(line.startswith("qc.e2e: lkd moved at step 5: ") for line in out)
    monkeypatch.setattr(constants, "LKD_MAX_ROUNDS", 2)
    cs, stage, done, clock = fake_rounds(ready, tmp_path, monkeypatch, [(1.07, 1.03)] * 2)
    assert len(done) == 2 and any(line.startswith("lkd: rounds done after round 2: ") for line in stage)
    assert [line for line in stage if "lkd diag skipped" in line] == [
        f"qc.e2e: lkd diag skipped: round {what}: RuntimeError" for _ in (1, 2) for what in ("memory", "post")]
    assert not any(mk in line for line in stage for mk in MARKERS)
    for n in (1, 2):                                             # the settings of the round, once a round
        assert [line for line in stage if line.startswith(f"lkd round {n}: start residual ")] == [
            f"lkd round {n}: start residual {constants.LKD_START_RESIDUAL}, first share {constants.LKD_FIRST_SHARE}, "
            f"walk {constants.LKD_WALK}, lr bounds {constants.LKD_LR_MIN}..{constants.LKD_LR_MAX}"]


def test_a_latent_round_lets_go_of_its_modules_and_levels_without_the_cycle_collector(ready, monkeypatch):
    """Once run_kd returns and the caller drops `tensors`, no LatentLinear module (float32 latents) and no level tensor
    of the round is alive with the cycle collector off: reference counting alone frees them before the next round."""
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms) * 30
    made = []
    init = kd.LatentLinear.__init__

    def spy(self, *a, **k):
        init(self, *a, **k)
        made.append(weakref.ref(self))
    monkeypatch.setattr(kd.LatentLinear, "__init__", spy)
    tensors = tensors_at(state, ms, c)
    levels = [weakref.ref(q.levels) for q in tensors.values()]
    clock, tick = clock_for()
    gc.collect()
    gc.disable()
    try:
        res = kd.run_kd(state, ms, prepared, tensors, state.teacher, "memorised", clock, lambda line: None,
                        budget_seconds=400.0, token_budget=256, on_step=tick, train_levels=True, steps=30, walk=0.14)
        assert res is not None and res.steps == 30
        del tensors
        alive = (sum(r() is not None for r in made), sum(r() is not None for r in levels))
    finally:
        gc.enable()
    assert len(made) > 0 and len(levels) > 0 and alive == (0, 0), alive


# L5: the stage under a fake clock

def l5_schedule(rng: random.Random) -> dict:
    return {"remaining": rng.uniform(600.0, 4000.0), "step": rng.uniform(0.5, 8.0), "eval": rng.uniform(2.0, 40.0),
            "quantise": rng.uniform(2.0, 60.0), "measure": rng.uniform(2.0, 40.0), "publish": rng.uniform(1.0, 30.0),
            "epochs": rng.choice([1, 2, 12]), "rows": rng.choice([32, 64]), "seed": rng.randrange(10 ** 6),
            "gptq_measure": rng.uniform(2.0, 40.0), "gptq_publish": rng.uniform(1.0, 30.0)}


def run_schedule(ready, tmp_path, monkeypatch, s: dict):
    """The real stage (real quantisation and rounds on the mini model) under a fake clock that the schedule moves:
    every step, evaluation, quantisation, measurement and publication costs its seconds x U(0.8, 1.2)."""
    monkeypatch.setattr(constants, "LKD_MAX_EPOCHS", s["epochs"])
    monkeypatch.setattr(constants, "LKD_ROWS", s["rows"])
    monkeypatch.setattr(constants, "KD_TOKENS_PER_STEP", 256)
    task, ms, prepared, state, pub = gptq_state(ready, tmp_path)
    c0 = free_c(state, ms) * 30
    scaled = [(c * c0 / POINTS[-1][0], r) for c, r in POINTS]          # the c1f46a95 points, moved to this model's c
    state.trials = {alloc.DEFAULT: [Trial(c, r, r, 1e9) for c, r in scaled]}
    state.best = dataclasses.replace(state.best, c=c0)
    state.candidates = [state.best]
    rng = random.Random(s["seed"])
    ft = FakeTime()
    clock = Clock((s["remaining"] + constants.EXIT_RESERVE_SECONDS) / 3600.0, started_at=0.0, now=ft)

    def spend(key) -> float:
        seconds = s[key] * rng.uniform(0.8, 1.2)
        ft.now += seconds
        return seconds

    real_quantise, real_losses = route.quantise_for_kd, kd.example_losses

    def quantise_for_kd(*a, **k):
        spend("quantise")
        return real_quantise(*a, **k)

    def example_losses(*a, **k):
        spend("eval")
        return real_losses(*a, **k)
    monkeypatch.setattr(route, "quantise_for_kd", quantise_for_kd)
    monkeypatch.setattr(kd, "example_losses", example_losses)
    longest = {"evaluate": s["gptq_measure"] + 5.0, "measure": s["gptq_measure"], "publish": s["gptq_publish"]}

    def measurer(summary, c, alloc_, seconds, tag="gptq", publish=True):
        m = spend("measure")
        longest["measure"] = max(longest["measure"], m)
        longest["evaluate"] = max(longest["evaluate"], seconds + m)
        longest["publish"] = max(longest["publish"], spend("publish"))
        cand = measure.Candidate(c=c, alloc=alloc_, summary=summary, ratio=Ratio(1.03, SE, 100), priced=1.033,
                                 bytes=10 ** 6, score=1e6 - len(state.candidates), note=f"{tag} c={c:.4g}",
                                 published=True)
        state.candidates.append(cand)
        route._keep_best(state)
        return cand
    measurer.longest, measurer.regime = longest, "memorised"
    lines = []
    start_left = clock.remaining()
    latentkd.run_latent_rounds(task, ms, pub, clock, prepared, state, "memorised", lines.append, measurer=measurer,
                               on_step=lambda n: spend("step"))
    return lines, clock, ft, start_left


def check_schedule(lines, clock, ft, start_left, s) -> list[str]:
    """What L5 asks of one schedule; returns the failures."""
    bad = []
    if clock.exit_time() - ft.now < 0:
        bad.append(f"ran {ft.now - clock.exit_time():.1f}s into the exit reserve")
    closing = [l for l in lines if l.startswith("lkd: rounds done after round ")]
    if len(closing) != 1 or not closing[0].endswith("s unused"):
        bad.append(f"closing lines {closing}")
    budgets = [l for l in lines if l.startswith("lkd round ") and " budget " in l]
    for n, line in enumerate(budgets, start=1):
        budget = float(line.split(" budget ")[1].split("s")[0])
        left = float(line.split(" of ")[1].split("s")[0])
        kept = float(line.split("(")[1].split("s")[0])
        want = min(constants.LKD_FIRST_SHARE * start_left, left - kept) if n == 1 else left - kept
        if abs(budget - want) > 0.15 + (0.45 * 0.05 if n == 1 else 0.0):
            bad.append(f"round {n} budget {budget} wanted {want:.1f}")
    if len(budgets) > constants.LKD_MAX_ROUNDS:
        bad.append(f"{len(budgets)} rounds")
    return bad


L5_SCHEDULES = int(os.environ.get("LKD_L5_SCHEDULES", "10"))


def test_the_stage_always_returns_inside_the_clock(ready, tmp_path, monkeypatch):
    rng = random.Random(int(os.environ.get("LKD_L5_SEED", "1214")))
    failures, rounds_seen = [], []
    for i in range(L5_SCHEDULES):
        s = l5_schedule(rng)
        with monkeypatch.context() as m:
            lines, clock, ft, start_left = run_schedule(ready, tmp_path / str(i), m, s)
        bad = check_schedule(lines, clock, ft, start_left, s)
        rounds_seen.append(sum(l.startswith("lkd round ") and " budget " in l for l in lines))
        if bad:
            failures.append((i, s, bad))
    print(f"L5 schedules {L5_SCHEDULES} failures {len(failures)} rounds {rounds_seen}")
    assert not failures, failures
