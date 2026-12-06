"""C5 as RESCOPE-1 5.1 builds it: the liger window only around the steps of train_block, behind a gap gate; the held-out
mse, the targets and the advances run in the original forward. Needs CUDA (the A40 pod)."""
import contextlib
import math

import pytest
import torch

from src.core import ablate, blocktrain, constants, kernels
from src.core.model import set_module
from src.freeform import alloc, blockap, sic
from src.freeform.gridlinear import GridLinear
from tests.test_ff_collect import free_c
from tests.test_ff_speed import block0, data, ready          # fixtures: task/ms/state, round data, one block's inputs
from tests.test_kernels import TYPES, clean_of_liger, ids_of, items_of, tiny

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="liger needs CUDA")


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.delenv("QT_ABLATE", raising=False)
    ablate.reset()
    kernels.reset()
    yield
    ablate.reset()
    kernels.reset()


def switch(monkeypatch, value):
    monkeypatch.setenv("QT_ABLATE", value)
    ablate.reset()


# ---- parity of the latent gradients, GridLinear student under autocast, the six model types

@pytest.mark.parametrize("model_type", list(TYPES))
def test_latent_gradients_with_liger_match_the_original_forward(model_type):
    model, ids = tiny(model_type), ids_of()
    block, hidden, kwargs = items_of(model, ids)[0]
    with torch.no_grad():
        target = blocktrain.forward(block, hidden, kwargs, torch.bfloat16).float()
    names = [n for n, m in block.named_modules() if isinstance(m, torch.nn.Linear)]
    linears = {n: block.get_submodule(n) for n in names}
    grids = {}
    for n in names:
        w = linears[n].weight.detach().float()
        row = 0.25 * w.pow(2).mean(1).sqrt().clamp_min(1e-8)
        grids[n] = GridLinear(sic.round_only(w, row, torch.ones(w.shape[1], device=w.device), keep_residual=True), linears[n].bias)
        set_module(block, n, grids[n])
    latent_ids = {id(g.latent) for g in grids.values()}
    for p in block.parameters():
        if id(p) not in latent_ids and p.is_floating_point():
            p.data = p.data.float()
    latents = [grids[n].latent for n in names]

    def grad(window):
        for p in latents:
            p.grad = None
        with window:
            out = blocktrain.student_forward(block, hidden, kwargs, True).float()
            torch.nn.functional.mse_loss(out, target).backward()
        return torch.cat([p.grad.flatten().float() for p in latents])

    g0 = grad(contextlib.nullcontext())
    g1 = grad(kernels.liger_window([model], True))
    cos = float(torch.nn.functional.cosine_similarity(g0, g1, dim=0))
    print(f"{model_type}: latent gradient cosine liger vs original {cos:.6f}")
    assert torch.isfinite(g1).all() and cos >= 0.999
    clean_of_liger(model)


# ---- the gap gate: on and off

def _window(state, log):
    return lambda: kernels.liger_window([state.student], True, log)


def _train(block0, data, state, window, seed=0):
    ms, s_block, t_block, fp_in, q_in, quant = block0
    g = torch.Generator().manual_seed(seed)
    kw = data.calls.kwargs[0]
    targets = fp_in.clone()
    blocktrain.advance_teacher(t_block, targets, kw, 4 * constants.FF_BLOCKAP_ROWS_PER_STEP)
    return blockap.train_block(s_block, None, quant, None, q_in, data.train_rows, data.held_rows, kw, steps=30, lr=1e-4,
                               generator=g, amp=data.amp, targets=targets, step_window=window)


def _sha(final):
    return {n: q.levels.detach().cpu().numpy().tobytes() for n, q in final.items()}


def test_the_gate_opens_the_window_when_the_gap_is_small(ready, data, block0, monkeypatch):
    state = ready[3]
    lines = []
    monkeypatch.setattr(constants, "LIGER_MAX_GAP", 1.0)
    entered = []
    real = kernels.liger_window

    def counting(models, on, log=lambda s: None):
        entered.append(1)
        return real(models, on, log)
    monkeypatch.setattr(kernels, "liger_window", counting)
    final, res = _train(block0, data, state, _window(state, lines.append))
    print("gap ratio", res.liger_gap, "liger", res.liger)
    assert res.liger and math.isfinite(res.liger_gap) and res.liger_gap <= 1.0
    assert len(entered) == 2                         # one for the gate, one for the steps
    assert math.isfinite(res.mse_after) and res.mse_after <= res.mse_before
    clean_of_liger(state.student)


def test_a_gap_forced_large_takes_the_original_path_bit_for_bit(ready, data, block0, monkeypatch):
    state = ready[3]
    base_final, base = _train(block0, data, state, None)
    monkeypatch.setattr(constants, "LIGER_MAX_GAP", 0.0)
    shut_final, shut = _train(block0, data, state, _window(state, lambda s: None))
    assert not shut.liger and math.isfinite(shut.liger_gap) and shut.liger_gap > 0
    assert (shut.mse_before, shut.mse_after) == (base.mse_before, base.mse_after)
    assert _sha(shut_final) == _sha(base_final)


def test_the_held_mse_and_the_advances_run_outside_the_window(ready, data, block0, monkeypatch):
    state = ready[3]
    monkeypatch.setattr(constants, "LIGER_MAX_GAP", 1.0)
    inside = {"now": False}
    real = kernels.liger_window
    import contextlib as cl

    @cl.contextmanager
    def tracked(models, on, log=lambda s: None):
        with real(models, on, log):
            inside["now"] = True
            try:
                yield True
            finally:
                inside["now"] = False
    monkeypatch.setattr(kernels, "liger_window", tracked)
    seen = []
    for name in ("held_mse", "held_mse_to_target"):
        fn = getattr(blockap, name)

        def wrap(*a, _fn=fn, _name=name, **k):
            seen.append((_name, inside["now"]))
            return _fn(*a, **k)
        monkeypatch.setattr(blockap, name, wrap)
    _train(block0, data, state, _window(state, lambda s: None))
    assert seen and not any(flag for _, flag in seen)


# ---- the log lines of run_round and the lab switch

def _round(ready, data, state, steps=20):
    out = []
    ms = ready[1]
    rnd = blockap.run_round(state, ms, data, free_c(state, ms), alloc.DEFAULT, steps=steps, lr=1e-4, log=out.append)
    return rnd, out


def test_run_round_logs_the_layers_where_the_gate_shut_and_the_count(ready, data, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    out0 = []
    d = blockap.prepare_rounds(state, ms, prepared, seq_tokens=64, log=out0.append)
    assert kernels.liger_on()
    monkeypatch.setattr(constants, "LIGER_MAX_GAP", 0.0)
    rnd, out = _round(ready, d, state)
    assert sum(l.startswith("qc.speed: liger layer ") and " off: gap " in l and l.endswith(" of held mse") for l in out) == ms.n_layers
    assert f"qc.speed: liger used on 0 of {ms.n_layers} layers" in out
    monkeypatch.setattr(constants, "LIGER_MAX_GAP", 1.0)
    rnd, out = _round(ready, d, state)
    assert f"qc.speed: liger used on {ms.n_layers} of {ms.n_layers} layers" in out
    assert not any(" off: gap " in l for l in out)
    assert all(math.isfinite(r.mse_after) and r.mse_after <= r.mse_before for r in rnd.results)
    clean_of_liger(state.student)
    clean_of_liger(state.teacher)


def test_the_lab_switch_gives_the_speed_branch_bit_for_bit(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    monkeypatch.setattr(constants, "LIGER_MAX_GAP", 1.0)
    switch(monkeypatch, "liger")
    d = blockap.prepare_rounds(state, ms, prepared, seq_tokens=64, log=lambda s: None)
    assert not kernels.liger_on()
    a, out = _round(ready, d, state)
    assert not any("qc.speed: liger" in l for l in out)
    ablate_off = [r.mse_after for r in a.results]
    monkeypatch.delenv("QT_ABLATE")
    ablate.reset()
    monkeypatch.setattr(kernels, "liger_on", lambda: False)             # verdict off by another road: same path
    b, _ = _round(ready, d, state)
    assert ablate_off == [r.mse_after for r in b.results]
