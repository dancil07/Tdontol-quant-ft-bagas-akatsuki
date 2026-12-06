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


# ---- the silent paths the verifier found (V1, V3a, V3b)

def _prepared(ready, monkeypatch, gap=1.0):
    """prepare_rounds with liger on (the verdict is taken here) and the gate forced to open."""
    task, ms, prepared, state, first, lines = ready
    out = []
    d = blockap.prepare_rounds(state, ms, prepared, seq_tokens=64, log=out.append)
    assert kernels.liger_on(), out
    monkeypatch.setattr(constants, "LIGER_MAX_GAP", gap)
    return d, out


def test_v1_without_precomputed_targets_the_teacher_never_runs_inside_the_window(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    d, _ = _prepared(ready, monkeypatch)
    switch(monkeypatch, "teacher_once")                      # targets is None in train_block
    t_blocks = blockap.block_modules(state.teacher, ms)
    inside, entered, teacher_calls = {"now": False}, [], []
    real_window, real_run = kernels.liger_window, blockap.B.run_block

    @contextlib.contextmanager
    def tracked(models, on, log=lambda s: None):
        entered.append(1)
        with real_window(models, on, log):
            inside["now"] = True
            try:
                yield True
            finally:
                inside["now"] = False

    def run(block, *a, **k):
        if any(block is t for t in t_blocks):
            teacher_calls.append(inside["now"])
        return real_run(block, *a, **k)
    monkeypatch.setattr(kernels, "liger_window", tracked)
    monkeypatch.setattr(blockap.B, "run_block", run)
    rnd, out = _round(ready, d, state)
    assert teacher_calls and not any(teacher_calls)          # the teacher ran (per step), never inside a window
    assert not entered                                        # and no window was opened at all: neither for the gate nor the steps
    assert sum(l == f"qc.speed: liger layer {i} off: teacher targets not precomputed" for i in range(1, ms.n_layers + 1)
               for l in out) == ms.n_layers
    assert f"qc.speed: liger used on 0 of {ms.n_layers} layers" in out
    assert all(not r.liger for r in rnd.results)
    clean_of_liger(state.student)


def test_v3a_a_probe_whose_bf16_forward_raises_is_off_with_a_probe_raised_line(monkeypatch):
    model, ids = tiny("llama"), ids_of()
    items = items_of(model, ids)
    before = kernels_logits(model, ids)

    def broken(*a, **k):
        raise RuntimeError("bf16 kernel failed to compile")
    monkeypatch.setattr(kernels, "forward", broken)          # the probe's no-grad bf16 forward (the gate's regime)
    lines = []
    assert kernels.liger_usable(model, items, True, lines.append) is False
    assert lines == ["qc.speed: liger off: probe raised RuntimeError: bf16 kernel failed to compile"]
    assert torch.equal(kernels_logits(model, ids), before)
    clean_of_liger(model)


def kernels_logits(model, ids):
    with torch.no_grad():
        return model(ids).logits.clone()


def test_the_probe_leaves_the_global_generators_alone():
    model, ids = tiny("llama"), ids_of()
    items = items_of(model, ids)
    torch.manual_seed(123)
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    ok, why = kernels.probe_liger(model, items, amp=True)
    assert ok, why
    assert torch.equal(torch.get_rng_state(), cpu) and torch.equal(torch.cuda.get_rng_state(), gpu)


def test_v3b_a_gate_that_raises_shuts_liger_for_the_rest_of_the_run(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    d, _ = _prepared(ready, monkeypatch)
    entered, real_gap, real_window = [], kernels.window_gap, kernels.liger_window
    calls = []

    def once_broken(*a, **k):
        calls.append(1)
        raise RuntimeError("triton compile failed")
    monkeypatch.setattr(kernels, "window_gap", once_broken)

    def counting(models, on, log=lambda s: None):
        entered.append(1)
        return real_window(models, on, log)
    monkeypatch.setattr(kernels, "liger_window", counting)
    rnd, out = _round(ready, d, state)
    assert rnd is not None and len(rnd.results) == ms.n_layers          # the round finished
    assert out.count("qc.speed: liger off: gate raised RuntimeError: triton compile failed") == 1
    assert len(calls) == 1 and not entered                              # the gate was asked once, no window ever opened
    assert not kernels.liger_on() and not kernels.window_allowed()
    assert all(not r.liger for r in rnd.results)
    assert all(math.isfinite(r.mse_after) and r.mse_after <= r.mse_before for r in rnd.results)
    assert f"qc.speed: liger used on 0 of {ms.n_layers} layers" in out
    clean_of_liger(state.student)
    clean_of_liger(state.teacher)


def test_a_residue_error_from_the_gate_is_not_swallowed(ready, data, block0, monkeypatch):
    state = ready[3]

    def residue(*a, **k):
        raise kernels.LigerResidueError("liger window: the model still differs from its snapshot after restore and scrub")
    monkeypatch.setattr(kernels, "window_gap", residue)
    with pytest.raises(RuntimeError, match="still differs"):
        _train(block0, data, state, _window(state, lambda s: None))


# ---- the round-time probe runs inside the liger window (RESCOPE-3): layer_seconds=57.0, steps=12

def _timed_round(ready, data, state, log):
    ms = ready[1]
    return blockap.run_round(state, ms, data, free_c(state, ms), alloc.DEFAULT, steps=12, lr=1e-4, log=log, layer_seconds=57.0)


def _levels(rnd):
    return {n: c.levels.tobytes() for n, c in sorted(rnd.summary.coded.items())}


def test_a_the_probe_and_the_training_call_both_get_the_window_and_the_shared_generator_is_untouched(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    d, _ = _prepared(ready, monkeypatch)                      # gate forced open
    calls, real = [], blockap.train_block

    def spy(*a, **k):
        calls.append((k["steps"], k["step_window"], k["generator"], k["generator"].get_state().clone()))
        return real(*a, **k)
    monkeypatch.setattr(blockap, "train_block", spy)
    rnd, out = None, []
    rnd = _timed_round(ready, d, state, out.append)
    assert rnd is not None and len(calls) == 2 * ms.n_layers                      # a probe and a training call per layer
    for i in range(ms.n_layers):
        probe, train = calls[2 * i], calls[2 * i + 1]
        assert probe[0] == constants.FF_BLOCKAP_TIME_PROBE_STEPS
        assert probe[1] is not None and train[1] is not None
        assert probe[2] is not train[2]                                              # the probe draws from its own generator
    first_train = calls[1]
    assert torch.equal(first_train[3], torch.Generator().manual_seed(0).get_state())  # the probe did not move the shared one
    assert f"qc.speed: liger used on {ms.n_layers} of {ms.n_layers} layers" in out


def test_b_a_closed_gate_is_bit_for_bit_the_lab_switch_under_the_timed_round(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    d, _ = _prepared(ready, monkeypatch, gap=0.0)             # liger on, the gate shut for every block
    closed, out = None, []
    closed = _timed_round(ready, d, state, out.append)
    assert f"qc.speed: liger used on 0 of {ms.n_layers} layers" in out
    switch(monkeypatch, "liger")
    kernels.reset()
    d2 = blockap.prepare_rounds(state, ms, prepared, seq_tokens=64, log=lambda s: None)
    assert not kernels.liger_on()
    off, out2 = None, []
    off = _timed_round(ready, d2, state, out2.append)
    assert not any("qc.speed: liger" in l for l in out2)
    assert [r.mse_after for r in closed.results] == [r.mse_after for r in off.results]
    assert [r.steps for r in closed.results] == [r.steps for r in off.results]
    assert _levels(closed) == _levels(off)


def test_c_a_gate_that_raises_in_the_training_call_ends_liger_for_the_rest_of_the_round(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    d, _ = _prepared(ready, monkeypatch)
    real_gap, real_window = kernels.window_gap, kernels.liger_window
    seen, entered, at_raise = [], [], []

    def flaky(*a, **k):
        seen.append(1)
        if len(seen) == 2:                                   # the probe's gate passed; the training call's gate raises
            at_raise.append(len(entered))
            raise RuntimeError("triton failed after the probe")
        return real_gap(*a, **k)

    def counting(models, on, log=lambda s: None):
        entered.append(1)
        return real_window(models, on, log)
    monkeypatch.setattr(kernels, "window_gap", flaky)
    monkeypatch.setattr(kernels, "liger_window", counting)
    out = []
    rnd = _timed_round(ready, d, state, out.append)
    assert rnd is not None and len(rnd.results) == ms.n_layers
    assert out.count("qc.speed: liger off: gate raised RuntimeError: triton failed after the probe") == 1
    assert len(seen) == 2                                    # no later layer asked the gate
    assert not kernels.liger_on() and not kernels.window_allowed()
    assert all(not r.liger for r in rnd.results)
    assert at_raise and at_raise[0] > 0 and len(entered) == at_raise[0]       # windows were opened before the raise, none after
    clean_of_liger(state.student)
    clean_of_liger(state.teacher)


def test_c_a_residue_error_in_the_training_call_still_rises(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    d, _ = _prepared(ready, monkeypatch)
    real_gap, seen = kernels.window_gap, []

    def flaky(*a, **k):
        seen.append(1)
        if len(seen) == 2:
            raise kernels.LigerResidueError("liger window: the model still differs from its snapshot after restore and scrub")
        return real_gap(*a, **k)
    monkeypatch.setattr(kernels, "window_gap", flaky)
    with pytest.raises(kernels.LigerResidueError):
        _timed_round(ready, d, state, lambda s: None)
