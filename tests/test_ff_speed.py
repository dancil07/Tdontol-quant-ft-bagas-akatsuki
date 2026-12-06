"""Faster block-AP of the freeform track: C1 the teacher once per block, C2 fused AdamW, C3 one division in GridLinear.
The device tests run on CPU and, when there is one, on CUDA; the A40 pod runs both."""
import math

import pytest
import torch

from src.core import ablate, blocks as B, blocktrain, constants
from src.core.model import block_modules
from src.freeform import alloc, blockap, sic
from src.freeform.gridlinear import GridLinear, _ste
from tests.test_ff_collect import free_c, ready           # module fixture: task, ms, prepared, state, first, lines
from tests.test_ff_gridlinear import quantised

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(autouse=True)
def fresh_reading(monkeypatch):
    monkeypatch.delenv("QT_ABLATE", raising=False)
    ablate.reset()
    yield
    ablate.reset()


def switch(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("QT_ABLATE", raising=False)
    else:
        monkeypatch.setenv("QT_ABLATE", value)
    ablate.reset()


def rel(a, b):
    a, b = a.float(), b.float()
    return float((a - b).pow(2).mean() / b.pow(2).mean().clamp_min(1e-30))


# ---- C3: one division, identical bits

def _old_weight(m: GridLinear) -> torch.Tensor:
    level = _ste(m._rounded(), m.latent / m.grid)
    w = m.grid * level
    return _ste(sic.round_bf16(w), w)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_one_division_weight_is_bit_identical_to_the_old_formula(device, seed):
    _, _, q = quantised(seed=seed)
    q = sic.Quantised(q.levels.to(device), q.row_scale.to(device), q.col_scale.to(device), q.residual.to(device))
    m = GridLinear(q, None)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        m.latent.mul_(1.0 + 0.3 * torch.randn(m.latent.shape, generator=gen).to(device))      # random latent and grid
        m.latent.add_(0.01 * torch.randn(m.latent.shape, generator=gen).to(device))
    new = m.weight()
    assert torch.equal(new, _old_weight(m)) and new.dtype == torch.float32
    probe = torch.randn(new.shape, generator=gen).to(device)
    new_grad, = torch.autograd.grad((m.weight() * probe).sum(), m.latent)
    old_grad, = torch.autograd.grad((_old_weight(m) * probe).sum(), m.latent)
    assert torch.equal(new_grad, old_grad)


def test_grid_one_div_off_is_the_old_expression(monkeypatch):
    _, _, q = quantised()
    m = GridLinear(q, None)
    on = m.weight()
    switch(monkeypatch, "grid_one_div")
    assert torch.equal(m.weight(), on)


# ---- C2: fused AdamW

def test_adamw_is_not_fused_off_cuda_and_never_raises():
    p = torch.nn.Parameter(torch.zeros(3))
    opt, why = blocktrain.make_adamw([p], 1e-3)
    assert not opt.defaults.get("fused") and why == "not a CUDA device"
    assert opt.defaults["weight_decay"] == 0.0 and opt.defaults["lr"] == 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_adamw_is_fused_on_cuda(monkeypatch):
    p = torch.nn.Parameter(torch.zeros(3, device="cuda"))
    opt, why = blocktrain.make_adamw([p], 1e-3)
    assert opt.defaults["fused"] is True and why == ""
    switch(monkeypatch, "adamw_fused")
    opt, why = blocktrain.make_adamw([p], 1e-3)
    assert not opt.defaults.get("fused") and why == "ablation"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_failing_fused_construction_falls_back_to_the_plain_optimizer(monkeypatch):
    real = torch.optim.AdamW

    def maybe(params, *a, **kw):
        if kw.get("fused"):
            raise RuntimeError("no fused kernel")
        return real(params, *a, **kw)

    monkeypatch.setattr(torch.optim, "AdamW", maybe)
    p = torch.nn.Parameter(torch.zeros(3, device="cuda"))
    opt, why = blocktrain.make_adamw([p], 1e-3)
    assert not opt.defaults.get("fused") and why == "fused construction failed: RuntimeError"


# ---- C1: the teacher once per block

@pytest.fixture(scope="module")
def data(ready):
    task, ms, prepared, state, first, lines = ready
    d = blockap.prepare_rounds(state, ms, prepared, seq_tokens=64)
    assert d is not None
    return d


def _block0(ready, data):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms)
    s_block, t_block = block_modules(state.student, ms)[0], block_modules(state.teacher, ms)[0]
    from src.freeform import measure, route
    measure.install(state.student, ms, ms.embed_name, sic.reconstruct(route.quantise_embedding(state, ms, c, alloc.DEFAULT)))
    fp_in, q_in = blockap._first_inputs(state, ms, data)
    prefix = blockap._block_prefixes(state.student, [s_block])[0]
    quant = {blockap._relative(prefix, n): q for n, q in blockap.quantise_block(state, ms, 0, c, alloc.DEFAULT).items()}
    return ms, s_block, t_block, fp_in, q_in, quant


def _restore(ready, saved_block, saved_embedding):
    task, ms, prepared, state, first, lines = ready
    with torch.no_grad():
        state.student.get_input_embeddings().weight.copy_(saved_embedding)
        for n, p in block_modules(state.student, ms)[0].named_parameters():
            p.copy_(saved_block[n])


@pytest.fixture
def block0(ready, data):
    task, ms, prepared, state, first, lines = ready
    s_block = block_modules(state.student, ms)[0]
    saved_block = {n: p.detach().clone() for n, p in s_block.named_parameters()}
    saved_embedding = state.student.get_input_embeddings().weight.detach().clone()
    yield _block0(ready, data)
    _restore(ready, saved_block, saved_embedding)


def _train(block0, data, targets_mode, seed=0):
    ms, s_block, t_block, fp_in, q_in, quant = block0
    g = torch.Generator().manual_seed(seed)
    kw = data.calls.kwargs[0]
    if targets_mode:
        targets = fp_in.clone()
        blocktrain.advance_teacher(t_block, targets, kw, 4 * constants.FF_BLOCKAP_ROWS_PER_STEP)
        return blockap.train_block(s_block, None, quant, None, q_in, data.train_rows, data.held_rows, kw, steps=60,
                                   lr=1e-4, generator=g, amp=data.amp, targets=targets)[1]
    return blockap.train_block(s_block, t_block, quant, fp_in, q_in, data.train_rows, data.held_rows, kw, steps=60,
                               lr=1e-4, generator=g, amp=data.amp)[1]


def test_the_stored_targets_match_the_teacher_output_the_steps_used_to_compute(ready, data, block0):
    ms, s_block, t_block, fp_in, q_in, quant = block0
    kw = data.calls.kwargs[0]
    t_dtype = blocktrain.block_dtype(t_block, fp_in.dtype)
    with torch.no_grad():
        old = torch.cat([B.run_block(t_block, fp_in[i:i + 4].to(t_dtype), blocktrain.cast_floats(kw, t_dtype)).float()
                         for i in range(0, fp_in.shape[0], 4)])
    targets = fp_in.clone()
    blocktrain.advance_teacher(t_block, targets, kw, 4 * constants.FF_BLOCKAP_ROWS_PER_STEP)
    r = rel(targets, old)
    print(f"C1 relative target difference: {r:.3e} (teacher dtype {t_dtype}, device {fp_in.device})")
    assert r <= 1e-3 and targets.dtype == fp_in.dtype and targets.shape == fp_in.shape


def test_advance_teacher_and_student_are_advance_split_in_two(ready, data, block0):
    ms, s_block, t_block, fp_in, q_in, quant = block0
    kw = data.calls.kwargs[0]
    fp_a, q_a, fp_b, q_b = fp_in.clone(), q_in.clone(), fp_in.clone(), q_in.clone()
    blocktrain.advance(s_block, t_block, fp_a, q_a, kw, rows_per_call=3)
    blocktrain.advance_teacher(t_block, fp_b, kw, 3)
    blocktrain.advance_student(s_block, q_b, kw, 3)
    assert torch.equal(fp_a, fp_b) and torch.equal(q_a, q_b)


def test_held_mse_to_target_is_held_mse_on_the_stored_output(ready, data, block0):
    ms, s_block, t_block, fp_in, q_in, quant = block0
    kw = data.calls.kwargs[0]
    old = blocktrain.held_mse(s_block, t_block, fp_in, q_in, data.held_rows, kw)
    targets = fp_in.clone()
    blocktrain.advance_teacher(t_block, targets, kw, 4)
    new = blocktrain.held_mse_to_target(s_block, targets, q_in, data.held_rows, kw)
    print(f"C1 held mse of the untouched student: old {old:.6e} new {new:.6e}")
    assert new == pytest.approx(old, rel=1e-3)
    assert str(blocktrain.held_mse_to_target(s_block, targets, q_in, data.held_rows[:0], kw)) == "nan"


def test_train_block_old_and_new_both_lower_the_held_mse_and_are_deterministic(ready, data, block0):
    """Not a +-1 % comparison: on this tiny random model the held mse falls only 2-12 % and the discrete level flips make the
    end value trajectory noise (INFO: seed 0 +3.6 %, seed 1 +5.1 %, seed 2 -3.0 % new vs old). The +-1 % rule is the bench's."""
    for seed in (0, 1, 2):
        old, new = _train(block0, data, False, seed), _train(block0, data, True, seed)
        print(f"INFO C1 trajectory noise, tiny random model: seed {seed} before old {old.mse_before:.6e} new {new.mse_before:.6e}; "
              f"after old {old.mse_after:.6e} new {new.mse_after:.6e}; steps {old.steps}/{new.steps}")
        assert old.steps == new.steps == 60
        assert new.mse_before == old.mse_before
        for r in (old, new):
            assert math.isfinite(r.mse_after) and r.mse_after < r.mse_before
        again = _train(block0, data, True, seed)
        assert (again.mse_before, again.mse_after) == (new.mse_before, new.mse_after)


def test_fused_and_plain_adamw_both_lower_the_held_mse_and_are_deterministic(ready, data, block0, monkeypatch):
    fused, fused2 = _train(block0, data, True), _train(block0, data, True)
    switch(monkeypatch, "adamw_fused")
    plain, plain2 = _train(block0, data, True), _train(block0, data, True)
    print(f"INFO C2 trajectory noise, tiny random model: fused {fused.mse_after:.6e} plain {plain.mse_after:.6e} "
          f"before {fused.mse_before:.6e} (cuda {torch.cuda.is_available()})")
    assert fused.mse_before == plain.mse_before
    for r in (fused, plain):
        assert math.isfinite(r.mse_after) and r.mse_after < r.mse_before
    assert fused.mse_after == fused2.mse_after and plain.mse_after == plain2.mse_after


def test_a_round_with_the_teacher_once_never_raises_a_held_mse(ready, data, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms)
    out = []
    on = blockap.run_round(state, ms, data, c, alloc.DEFAULT, steps=40, lr=1e-4, log=out.append)
    switch(monkeypatch, "teacher_once")
    off = blockap.run_round(state, ms, data, c, alloc.DEFAULT, steps=40, lr=1e-4, log=out.append)
    pairs = [(a.mse_after, b.mse_after) for a, b in zip(on.results, off.results)]
    print("INFO C1 round held mse after, per block (teacher_once, HEAD): " + "; ".join(f"{a:.4e} {b:.4e}" for a, b in pairs))
    assert len(on.results) == len(off.results) == ms.n_layers
    assert all(math.isfinite(r.mse_after) and r.mse_after <= r.mse_before for r in on.results + off.results)


def test_find_lr_picks_a_rate_and_leaves_the_first_block_alone(ready, data):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms)
    before = {n: p.detach().clone() for n, p in block_modules(state.student, ms)[0].named_parameters()}
    lr, secs = blockap.find_lr(state, ms, data, c, alloc.DEFAULT, torch.Generator().manual_seed(0))
    assert lr in constants.FF_BLOCKAP_LR_GRID and secs >= 0.0
    assert all(torch.equal(p, before[n]) for n, p in block_modules(state.student, ms)[0].named_parameters())


def _cast_teacher_blocks(state, ms, dtype):
    saved = []
    for b in block_modules(state.teacher, ms):
        saved.append([(p, p.dtype) for p in b.parameters()])
        b.to(dtype)
    return saved


def _restore_teacher_blocks(saved):
    for plist in saved:
        for p, d in plist:
            p.data = p.data.to(d)


def test_once_decision_follows_the_teacher_dtype_and_the_switch(monkeypatch):
    f32, b16 = torch.nn.Linear(2, 2).float(), torch.nn.Linear(2, 2).to(torch.bfloat16)
    assert blockap.once_decision(b16, torch.bfloat16) == (True, "")
    assert blockap.once_decision(f32, torch.bfloat16) == (False, "teacher dtype torch.float32 is not torch.bfloat16")
    switch(monkeypatch, "teacher_once")
    assert blockap.once_decision(b16, torch.bfloat16) == (False, "ablation")


def test_a_float32_teacher_takes_the_old_path_with_its_log_line_and_a_bf16_teacher_does_not(ready, data):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms)
    saved = _cast_teacher_blocks(state, ms, torch.float32)
    try:
        out = []
        calls = []
        real = blocktrain.advance_teacher
        blockap.advance_teacher = lambda *a, **k: calls.append(1) or real(*a, **k)
        try:
            rnd = blockap.run_round(state, ms, data, c, alloc.DEFAULT, steps=10, lr=1e-4, log=out.append)
            lr_out = []
            blockap.find_lr(state, ms, data, c, alloc.DEFAULT, torch.Generator().manual_seed(0), log=lr_out.append)
        finally:
            blockap.advance_teacher = real
        want = "qc.speed: teacher_once off: teacher dtype torch.float32 is not torch.bfloat16"
        print("INFO C1 guard line:", [l for l in out if "teacher_once" in l][:1])
        assert out.count(want) == 1 and lr_out == [want] and not calls and rnd is not None
    finally:
        _restore_teacher_blocks(saved)
    out = []
    calls = []
    real = blocktrain.advance_teacher
    blockap.advance_teacher = lambda *a, **k: calls.append(1) or real(*a, **k)
    try:
        blockap.run_round(state, ms, data, c, alloc.DEFAULT, steps=10, lr=1e-4, log=out.append)
    finally:
        blockap.advance_teacher = real
    assert not any("teacher_once off" in l for l in out) and len(calls) == ms.n_layers


def test_prepare_rounds_logs_one_speed_line_per_switch(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    out = []
    blockap.prepare_rounds(state, ms, prepared, seq_tokens=64, log=out.append)
    speed = [l for l in out if l.startswith("qc.speed: ")]
    assert [l.split()[1] for l in speed] == ["teacher_once", "grid_one_div", "adamw_fused", "liger"]
    assert all(" on: " in l or " off: " in l for l in speed)
    assert (" on: " in speed[2]) == (state.device.type == "cuda")
    switch(monkeypatch, "teacher_once,adamw_fused,grid_one_div,liger")
    out = []
    blockap.prepare_rounds(state, ms, prepared, seq_tokens=64, log=out.append)
    assert [l for l in out if l.startswith("qc.speed: ")] == [
        "qc.speed: teacher_once off: ablation", "qc.speed: grid_one_div off: ablation",
        "qc.speed: adamw_fused off: ablation", "qc.speed: liger off: ablation"]
