"""Mixed-precision block training: the helper, the probe's verdict, and the fixed and freeform block trainers."""
import copy
import time

import pytest
import torch

from src.core import blocks as B
from src.core import blocktrain
from src.core.blocktrain import _amp_verdict, cast_floats, mixed_precision_usable, student_forward
from src.core.model import block_modules
from src.fixed import blockap
from tests.test_blockap import plan, setup


def f32_block(block):
    return copy.deepcopy(block).float()


def rel_mse(a, b):
    a, b = a.float(), b.float()
    return float((a - b).pow(2).mean() / b.pow(2).mean())


def test_student_forward_without_amp_is_todays_expression(tmp_path):
    ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = setup(tmp_path)
    block, kw = f32_block(tb[0]), calls.kwargs[0]
    with torch.no_grad():
        want = B.run_block(block, fp_in[:3].to(torch.float32), cast_floats(kw, torch.float32))
        got = student_forward(block, fp_in[:3], kw, False)
    assert got.dtype == torch.float32 and torch.equal(got, want)


def test_student_forward_with_amp_is_finite_and_close(tmp_path):
    ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = setup(tmp_path)
    block, kw = f32_block(tb[0]), calls.kwargs[0]
    with torch.no_grad():
        ref = student_forward(block, fp_in[:3], kw, False)
        out = student_forward(block, fp_in[:3], kw, True)
    assert torch.isfinite(out.float()).all()
    r = rel_mse(out, ref)
    print(f"relative mse of the bf16 autocast forward on the mini block: {r:.2e}")
    assert r < 1e-2


def test_probe_is_off_and_silent_on_the_cpu(tmp_path):
    ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = setup(tmp_path)
    lines = []
    assert mixed_precision_usable(f32_block(tb[0]), fp_in[:1], calls.kwargs[0], lines.append) is False
    assert lines == []


def test_verdict_true_for_a_normal_block(tmp_path):
    ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = setup(tmp_path)
    ok, msg = _amp_verdict(f32_block(tb[0]), fp_in[:1], calls.kwargs[0])
    assert ok and "mixed precision on" in msg and "float32" in msg and "e-" in msg


class _Raises(torch.nn.Module):
    def forward(self, x, **kw):
        if torch.is_autocast_enabled("cpu"):
            raise RuntimeError("no bf16")
        return x


class _Nan(torch.nn.Module):
    def forward(self, x, **kw):
        if torch.is_autocast_enabled("cpu"):
            return torch.full_like(x, float("nan"))
        return x


def test_verdict_false_when_autocast_raises(monkeypatch):
    monkeypatch.setattr(blocktrain, "run_block", lambda block, h, kw: block(h, **kw))
    ok, msg = _amp_verdict(_Raises(), torch.ones(1, 4, 8), {})
    assert not ok and "no bf16" in msg and msg.startswith("block training: mixed precision off")


def test_verdict_false_when_autocast_output_is_nan(monkeypatch):
    monkeypatch.setattr(blocktrain, "run_block", lambda block, h, kw: block(h, **kw))
    ok, msg = _amp_verdict(_Nan(), torch.ones(1, 4, 8), {})
    assert not ok and "not finite" in msg


def test_verdict_false_when_the_difference_is_too_large(monkeypatch):
    class Far(torch.nn.Module):
        def forward(self, x, **kw):
            return x * 3 if torch.is_autocast_enabled("cpu") else x
    monkeypatch.setattr(blocktrain, "run_block", lambda block, h, kw: block(h, **kw))
    ok, msg = _amp_verdict(Far(), torch.ones(1, 4, 8), {})
    assert not ok and msg.startswith("block training: mixed precision off")


def test_fixed_train_block_with_amp_trains_close_to_float32(tmp_path):
    results = {}
    for amp in (False, True):
        ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = setup(tmp_path / str(amp))
        train_rows, held_rows = torch.arange(0, 36), torch.arange(36, 40)
        seen = []
        orig = blocktrain.student_forward

        def spy(block, hidden, kwargs, amp_flag, _orig=orig, _seen=seen):
            _seen.append({n: p.dtype for n, p in block.named_parameters() if not n.endswith("scale")})
            return _orig(block, hidden, kwargs, amp_flag)
        blockap.student_forward, saved = spy, blockap.student_forward
        try:
            began = time.monotonic()
            res = blockap.train_block(sb[0], tb[0], fp_in, q_in, train_rows, held_rows, calls.kwargs[0], plan(),
                                      torch.Generator().manual_seed(0), amp=amp)
            took = time.monotonic() - began
        finally:
            blockap.student_forward = saved
        print(f"fixed amp={amp}: mse {res.mse_before:.4e} -> {res.mse_after:.4e}, {took / res.steps * 1000:.1f} ms a step")
        assert res.kept and res.steps == 200 and res.mse_after < 0.9 * res.mse_before
        assert all(d == torch.float32 for dt in seen for d in dt.values())            # float32 masters during the step
        mods = blockap.block_quant(sb[0])
        assert len(mods) == 7 and all(m.mode == "frozen" for m in mods)
        assert all(p.dtype == torch.bfloat16 for n, p in sb[0].named_parameters() if not n.endswith("scale"))
        assert all(m.scale.dtype == torch.float32 for m in mods)
        assert all(int(m.codes.max()) <= 3 for m in mods)
        results[amp] = res
    assert results[True].mse_after <= 1.5 * results[False].mse_after + 1e-6


def test_fixed_train_block_defaults_to_no_amp():
    import inspect
    assert inspect.signature(blockap.train_block).parameters["amp"].default is False


# ---- freeform ----
import dataclasses

from src.freeform import alloc, blockap as ff_blockap
from tests.test_ff_collect import free_c, invariant, ready  # noqa: F401  (module fixture)


@pytest.fixture(scope="module")
def ff_data(ready):
    task, ms, prepared, state, first, lines = ready
    d = ff_blockap.prepare_rounds(state, ms, prepared, seq_tokens=64)
    assert d is not None and d.amp is False                    # on the CPU the probe never turns it on
    return d


def test_freeform_rounds_with_amp_train_close_to_float32(ready, ff_data, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms)
    seen = []
    orig = ff_blockap.student_forward

    def spy(block, hidden, kwargs, amp):
        seen.append((amp, {p.dtype for p in block.parameters() if p.is_floating_point()}))
        return orig(block, hidden, kwargs, amp)
    monkeypatch.setattr(ff_blockap, "student_forward", spy)
    rounds = {}
    for amp in (False, True):
        seen.clear()
        began = time.monotonic()
        rnd = ff_blockap.run_round(state, ms, dataclasses.replace(ff_data, amp=amp), c, alloc.DEFAULT, steps=60, lr=1e-4,
                                   log=lambda l: None)
        took = time.monotonic() - began
        assert rnd is not None and len(rnd.results) == ms.n_layers
        assert seen and all(a is amp and d == {torch.float32} for a, d in seen)      # float32 masters during the step
        invariant(state, ms, rnd.summary)
        steps = sum(r.steps for r in rnd.results)
        print(f"freeform amp={amp}: mse {[f'{r.mse_before:.3e}->{r.mse_after:.3e}' for r in rnd.results]}, "
              f"{took / max(steps, 1) * 1000:.1f} ms a step (round incl. GPTQ)")
        rounds[amp] = rnd
    for r32, r16 in zip(rounds[False].results, rounds[True].results):
        assert r16.mse_after <= r16.mse_before
        assert r16.mse_after <= 1.5 * r32.mse_after + 1e-6
    assert any(r.mse_after < r.mse_before for r in rounds[True].results)             # it trains


def test_freeform_find_lr_runs_with_amp(ready, ff_data):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms)
    lr, seconds = ff_blockap.find_lr(state, ms, dataclasses.replace(ff_data, amp=True), c, alloc.DEFAULT,
                                     torch.Generator().manual_seed(0))
    assert lr in constants_grid() and seconds > 0


def constants_grid():
    from src.core import constants
    return constants.FF_BLOCKAP_LR_GRID
