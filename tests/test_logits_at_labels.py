"""Logits only where the loss needs them: the chunked student loss, its gradients, the teacher's top parts and the
end-to-end losses equal the full-logits path, with and without a soft-cap value on the config."""
import copy

import numpy as np
import pytest
import torch

from src.core import chunked, constants
from src.core.data import Example
from src.core.model import decoder_module
from src.core.teacher import TopKCache, kd_loss
from src.fixed import e2e
from src.freeform import kd
from tests.test_ff_collect import ready  # noqa: F401  (module-scoped fixture of the mini model)

CAPS = [None, 5.0]

# The chunked and the full-logits loss sum the same float32 terms in a different order. Measured on the A40 pod's CPU path
# (1, 2 and 4 intra-op threads, 4 parametrisations, kd and ce) the largest absolute difference is 4.77e-7, and the CI runner
# gave 1.16e-7 and 1.53e-7 where the old 1e-7 failed. The tolerance is 3 x the largest measured difference, rounded up to 2e-6.
# Still caught at this tolerance: the full-logits reference scaled by 1 + 1e-3, or its labels shifted by one position.
LOSS_ABS_TOL = 2e-6


@pytest.fixture(autouse=True)
def small_data(monkeypatch):
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 16)                  # mini model: 300 train rows


def models(state, cap):
    student, teacher = copy.deepcopy(state.student).float(), copy.deepcopy(state.teacher).float()
    for m in (student, teacher):
        m.config.final_logit_softcapping = cap          # the mini Llama's own forward ignores it, so the reference applies it
    for p in student.parameters():
        p.requires_grad_(True)
    return student, teacher


def full_logits(model, ids, mask, cap):
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
    return logits if cap is None else torch.tanh(logits / cap) * cap


def batch(ms, rows=3, width=14, seed=0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(5, ms.vocab, (rows, width), generator=g)    # device: cpu staging for the cpu mini model
    mask = torch.ones((rows, width), dtype=torch.long)              # device: cpu staging for the cpu mini model
    mask[1, 10:] = 0
    return ids, mask


def positions(mask, n):
    rows, cols = torch.nonzero(mask[:, :-1] * mask[:, 1:], as_tuple=True)
    keep = torch.randperm(rows.numel(), generator=torch.Generator().manual_seed(1))[:n]
    return rows[keep], cols[keep]


def grads(model):
    return [p.grad.clone() for p in model.parameters() if p.grad is not None]


def test_the_decoder_is_found_by_structure_and_the_softcap_is_read_from_the_config(ready):
    task, ms, prepared, state, first, lines = ready
    assert decoder_module(state.student, ms) is state.student.model
    assert chunked.softcap_of(state.student) is None
    student, _ = models(state, 30.0)
    assert chunked.softcap_of(student) == 30.0


@pytest.mark.parametrize("cap", CAPS)
def test_chunked_student_loss_and_gradients_equal_the_full_logits_path(ready, monkeypatch, cap):
    task, ms, prepared, state, first, lines = ready
    student, teacher = models(state, cap)
    ids, mask = batch(ms)
    rows, cols = positions(mask, 20)
    n = int(rows.numel())
    with torch.no_grad():
        t_full = full_logits(teacher, ids, mask, cap)[rows, cols]
        top, idx, rest = kd._top_parts(t_full)
    full = full_logits(student, ids, mask, cap)[rows, cols]
    want = kd_loss(full, top, idx, rest).sum() / n
    want.backward()
    reference = grads(student)
    student.zero_grad(set_to_none=True)

    monkeypatch.setattr(constants, "LOSS_CHUNK_ELEMENTS", 7 * ms.vocab)         # seven positions a chunk: three chunks of 20
    seen = []

    def chunk_loss(h, lo, hi):
        seen.append(hi - lo)
        return kd_loss(chunked.head_logits(student, h, chunked.softcap_of(student)), top[lo:hi], idx[lo:hi], rest[lo:hi]).sum() / n

    hidden = chunked.hidden_states(student, ms, ids, mask)[rows, cols]
    got = chunked.backward_in_chunks(hidden, chunk_loss, chunked.chunk_positions(ms.vocab))
    assert seen == [7, 7, 6]
    assert got == pytest.approx(float(want.detach()), rel=1e-5)
    mine = grads(student)
    assert len(mine) == len(reference) and len(reference) > 5
    for a, b in zip(mine, reference):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-6), float((a - b).abs().max())


@pytest.mark.parametrize("cap", CAPS)
def test_the_teachers_top_parts_equal_in_chunks(ready, monkeypatch, cap):
    task, ms, prepared, state, first, lines = ready
    _, teacher = models(state, cap)
    ids, mask = batch(ms, seed=2)
    rows, cols = positions(mask, 20)
    with torch.no_grad():
        want = kd._top_parts(full_logits(teacher, ids, mask, cap)[rows, cols])
    monkeypatch.setattr(constants, "LOSS_CHUNK_ELEMENTS", 7 * ms.vocab)
    got = kd.teacher_top_parts(teacher, ms, ids, mask, rows, cols)
    for a, b in zip(got, want):
        assert a.shape == b.shape and torch.allclose(a, b, rtol=1e-5, atol=1e-6)
    assert torch.equal(got[1], want[1])


@pytest.mark.parametrize("every", [True, False])
@pytest.mark.parametrize("cap", CAPS)
def test_the_end_to_end_losses_and_gradients_equal_the_full_logits_path(ready, monkeypatch, cap, every):
    task, ms, prepared, state, first, lines = ready
    student, teacher = models(state, cap)
    exs = [Example(tuple(range(1, 13)), (-100,) * 5 + tuple(range(6, 13))), Example(tuple(range(3, 10)), (-100, -100, 5, 6, 7, 8, 9)),
           Example(tuple(range(2, 14)), (-100,) * 3 + tuple(range(5, 14)))]
    ids, mask, labelled = e2e.collate(exs, "cpu")
    src = e2e.TeacherSource(teacher, None, "cpu")
    with torch.no_grad():
        parts = src.parts([0, 1, 2], ids, mask)
    for kind, back in (("kd", "kd"), ("ce", "ce")):
        logits = full_logits(student, ids, mask, cap)
        kd_ref, ce_ref = e2e.step_losses(logits, parts, ids, mask, labelled, every, with_kd=kind == "kd")
        (kd_ref if kind == "kd" else ce_ref).backward()
        reference = grads(student)
        student.zero_grad(set_to_none=True)

        monkeypatch.setattr(constants, "LOSS_CHUNK_ELEMENTS", 5 * ms.vocab)
        hidden = chunked.hidden_states(student, ms, ids, mask.bool())
        kd_got, ce_got = e2e.step_losses(hidden, parts, ids, mask, labelled, every, with_kd=kind == "kd",
                                         model=student, softcap=chunked.softcap_of(student), back=back, weight=1.0)
        assert float(kd_got) == pytest.approx(float(kd_ref.detach()), rel=1e-5, abs=LOSS_ABS_TOL)
        assert float(ce_got) == pytest.approx(float(ce_ref.detach()), rel=1e-5, abs=LOSS_ABS_TOL)
        mine = grads(student)
        assert len(mine) == len(reference) and len(reference) > 5
        for a, b in zip(mine, reference):
            assert torch.allclose(a, b, rtol=1e-4, atol=1e-6), (kind, float((a - b).abs().max()))
        student.zero_grad(set_to_none=True)


def test_a_non_finite_chunk_sends_nothing_back_through_the_model(ready):
    task, ms, prepared, state, first, lines = ready
    student, _ = models(state, None)
    ids, mask = batch(ms)
    hidden = chunked.hidden_states(student, ms, ids, mask)[:, 0]
    out = chunked.backward_in_chunks(hidden, lambda h, lo, hi: h.sum() * float("nan"), 2)
    assert np.isnan(out) and all(p.grad is None for p in student.parameters())


def scale_logits(model, factor=2.0):
    """A wrapper that does something after its decoder that the chunked head does not know."""
    original = model.forward

    def forward(*a, **k):
        out = original(*a, **k)
        out.logits = out.logits * factor
        return out
    model.forward = forward


def test_the_guard_accepts_the_mini_model_and_refuses_a_wrapper_that_scales_its_logits(ready):
    task, ms, prepared, state, first, lines = ready
    student, _ = models(state, None)
    ids, mask = batch(ms)
    cols = chunked.check_positions(int(mask[0].sum()), ids.device)
    assert len(cols) == 3 and chunked.head_difference(student, ms, ids[:1], mask[:1], cols, None) <= constants.HEAD_CHECK_TOLERANCE
    out = []
    assert chunked.head_agrees(student, ms, ids[:1], mask[:1], cols, None, out.append) and not out
    scale_logits(student)
    assert not chunked.head_agrees(student, ms, ids[:1], mask[:1], cols, None, out.append)
    assert out and "the head's logits differ from the model's own (max " in out[0] and "full logits for this stage" in out[0]


def test_a_distillation_round_falls_back_to_full_logits_when_the_guard_refuses(ready):
    from tests.test_ff_collect import free_c
    from tests.test_ff_kd import clock_for, tensors_at
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms) * 30
    scale_logits(state.student)
    scale_logits(state.teacher)
    try:
        clock, tick = clock_for(); out = []
        res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, out.append,
                        budget_seconds=40.0, token_budget=256, on_step=tick)
    finally:
        for m in (state.student, state.teacher):
            vars(m).pop("forward", None)
    text = "\n".join(out)
    assert res is not None and res.steps > 0 and text.count("full logits for this stage") == 2    # student and teacher


def test_the_end_to_end_stage_falls_back_to_full_logits_when_the_guard_refuses(tmp_path):
    from tests.test_e2e_loop import Stage
    s = Stage(tmp_path)
    scale_logits(s.state.model)
    report = s.run()
    text = "\n".join(s.lines)
    assert report is not None and report.steps > 5 and text.count("full logits for this stage") == 1


def test_the_teacher_source_in_chunks_equals_its_full_logits_path(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    _, teacher = models(state, None)
    exs = [Example(tuple(range(1, 13)), (-100,) * 5 + tuple(range(6, 13))), Example(tuple(range(3, 10)), (-100, -100, 5, 6, 7, 8, 9))]
    ids, mask, labelled = e2e.collate(exs, "cpu")
    monkeypatch.setattr(constants, "LOSS_CHUNK_ELEMENTS", 4 * ms.vocab)
    with torch.no_grad():
        want = e2e.TeacherSource(teacher, None, "cpu").parts([0, 1], ids, mask)
        src = e2e.TeacherSource(teacher, None, "cpu", ms=ms)
        got = src.parts([0, 1], ids, mask)
    assert src.chunked is True
    assert torch.allclose(got[0], want[0], rtol=1e-3, atol=2e-3)
    assert torch.equal(got[1], want[1]) and got[2].shape == want[2].shape      # the rest mass of 39 tokens is rounding noise
