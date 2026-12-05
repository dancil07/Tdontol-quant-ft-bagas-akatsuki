import pytest, torch
from src.core import constants
from src.core.governor import StepPlan
from src.core.model import block_modules
from src.freeform import alloc, kd, measure, route
from src.freeform.codec import container
from tests.test_ff_collect import free_c, ready
from tests.test_ff_kd import clock_for, tensors_at
import numpy as np

@pytest.fixture(autouse=True)
def small_data(monkeypatch):
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 16)

class FakeGovernor:
    def __init__(self, n_blocks, parts): self.n, self.parts, self.plans, self.ooms, self.seen = n_blocks, parts, 0, 0, []
    def plan(self, tokens, rows): self.plans += 1; return StepPlan(self.n, min(self.parts, rows))
    def observe(self, tokens, kept, peak): self.seen.append((tokens, kept, peak))
    def on_oom(self): self.ooms += 1

def test_kd_runs_checkpointed_and_in_parts(ready):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms) * 30
    gov = FakeGovernor(ms.n_layers, 2); clock, tick = clock_for()
    res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, lambda l: None,
                    budget_seconds=40.0, token_budget=256, on_step=tick, governor=gov)
    assert res is not None and gov.plans >= res.steps and res.price_after <= res.price_before
    assert all("forward" not in vars(b) for b in block_modules(state.student, ms))        # the checkpoint wrappers are removed
    for name, cd in res.summary.coded.items():
        assert np.array_equal(measure.student_bits(state.student, ms, name),
                              container.reconstruct_bits(cd.levels, cd.row_scale, cd.col_scale)), name

def test_parts_give_the_same_first_step_as_one_batch(ready):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms) * 30
    def first_snapshot(parts):
        clock, tick = clock_for(); out = []
        res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, out.append,
                        budget_seconds=24.0, token_budget=256, on_step=tick, governor=FakeGovernor(0, parts))
        return [float(l.rsplit(" ", 1)[1]) for l in out if "kd snapshot at step" in l]
    a, b = first_snapshot(1), first_snapshot(2)
    assert len(a) == len(b) and a == pytest.approx(b, rel=2e-3)                            # gradients are summed per part: the same trajectory

def test_out_of_memory_in_a_step_is_retried(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms) * 30; calls = {"n": 0}; real = kd.kd_loss
    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 4: raise torch.OutOfMemoryError("simulated")
        return real(*a, **k)
    monkeypatch.setattr(kd, "kd_loss", flaky); gov = FakeGovernor(0, 1); clock, tick = clock_for(); out = []
    res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, out.append,
                    budget_seconds=24.0, token_budget=256, on_step=tick, governor=gov)
    assert res is not None and gov.ooms == 1 and any("out of memory" in l for l in out)

def test_an_embedding_with_its_own_forward_keeps_its_scales_and_the_blocks_still_train(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms) * 30
    prices = iter([2.0, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3])                                # every snapshot beats the last: the final one is kept
    monkeypatch.setattr(kd, "priced", lambda *a, **k: next(prices))
    class Odd(torch.nn.Embedding):
        def forward(self, ids): return super().forward(ids) * 1.0
    emb = state.student.get_input_embeddings(); original_class = emb.__class__
    emb.__class__ = Odd
    try:
        tensors = tensors_at(state, ms, c); clock, tick = clock_for(); out = []
        res = kd.run_kd(state, ms, prepared, tensors, state.teacher, "normal", clock, out.append,
                        budget_seconds=40.0, token_budget=256, on_step=tick)
        assert res is not None and any("its scales stay as quantised" in l for l in out)
        cd = res.summary.coded[ms.embed_name]
        assert np.array_equal(cd.row_scale, tensors[ms.embed_name].row_scale.numpy()) and np.array_equal(cd.col_scale, tensors[ms.embed_name].col_scale.numpy())
        moved = [n for n, x in res.summary.coded.items() if n != ms.embed_name and n != ms.head_name
                 and not np.array_equal(x.row_scale, tensors[n].row_scale.numpy())]
        assert moved                                                                       # the block linears' scales are still trained
    finally:
        emb.__class__ = original_class
