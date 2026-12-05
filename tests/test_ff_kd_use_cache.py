"""A model's forward must not fill a key-value cache: a checkpointed block recomputed in backward would get the cache
object with the first forward's positions already in it, and a padded batch's mask no longer fits. The other kd tests
never saw it because the mini model's config has the cache off and their batches have no padding (the mask is dropped)."""
import inspect
import math

import pytest
import torch

from src.core import constants, loss, resources
from src.core.governor import Checkpointed
from src.core.model import block_modules
from src.freeform import kd, tplfit
from tests.test_ff_collect import free_c, ready  # noqa: F401  (module fixture)
from tests.test_ff_kd import clock_for, tensors_at
from tests.test_ff_kd_memory import FakeGovernor


@pytest.fixture(autouse=True)
def small_data(monkeypatch):
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 16)


def _record(model, seen):
    original = model.forward

    def forward(*args, **kwargs):
        seen.append(kwargs.get("use_cache", "missing"))
        return original(*args, **kwargs)
    model.forward = forward


def test_a_padded_checkpointed_forward_fails_with_the_cache_and_runs_without(ready):
    task, ms, prepared, state, first, lines = ready
    model = state.student
    saved = model.config.use_cache
    model.config.use_cache = True
    ids = torch.randint(5, 30, (3, 8))
    mask = torch.ones_like(ids)
    mask[1, 5:] = 0
    flags = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in flags:
        p.requires_grad_(True)
    try:
        outcomes = {}
        for use_cache in (None, False):
            kw = {} if use_cache is None else {"use_cache": use_cache}
            with Checkpointed(block_modules(model, ms)) as ck:
                ck.choose(ms.n_layers)
                try:
                    model(input_ids=ids, attention_mask=mask, **kw).logits.float().mean().backward()
                    outcomes[use_cache] = "ok"
                except RuntimeError:
                    outcomes[use_cache] = "error"
            model.zero_grad(set_to_none=True)
    finally:
        model.config.use_cache = saved
        for p, flag in flags:
            p.requires_grad_(flag)
    assert outcomes == {None: "error", False: "ok"}


def test_kd_step_calls_the_student_and_the_teacher_without_the_cache(ready):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms) * 30
    saved = (state.student.config.use_cache, state.teacher.config.use_cache)
    state.student.config.use_cache = state.teacher.config.use_cache = True
    seen_s, seen_t = [], []
    _record(state.student, seen_s)
    _record(state.teacher, seen_t)
    try:
        clock, tick = clock_for()
        res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, lambda l: None,
                        budget_seconds=40.0, token_budget=256, on_step=tick, governor=FakeGovernor(ms.n_layers, 1))
    finally:
        for m in (state.student, state.teacher):
            vars(m).pop("forward", None)
        state.student.config.use_cache, state.teacher.config.use_cache = saved
    assert res is not None and res.steps > 0 and math.isfinite(res.price_after)
    assert seen_s and seen_t and set(seen_s) == {False} and set(seen_t) == {False}


def test_the_other_whole_model_forwards_pass_use_cache_false():
    assert "use_cache=False" in inspect.getsource(tplfit)
    assert "use_cache=False" in inspect.getsource(loss)
