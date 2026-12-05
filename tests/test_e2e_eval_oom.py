"""An evaluation of the end-to-end stage releases the cache first and survives an out-of-memory error (log of the A40
run: `torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 4.78 GiB` in the evaluation after cycle 0)."""
from types import SimpleNamespace

import pytest
import torch

from src.fixed import e2e


def make_loop(score_budget=64):
    examples = [SimpleNamespace(input_ids=(1,) * n) for n in (5, 9, 7)]
    lines = []
    loop = SimpleNamespace(
        device=torch.device("cpu"), score_budget=score_budget, eval_cost=0.0, lines=lines, log=lines.append,
        clock=SimpleNamespace(elapsed=lambda: 0.0), state=SimpleNamespace(model=object()),
        prepared=SimpleNamespace(calibration=SimpleNamespace(examples=examples),
                                 cal_losses=torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64)))  # device: cpu test data
    return loop


def real_losses(model, examples, device, budget):
    return torch.tensor([0.5, 0.6, 0.7], dtype=torch.float64)  # device: cpu test data


def test_one_out_of_memory_error_halves_the_budget_and_the_retry_gives_the_value(monkeypatch):
    loop, calls = make_loop(), []

    def flaky(model, examples, device, budget):
        calls.append(budget)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real_losses(model, examples, device, budget)

    monkeypatch.setattr(e2e, "example_losses", flaky)
    val, r = e2e._Loop.evaluate(loop)
    assert val == pytest.approx(0.6) and calls == [64, 32] and loop.score_budget == 32
    ours = [l for l in loop.lines if "e2e evaluation out of memory" in l]
    assert ours == ["e2e evaluation out of memory (attempt 1 of 3), 32 tokens a batch now"]
    assert not any("skipped" in l or "failed" in l for l in loop.lines)


def test_the_budget_never_goes_under_the_longest_example(monkeypatch):
    loop, calls = make_loop(score_budget=12), []

    def flaky(model, examples, device, budget):
        calls.append(budget)
        if len(calls) < 3:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real_losses(model, examples, device, budget)

    monkeypatch.setattr(e2e, "example_losses", flaky)
    e2e._Loop.evaluate(loop)
    assert calls == [12, 9, 9] and loop.score_budget == 9                    # the longest calibration example has 9 tokens


def test_three_out_of_memory_errors_raise_the_error(monkeypatch):
    loop, calls = make_loop(), []

    def always(model, examples, device, budget):
        calls.append(budget)
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(e2e, "example_losses", always)
    with pytest.raises(torch.OutOfMemoryError):
        e2e._Loop.evaluate(loop)
    assert len(calls) == 3
    assert sum("e2e evaluation out of memory" in l for l in loop.lines) == 2


def test_the_cache_is_released_before_the_evaluation(monkeypatch):
    loop, order = make_loop(), []
    monkeypatch.setattr(e2e, "release_cached", lambda device: order.append("release"))

    def losses(model, examples, device, budget):
        order.append("losses")
        return real_losses(model, examples, device, budget)

    monkeypatch.setattr(e2e, "example_losses", losses)
    e2e._Loop.evaluate(loop)
    assert order == ["release", "losses"]
