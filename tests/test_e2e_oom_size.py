"""The E2E out-of-memory lines name the allocation that failed (S12-F11)."""

import torch

from src.fixed import e2e
from tests.test_e2e_eval_oom import make_loop, real_losses
from tests.test_e2e_loop import Stage, clean


def _step_oom_lines(tmp_path, monkeypatch, message):
    s = Stage(tmp_path)
    calls, real = {"n": 0}, e2e.step_losses

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 5:
            raise torch.OutOfMemoryError(message)
        return real(*a, **k)

    monkeypatch.setattr(e2e, "step_losses", flaky)
    assert s.run() is not None
    clean(s)
    return [l for l in s.lines if l.startswith("e2e out of memory at step ")]


def _eval_oom_lines(monkeypatch, message):
    loop, calls = make_loop(), {"n": 0}

    def flaky(model, examples, device, budget):
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.OutOfMemoryError(message)
        return real_losses(model, examples, device, budget)

    monkeypatch.setattr(e2e, "example_losses", flaky)
    e2e._Loop.evaluate(loop)
    return [l for l in loop.lines if l.startswith("e2e evaluation out of memory")]


def test_a_step_out_of_memory_line_names_the_size(tmp_path, monkeypatch):
    lines = _step_oom_lines(tmp_path, monkeypatch, "CUDA out of memory. Tried to allocate 4.20 GiB. GPU 0 has a total")
    assert lines and lines[0].endswith("bytes per token and layer now; it tried to allocate 4.20 GiB")


def test_a_step_out_of_memory_line_reads_mib_sizes(tmp_path, monkeypatch):
    lines = _step_oom_lines(tmp_path, monkeypatch, "CUDA out of memory. Tried to allocate 720.00 MiB (GPU 0)")
    assert lines and lines[0].endswith("; it tried to allocate 720.00 MiB")


def test_a_step_out_of_memory_line_without_a_size_is_as_before(tmp_path, monkeypatch):
    lines = _step_oom_lines(tmp_path, monkeypatch, "CUDA out of memory")
    assert lines and lines[0].endswith("bytes per token and layer now") and "tried to allocate" not in lines[0]


def test_an_evaluation_out_of_memory_line_names_the_size(monkeypatch):
    lines = _eval_oom_lines(monkeypatch, "CUDA out of memory. Tried to allocate 4.20 GiB.")
    assert lines == ["e2e evaluation out of memory (attempt 1 of 3), 32 tokens a batch now; it tried to allocate 4.20 GiB"]


def test_an_evaluation_out_of_memory_line_without_a_size_is_as_before(monkeypatch):
    lines = _eval_oom_lines(monkeypatch, "CUDA out of memory")
    assert lines == ["e2e evaluation out of memory (attempt 1 of 3), 32 tokens a batch now"]
