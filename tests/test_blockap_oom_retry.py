"""Block-AP retries its setup with half the sequences after an out-of-memory error (S12-F10)."""

import re

import pytest
import torch

from src.core import constants
from src.fixed import blockap
from tests.test_blockap_stage import Stage

OOM = "CUDA out of memory. Tried to allocate 82.00 MiB"


@pytest.fixture(autouse=True)
def short_run(monkeypatch):
    monkeypatch.setattr(constants, "BLOCKAP_MAX_STEPS", 100)
    monkeypatch.setattr(constants, "BLOCKAP_LR_PROBE_STEPS", 10)


def _sequences(lines):
    return int(re.search(r"block-ap: activation budget .*?, (\d+) of ", "\n".join(lines)).group(1))


def test_an_out_of_memory_error_in_the_setup_is_retried_with_half_the_sequences(tmp_path, monkeypatch):
    s = Stage(tmp_path)
    real, calls = blockap.find_lr, {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.OutOfMemoryError(OOM)
        return real(*a, **k)

    monkeypatch.setattr(blockap, "find_lr", flaky)
    report = blockap.run_blockap(s.task, s.ms, s.state, s.prepared, s.clock, s.lines.append, seq_tokens=24)
    n = _sequences(s.lines)
    assert report is not None and calls["n"] == 2 and report.sequences == n // 2
    assert f"block-ap: out of memory in setup with {n} sequences; retrying with {n // 2}" in s.lines
    assert all(q.mode == "frozen" for q in s.state.quant.values())


def test_retries_stop_at_the_minimum_and_nothing_raises(tmp_path, monkeypatch):
    s = Stage(tmp_path)
    calls = {"n": 0}

    def always(*a, **k):
        calls["n"] += 1
        raise torch.OutOfMemoryError(OOM)

    monkeypatch.setattr(blockap, "find_lr", always)
    assert blockap.run_blockap(s.task, s.ms, s.state, s.prepared, s.clock, s.lines.append, seq_tokens=24) is None
    n = _sequences(s.lines)
    minimum = 2 * constants.BLOCKAP_ROWS_PER_STEP
    tries = 0
    while n >= minimum:
        tries += 1
        n //= 2
    assert calls["n"] == tries
    assert any(l.startswith("block-ap: out of memory in setup with ") for l in s.lines)
    assert any(l.startswith("block-ap skipped: ") and "at least" in l for l in s.lines)
