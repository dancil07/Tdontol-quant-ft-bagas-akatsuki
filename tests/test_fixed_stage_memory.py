"""GPU memory lines and the release of cached memory after a failed stage (S12-F2)."""

import torch

from src.core import resources
from tests.test_contract import SPEC_W2
from tests.test_fixed_route import fixed_task

GIB = 2**30


def test_gpu_memory_line_is_none_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resources.gpu_memory_line() is None


def test_gpu_memory_line_reads_as_specified(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda index=0: int(13.98 * GIB))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda index=0: int(15.7 * GIB))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index=0: (int(0.26 * GIB), int(44.42 * GIB)))
    assert resources.gpu_memory_line() == "allocated 14.0 GiB, reserved 15.7 GiB, free 0.3 of 44.4 GiB"


def _run_failing_stage(tmp_path, monkeypatch, which):
    from src import worker
    from src.core import blocktrain
    from src.fixed import blockap, e2e
    argv, env, ckpt = fixed_task(tmp_path, SPEC_W2)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    events = []

    def boom(*a, **k):
        raise RuntimeError("boom in " + which)

    def fake_e2e(*a, **k):
        events.append("e2e")
        return None

    monkeypatch.setattr(blockap, "run_blockap", boom if which == "block-ap" else lambda *a, **k: None)
    monkeypatch.setattr(e2e, "run_e2e", boom if which == "e2e" else fake_e2e)
    monkeypatch.setattr(blocktrain, "release_cached", lambda device: events.append("release"))
    assert worker.main(argv + ["--attempt", "1"]) == 0
    return events


def test_a_failed_blockap_releases_cached_memory_before_e2e(tmp_path, monkeypatch, capsys):
    events = _run_failing_stage(tmp_path, monkeypatch, "block-ap")
    assert "block-ap failed:" in capsys.readouterr().out
    assert events == ["release", "e2e"]


def test_a_failed_e2e_releases_cached_memory(tmp_path, monkeypatch, capsys):
    events = _run_failing_stage(tmp_path, monkeypatch, "e2e")
    assert "e2e failed:" in capsys.readouterr().out
    assert events == ["release"]


def test_gpu_memory_line_is_none_when_cuda_raises(monkeypatch):
    def broken(index=0):
        raise AssertionError("Torch not compiled with CUDA enabled")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", broken)
    assert resources.gpu_memory_line() is None
