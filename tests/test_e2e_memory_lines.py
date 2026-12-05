"""E2E logs a GPU memory line after each out-of-memory event and each step line (S12-F3)."""

import torch

from src.core import resources
from src.fixed import e2e
from tests.test_e2e_loop import Stage, clean

LINE = "allocated 1.0 GiB, reserved 2.0 GiB, free 3.0 of 4.0 GiB"


def test_an_out_of_memory_step_logs_the_memory_line_after_the_oom_line(tmp_path, monkeypatch):
    monkeypatch.setattr(resources, "gpu_memory_line", lambda index=0: LINE)
    s = Stage(tmp_path)
    calls = {"n": 0}
    real = e2e.step_losses

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 5:
            raise torch.OutOfMemoryError("simulated")
        return real(*a, **k)

    monkeypatch.setattr(e2e, "step_losses", flaky)
    report = s.run()
    assert report is not None
    oom = [i for i, l in enumerate(s.lines) if l.startswith("e2e out of memory at step ")]
    assert oom
    mem = f"qc.mem: e2e out of memory: {LINE}"
    for i in oom:
        assert mem in s.lines[i + 1:i + 3]
        assert s.lines[i].startswith("e2e out of memory at step ")     # the existing line's text is unchanged
    steps = [i for i, l in enumerate(s.lines) if l.startswith("e2e step ")]
    assert steps
    for i in steps:
        n = s.lines[i].split()[2]
        assert s.lines[i + 1] == f"qc.mem: e2e step {n}: {LINE}"
    clean(s)
