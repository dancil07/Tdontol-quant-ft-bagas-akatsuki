"""E2E keeps one snapshot of the trainable state, not the first one as well (S12-F9)."""

import gc
import weakref

from src.core import constants
from src.fixed import e2e
from tests.test_e2e_loop import Stage, clean


def _run_spying(tmp_path, monkeypatch, **kw):
    s = Stage(tmp_path)
    made, dead_after_second = [], []
    real = e2e._Loop.snapshot

    def snapshot(self, val):
        best = real(self, val)
        made.append(weakref.ref(best))
        return best

    monkeypatch.setattr(e2e._Loop, "snapshot", snapshot)
    tick = s.tick(1.0)

    def on_step(step):
        tick(step)
        if len(made) >= 2:                           # the first improvement has replaced the starting snapshot
            gc.collect()
            dead_after_second.append(made[0]() is None)

    report = s.run(on_step=on_step, **kw)
    return s, report, made, dead_after_second


def test_the_first_snapshot_is_freed_once_a_better_one_replaces_it(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "E2E_LR_2BIT", 2e-3)
    s, report, made, dead = _run_spying(tmp_path, monkeypatch)
    assert report is not None and report.best_val < report.start_val and len(made) >= 2
    assert dead and all(dead)
    clean(s)


def test_picked_is_best_when_an_evaluation_improved(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "E2E_LR_2BIT", 2e-3)
    report = Stage(tmp_path).run()
    assert report.best_val < report.start_val and report.picked in ("best", "average")


def test_picked_is_start_when_no_evaluation_improved(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "E2E_LR_2BIT", 2e-3)
    real, calls = e2e._Loop.evaluate, {"n": 0}

    def evaluate(self):
        val, r = real(self)
        calls["n"] += 1
        return (val if calls["n"] == 1 else val + 100.0), r         # only the starting evaluation reads honestly

    monkeypatch.setattr(e2e._Loop, "evaluate", evaluate)
    s = Stage(tmp_path)
    report = s.run()
    assert calls["n"] > 1 and report.picked == "start" and report.best_val == report.start_val
    clean(s)
