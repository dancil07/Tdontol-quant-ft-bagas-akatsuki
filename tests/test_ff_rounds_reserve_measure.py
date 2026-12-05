"""The rounds keep back one measurement and one publication, not the time of a whole round (log of the A40 run:
`blockap c=5.927e-05: r=1.03984 ... (508s: quantise 505, measure 3, estimate 1)`, `publication took 33s`)."""
import dataclasses
from types import SimpleNamespace

import pytest

from src.core import constants
from src.core.publish import Publisher
from src.freeform import alloc, blockap, route
from tests.test_ff_collect import free_c, ready  # noqa: F401  (fixture)
from tests.test_ff_kdrounds_reserve import run as run_kd
from tests.test_ff_rounds_stage import staged

GPU_LONGEST = {"evaluate": 508.0, "measure": 4.0, "publish": 33.0}


def test_the_measurer_records_the_measurement_without_the_quantisation(ready, tmp_path):  # noqa: F811
    task, ms, prepared, state, pub = staged(ready, tmp_path)
    lines = []
    measurer = route._Measurer(task, ms, pub, prepared, state, lines.append)
    c = free_c(state, ms)
    summary = route.quantise_model(state, ms, c, alloc.DEFAULT)
    measurer(summary, c, alloc.DEFAULT, 505.0, tag="blockap")
    assert measurer.longest["evaluate"] >= 505.0
    assert 0.0 <= measurer.longest["measure"] < 60.0
    assert measurer.longest["publish"] >= 0.0


class StepClock:
    def __init__(self, remaining):
        self.left = remaining

    def remaining(self):
        return self.left

    def elapsed(self):
        return 0.0


def test_a_second_blockap_round_starts_with_the_gpu_numbers(monkeypatch):
    clock = StepClock(1500.0)
    rounds_run, lines = [], []

    class FakeMeasurer:
        longest = dict(GPU_LONGEST)

        def __call__(self, summary, c, alloc_, quantise_seconds, tag="gptq"):
            if len(rounds_run) == 1:
                clock.left = 628.0                 # 628 s left after round 1, as in the log
            return SimpleNamespace(c=c, ratio=SimpleNamespace(r=1.04, se=0.01), score=1.0, note=tag)

    def fake_round(state, ms, data, c, alloc_, steps, lr, log, layer_seconds=None, should_stop=None):
        rounds_run.append(c)
        return SimpleNamespace(seconds=505.0, summary=object())

    monkeypatch.setattr(blockap, "prepare_rounds", lambda *a, **k: object())
    monkeypatch.setattr(blockap, "find_lr", lambda *a, **k: (0.01, 0.01))
    monkeypatch.setattr(blockap, "run_round", fake_round)
    monkeypatch.setattr(constants, "FF_ROUND_MAX", 2)
    best = SimpleNamespace(alloc="a", c=1e-4, ratio=SimpleNamespace(r=1.05, se=0.01), priced=1.0, bytes=1, score=2.0)
    state = SimpleNamespace(best=best, trials={"a": [SimpleNamespace(c=1e-5, r=1.01), SimpleNamespace(c=1e-4, r=1.05)]})
    task = SimpleNamespace(target=SimpleNamespace(knee=1.1, penalty_curvature=1.0))
    prepared = SimpleNamespace(regime=SimpleNamespace(rho_cal=0.5))
    ms = SimpleNamespace(n_layers=4)
    route.run_blockap_rounds(task, ms, None, clock, prepared, state, lines.append, measurer=FakeMeasurer())
    text = "\n".join(lines)
    assert len(rounds_run) == 2, text
    assert "block-ap round 2 at" in text and "(505s for the layers)" in text, text
    assert "stopped after round 1" not in text


def test_the_second_distillation_round_keeps_back_one_measurement_and_one_publication(monkeypatch):
    budgets, lines, _ = run_kd(monkeypatch, 1000.0, GPU_LONGEST, later_remaining=628.0)
    assert len(budgets) == 2, lines
    reserve = constants.STAGE_RESERVE_FACTOR * (4.0 + 33.0)
    assert budgets[1] == pytest.approx(628.0 - reserve)
    assert budgets[1] != pytest.approx(628.0 - 1082.0)
