"""A trimmed block-AP round leaves room for what a round does beside its training steps (quantising a layer, the held-out
error, advancing the activations): on the GPU runs a round took 20 to 50 s longer than the time given for its layers."""
from types import SimpleNamespace

import pytest

from src.core import constants
from src.freeform import alloc, blockap, rounds, route
from tests.test_ff_blockap import data  # noqa: F401  (fixture)
from tests.test_ff_collect import free_c, ready  # noqa: F401  (fixture)
from tests.test_ff_rounds_reserve_measure import GPU_LONGEST, StepClock

LAYERS = 16
BUDGET = 400.0                  # what the clock leaves for the layers of the second round


def test_a_real_round_reports_the_seconds_of_its_layers(ready, data):  # noqa: F811
    task, ms, prepared, state, first, lines = ready
    rnd = blockap.run_round(state, ms, data, free_c(state, ms), alloc.DEFAULT, steps=10, lr=1e-4, log=lambda l: None)
    assert rnd is not None
    assert 0.0 <= rnd.train_seconds <= rnd.seconds


def run(monkeypatch, fake_rnd):
    """Two rounds; after the first the clock leaves room for a trimmed round of BUDGET seconds. Returns the
    layer_seconds of each run_round call and the log."""
    clock = StepClock(1500.0)
    given, lines = [], []
    # the fake measurement takes no time: the base of tail_slack is the longest measurement plus publication seen
    slack = rounds.tail_slack(GPU_LONGEST["measure"] + GPU_LONGEST["publish"])

    class FakeMeasurer:
        longest = dict(GPU_LONGEST)

        def __call__(self, summary, c, alloc_, quantise_seconds, tag="gptq"):
            if len(given) == 1:
                clock.left = BUDGET + slack
            return SimpleNamespace(c=c, ratio=SimpleNamespace(r=1.04, se=0.01), score=1.0, note=tag)

    def fake_round(state, ms, data_, c, alloc_, steps, lr, log, layer_seconds=None, should_stop=None):
        given.append(layer_seconds)
        return fake_rnd

    monkeypatch.setattr(blockap, "prepare_rounds", lambda *a, **k: object())
    monkeypatch.setattr(blockap, "find_lr", lambda *a, **k: (0.01, 0.01))
    monkeypatch.setattr(blockap, "run_round", fake_round)
    monkeypatch.setattr(constants, "FF_ROUND_MAX", 2)
    best = SimpleNamespace(alloc="a", c=1e-4, ratio=SimpleNamespace(r=1.05, se=0.01), priced=1.0, bytes=1, score=2.0)
    state = SimpleNamespace(best=best, trials={"a": [SimpleNamespace(c=1e-5, r=1.01), SimpleNamespace(c=1e-4, r=1.05)]})
    task = SimpleNamespace(target=SimpleNamespace(knee=1.1, penalty_curvature=1.0))
    prepared = SimpleNamespace(regime=SimpleNamespace(rho_cal=0.5))
    ms = SimpleNamespace(n_layers=LAYERS)
    route.run_blockap_rounds(task, ms, None, clock, prepared, state, lines.append, measurer=FakeMeasurer())
    return given, "\n".join(lines)


def test_a_trimmed_round_gives_its_layers_the_budget_minus_the_other_work(monkeypatch):
    given, text = run(monkeypatch, SimpleNamespace(seconds=505.0, train_seconds=461.0, summary=object()))
    assert len(given) == 2, text
    assert given[1] == pytest.approx((BUDGET - 44.0) / LAYERS)
    assert "round 2 trimmed" in text
    assert f"block-ap round 2: {(BUDGET - 44.0) / LAYERS:.0f}s a layer after 44s of other work in a round" in text


def test_a_round_without_train_seconds_is_read_as_no_other_work(monkeypatch):
    given, text = run(monkeypatch, SimpleNamespace(seconds=505.0, summary=object()))
    assert len(given) == 2, text
    assert given[1] == pytest.approx(BUDGET / LAYERS)


def test_no_round_starts_when_the_layers_would_get_less_than_the_minimum_share_of_the_training_time(monkeypatch):
    given, text = run(monkeypatch, SimpleNamespace(seconds=505.0, train_seconds=300.0, summary=object()))
    assert (BUDGET - 205.0) / LAYERS < constants.FF_ROUND_MIN_TRIM * 300.0 / LAYERS
    assert len(given) == 1, text
    assert "block-ap stopped after round 1" in text
