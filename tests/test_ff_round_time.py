"""Round 1 of the block-AP rounds is bounded per layer, and the time kept back after a round is measured: log 5 Dec
783a4147 (`(480s for the layers)` -> `ff block-ap total 627.9s`; `stopped after round 1: 529s left, the last round's
layers 628s and post 74s`)."""
from types import SimpleNamespace

import pytest

from src.core import constants
from src.freeform import alloc, blockap, rounds, route
from tests.test_ff_blockap import data  # noqa: F401  (fixture)
from tests.test_ff_collect import free_c, ready  # noqa: F401  (fixture)
from tests.test_ff_rounds_reserve_measure import GPU_LONGEST, StepClock


def test_tail_slack_is_the_measured_post_time_with_a_floor():
    assert rounds.tail_slack(74) == 111.0
    assert rounds.tail_slack(10) == 30.0
    assert rounds.tail_slack(20) == 30.0
    assert rounds.tail_slack(0) == 30.0


def test_next_layers_budget_with_the_measured_slack():
    assert rounds.next_layers_budget(624, 533, rounds.tail_slack(74)) == 513
    assert rounds.next_layers_budget(37, 513, rounds.tail_slack(74)) is None


class FakeTime:
    """route.time with a clock the fake measurer moves."""
    def __init__(self):
        self.now = 1000.0

    def time(self):
        return self.now


def run(monkeypatch, n_layers, remaining, step_seconds, round_seconds, post, after_round1, max_rounds=2):
    """Runs run_blockap_rounds with fakes. Returns the (steps, layer_seconds) of each run_round call and the log."""
    clock = StepClock(remaining)
    calls, lines = [], []
    fake_time = FakeTime()
    monkeypatch.setattr(route, "time", fake_time)
    reserve = constants.STAGE_RESERVE_FACTOR * (GPU_LONGEST["measure"] + GPU_LONGEST["publish"])
    assert reserve == 74.0

    class FakeMeasurer:
        longest = dict(GPU_LONGEST)

        def __call__(self, summary, c, alloc_, quantise_seconds, tag="gptq"):
            fake_time.now += post
            if len(calls) == 1:
                clock.left = after_round1
            return SimpleNamespace(c=c, ratio=SimpleNamespace(r=1.04, se=0.01), score=1.0, note=tag)

    def fake_round(state, ms, data_, c, alloc_, steps, lr, log, layer_seconds=None, should_stop=None):
        calls.append((steps, layer_seconds))
        seconds, train = round_seconds(layer_seconds)
        return SimpleNamespace(seconds=seconds, train_seconds=train, summary=object())

    monkeypatch.setattr(blockap, "prepare_rounds", lambda *a, **k: object())
    monkeypatch.setattr(blockap, "find_lr", lambda *a, **k: (0.01, step_seconds))
    monkeypatch.setattr(blockap, "run_round", fake_round)
    monkeypatch.setattr(constants, "FF_ROUND_MAX", max_rounds)
    best = SimpleNamespace(alloc="a", c=1e-4, ratio=SimpleNamespace(r=1.05, se=0.01), priced=1.0, bytes=1, score=2.0)
    state = SimpleNamespace(best=best, trials={"a": [SimpleNamespace(c=1e-5, r=1.01), SimpleNamespace(c=1e-4, r=1.05)]})
    task = SimpleNamespace(target=SimpleNamespace(knee=1.1, penalty_curvature=1.0))
    prepared = SimpleNamespace(regime=SimpleNamespace(rho_cal=0.5))
    ms = SimpleNamespace(n_layers=n_layers)
    route.run_blockap_rounds(task, ms, None, clock, prepared, state, lines.append, measurer=FakeMeasurer())
    return calls, "\n".join(lines)


def log_783a4147_round(layer_seconds):
    """68 s of preparation are inside the 53 s of other work below; a layer takes 15.2 s of steps and 2.0 s of other
    work unbounded (17.2 s), else the bound; about 50 s are outside the layer bound (embedding, first input, head)."""
    per_layer = 17.2 if layer_seconds is None else min(layer_seconds, 17.2)
    return 53.0 + 32 * per_layer, 32 * per_layer


def test_round_1_gets_a_time_per_layer_and_the_steps_stay_the_upper_bound(monkeypatch):
    remaining = 480.0 / 0.39                           # first_layers_budget = 480 s (the reserve of 74 s does not bind)
    calls, text = run(monkeypatch, 32, remaining, 0.0152, log_783a4147_round, post=74.0, after_round1=624.0)
    assert len(calls) == 2, text
    steps, layer_seconds = calls[0]
    assert layer_seconds == pytest.approx(480.0 / 32)
    assert steps == rounds.steps_for(480.0, 32, 0.0152) == 984        # unchanged: the cap from the step time


def test_the_783a4147_scenario_round_1_is_533_seconds_and_round_2_runs(monkeypatch):
    remaining = 480.0 / 0.39
    seconds_seen = []

    def recording(layer_seconds):
        out = log_783a4147_round(layer_seconds)
        seconds_seen.append(out[0])
        return out

    calls, text = run(monkeypatch, 32, remaining, 0.0152, recording, post=74.0, after_round1=624.0)
    assert seconds_seen[0] == pytest.approx(533.0, abs=15.0)
    assert len(calls) == 2, text
    assert "stopped after round 1" not in text
    assert calls[1][1] >= 0.9 * calls[0][1]            # about 96 %
    assert "round 2 trimmed" in text


def test_the_time_kept_back_is_1_5_times_the_measured_post_time(monkeypatch):
    # 600 s left after round 1: with the post time 74 s the slack is 111 s and 489 s are 0.92 x 533 (a trimmed round); with
    # the old max(post, reserve) = 74 s the round would have had 526 s.
    calls, text = run(monkeypatch, 32, 480.0 / 0.39, 0.0152, log_783a4147_round, post=74.0, after_round1=600.0)
    assert len(calls) == 2, text
    assert calls[1][1] == pytest.approx((600.0 - 111.0 - 53.0) / 32)


def test_a_small_model_is_not_bound_by_the_layer_time(monkeypatch):
    # 4 layers at 12.3 ms a step: 57 s a layer is far more than 1488 steps need
    calls, text = run(monkeypatch, 4, 600.0, 0.0123, lambda ls: (60.0, 50.0), post=10.0, after_round1=0.0, max_rounds=1)
    steps, layer_seconds = calls[0]
    assert steps == constants.FF_BLOCKAP_MAX_STEPS
    assert layer_seconds == pytest.approx(rounds.first_layers_budget(600.0) / 4)
    assert layer_seconds > constants.FF_BLOCKAP_MAX_STEPS * 0.0123             # 58.5 s a layer > 18.3 s of steps


def test_a_real_round_with_room_to_spare_runs_every_step(ready, data):  # noqa: F811
    task, ms, prepared, state, first, lines = ready
    rnd = blockap.run_round(state, ms, data, free_c(state, ms), alloc.DEFAULT, steps=12, lr=1e-4, log=lambda l: None,
                            layer_seconds=57.0)
    assert rnd is not None and all(r.steps == 12 for r in rnd.results)
