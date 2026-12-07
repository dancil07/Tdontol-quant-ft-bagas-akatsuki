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


def run(monkeypatch, n_layers, remaining, step_seconds, round_seconds, post, after_round1, max_rounds=2, longest=None):
    """Runs run_blockap_rounds with fakes. Returns the (steps, layer_seconds) of each run_round call and the log."""
    clock = StepClock(remaining)
    calls, lines = [], []
    start_longest = dict(longest or GPU_LONGEST)
    fake_time = FakeTime()
    monkeypatch.setattr(route, "time", fake_time)
    reserve = constants.STAGE_RESERVE_FACTOR * (GPU_LONGEST["measure"] + GPU_LONGEST["publish"])
    assert reserve == 74.0

    class FakeMeasurer:
        longest = dict(start_longest)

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
    monkeypatch.setattr(constants, "FF_ROUND_PLAN_TRIM", 2.0)     # these scenarios are two-round plans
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
    remaining = 480.0 / constants.FF_ROUND_FIRST_SHARE                           # first_layers_budget = 480 s (the reserve of 74 s does not bind)
    calls, text = run(monkeypatch, 32, remaining, 0.0152, log_783a4147_round, post=74.0, after_round1=624.0)
    assert len(calls) == 2, text
    steps, layer_seconds = calls[0]
    assert layer_seconds == pytest.approx(480.0 / 32)
    assert steps == rounds.steps_for(480.0, 32, 0.0152) == 984        # unchanged: the cap from the step time


def test_the_783a4147_scenario_round_1_is_533_seconds_and_round_2_runs(monkeypatch):
    remaining = 480.0 / constants.FF_ROUND_FIRST_SHARE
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
    calls, text = run(monkeypatch, 32, 480.0 / constants.FF_ROUND_FIRST_SHARE, 0.0152, log_783a4147_round, post=74.0, after_round1=600.0)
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


def test_a_round_keeps_back_one_measurement_and_one_publication_after_a_round_that_was_not_published(monkeypatch):
    # round 1 was not published: its post is only the measurement (6 s); a publication of 83 s was seen before (log
    # 5 Dec 783a4147): the base is 6 + 83 = 89 s, the slack 133.5 s, not 30 s
    longest = {"evaluate": 74.0, "measure": 6.0, "publish": 83.0}
    assert rounds.tail_slack(89) == 133.5
    assert rounds.next_layers_budget(624, 533, 133.5) == 490.5
    calls, text = run(monkeypatch, 32, 480.0 / constants.FF_ROUND_FIRST_SHARE, 0.0152, log_783a4147_round, post=6.0, after_round1=624.0, longest=longest)
    assert len(calls) == 2, text
    assert calls[1][1] == pytest.approx((624.0 - 133.5 - 53.0) / 32)          # the old base 6 s gave (624 - 30 - 53) / 32
    assert "stopped after round 1" not in text


# The simulated timeline of the verifier probe: the post of every round ends before the exit time whatever the pattern of
# published and unpublished rounds. Numbers: log 5 Dec 783a4147 (measure ~6 s, publication 69-83 s).
LAYERS, OTHER, STEP, LAYER_OTHER = 32, 53.0, 0.0152, 2.0
MEASURE, PUBLISH = 6.0, 83.0


class Sim:
    def __init__(self, remaining):
        self.t, self.exit_at = 0.0, remaining

    def remaining(self):
        return max(0.0, self.exit_at - self.t)

    def elapsed(self):
        return self.t

    def time(self):
        return 1000.0 + self.t


def simulate(monkeypatch, remaining0, published, other_later):
    sim = Sim(remaining0)
    posts, seen = [], []

    class Measurer:
        longest = {"evaluate": 74.0, "measure": MEASURE, "publish": PUBLISH}

        def __call__(self, summary, c, alloc_, quantise_seconds, tag="gptq"):
            k = len(posts)
            pub = published[k] if k < len(published) else published[-1]
            sim.t += MEASURE + (PUBLISH if pub else 0.0)
            posts.append(sim.t - sim.exit_at)             # > 0: this post ended after the exit time
            return SimpleNamespace(c=c, ratio=SimpleNamespace(r=1.04, se=0.01), score=1.0, note=tag)

    def fake_round(state, ms, data_, c, alloc_, steps, lr, log, layer_seconds=None, should_stop=None):
        other = OTHER if not seen else other_later
        natural = steps * STEP + LAYER_OTHER
        per = natural if layer_seconds is None else min(layer_seconds, natural)
        secs = other + LAYERS * per
        seen.append((steps, layer_seconds, secs))
        if sim.t + secs >= sim.exit_at:
            sim.t = sim.exit_at
            return None
        sim.t += secs
        return SimpleNamespace(seconds=secs, train_seconds=LAYERS * per, summary=object())

    with monkeypatch.context() as m:
        m.setattr(route, "time", sim)
        m.setattr(blockap, "prepare_rounds", lambda *a, **k: object())
        m.setattr(blockap, "find_lr", lambda *a, **k: (0.01, STEP))
        m.setattr(blockap, "run_round", fake_round)
        best = SimpleNamespace(alloc="a", c=1e-4, ratio=SimpleNamespace(r=1.05, se=0.01), priced=1.0, bytes=1, score=2.0)
        state = SimpleNamespace(best=best, trials={"a": [SimpleNamespace(c=1e-5, r=1.01), SimpleNamespace(c=1e-4, r=1.05)]})
        task = SimpleNamespace(target=SimpleNamespace(knee=1.1, penalty_curvature=1.0))
        prepared = SimpleNamespace(regime=SimpleNamespace(rho_cal=0.5))
        route.run_blockap_rounds(task, SimpleNamespace(n_layers=LAYERS), None, sim, prepared, state, lambda line: None,
                                 measurer=Measurer())
    return posts, seen


PATTERNS = {
    "all_published": [True],
    "not_published_then_published": [False, True],
    "alternating": [False, True, False, True, False, True],
}


@pytest.mark.parametrize("extra", [0.0, 10.0])
@pytest.mark.parametrize("pattern", sorted(PATTERNS))
def test_the_post_of_every_round_ends_before_the_exit_time(monkeypatch, pattern, extra):
    worst = -1e9
    for r0 in range(300, 3001, 3):
        posts, _ = simulate(monkeypatch, float(r0), PATTERNS[pattern], OTHER + extra)
        if posts:
            worst = max(worst, max(posts))
    assert worst <= 0.0, f"{pattern} +{extra:.0f}s: a post ends {worst:.1f}s after the exit time"


def test_the_time_probe_of_round_1_leaves_the_shared_generator_untouched(ready, data, monkeypatch):  # noqa: F811
    import torch
    task, ms, prepared, state, first, lines = ready
    seen = []
    real = blockap.train_block

    def spy(*args, **kw):
        g = kw["generator"]
        seen.append((kw["steps"], id(g), g.get_state().clone()))
        return real(*args, **kw)

    monkeypatch.setattr(blockap, "train_block", spy)
    rnd = blockap.run_round(state, ms, data, free_c(state, ms), alloc.DEFAULT, steps=12, lr=1e-4, log=lambda l: None,
                            layer_seconds=57.0)
    assert rnd is not None
    probe, main = seen[0], seen[1]
    assert probe[0] == constants.FF_BLOCKAP_TIME_PROBE_STEPS and main[0] != probe[0]
    assert probe[1] != main[1]                                        # its own generator
    assert torch.equal(main[2], torch.Generator().manual_seed(0).get_state())      # the shared one never moved
