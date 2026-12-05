"""Rounds that keep to their time: the distillation round stops when its seconds are spent, re-plans its step count once
from the steps after the governor's measurements, ends the rounds when it is aborted by out of memory or cut to fewer
than its minimum steps, and the fixed track's loop leaves the time its post-loop work needs."""
import types

import pytest
import torch

from src.core import constants
from src.core.clock import Clock
from src.fixed import e2e, route as fixed_route
from src.freeform import alloc, kd, kdrounds
from tests.test_e2e_loop import Stage
from tests.test_ff_collect import free_c, ready  # noqa: F401
from tests.test_ff_kd import tensors_at


@pytest.fixture(autouse=True)
def small_data(monkeypatch):
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 16)


def stepper(seconds_for_step, hours=1.0):
    """A fake clock that advances by seconds_for_step(step) after every step, only through on_step."""
    t = {"now": 0.0}
    clock = Clock(hours, started_at=0.0, now=lambda: t["now"])
    return clock, (lambda step: t.__setitem__("now", t["now"] + seconds_for_step(step)))


def run(ready, seconds_for_step, budget, **kw):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms) * 30
    clock, tick = stepper(seconds_for_step)
    out = []
    state.kd_keep_seconds = kw.pop("keep", 0.0)
    res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, out.append,
                    budget_seconds=budget, token_budget=256, on_step=tick)
    return res, out, clock


def test_the_step_count_is_replanned_once_from_the_steps_after_the_measurement_phase(ready):
    later = lambda step: 1.0 if step <= 3 else 1.3                     # 30 percent slower after step 3
    res, out, clock = run(ready, later, 60.0)
    planned = [int(l.split("kd: ")[1].split(" steps planned")[0]) for l in out if "steps planned" in l]
    replanned = [int(l.split("kd: ")[1].split(" steps re-planned")[0]) for l in out if "steps re-planned" in l]
    assert len(planned) == 1 and len(replanned) == 1
    assert planned[0] > replanned[0]                                   # the first steps' 1.0 s promised more steps
    spent = 3 * 1.0 + 3 * 1.3                                          # clock at step 6
    assert replanned[0] == 6 + int((60.0 - spent) / 1.3)               # follows the later step time, not the first steps'
    assert res is not None and res.seconds <= 60.0 + 1e-9


def test_a_round_stops_within_its_seconds_and_says_so(ready):
    slower = lambda step: 1.0 if step <= 3 else (1.3 if step <= 6 else 2.5)    # slower again after the re-plan
    res, out, clock = run(ready, slower, 60.0)
    text = "\n".join(out)
    assert res is not None and res.seconds <= 60.0
    line = [l for l in out if "kd stopped at step" in l]
    assert len(line) == 1 and line[0].endswith(": the round's time is spent")
    assert "out of memory" not in text


def test_the_round_also_stops_when_the_time_left_falls_to_what_the_end_of_the_round_needs(ready):
    task, ms, prepared, state, first, lines = ready
    res, out, clock = run(ready, lambda step: 1.0, 1000.0, keep=3600.0 - 60.0 - 25.0)   # the clock holds 25 s above the reserve
    assert res is not None and clock.remaining() >= 3600.0 - 60.0 - (3600.0 - 60.0 - 25.0) - 1e-9
    assert any("kd stopped at step" in l and l.endswith(": the round's time is spent") for l in out)


def test_a_round_cut_to_fewer_than_its_minimum_steps_gives_no_candidate_and_ends_the_rounds(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    jump = lambda step: 1.0 if step <= 3 else 500.0
    out = rounds(ready, monkeypatch, jump)
    text = "\n".join(out)
    assert text.count("kd round 1 at c=") == 1 and "kd round 1 not run or cut short" in text
    assert "kd round 2 at" not in text and "steps are fewer than the 16 a round needs" in text


def test_a_round_aborted_by_out_of_memory_ends_the_rounds_without_a_second_round_at_the_same_c(ready, monkeypatch):
    def boom(*a, **k):
        raise torch.OutOfMemoryError("simulated")
    monkeypatch.setattr(kd, "kd_loss", boom)
    out = rounds(ready, monkeypatch, lambda step: 1.0)
    text = "\n".join(out)
    assert text.count("kd round 1 at c=") == 1 and "kd round 1 not run or cut short" in text
    assert "kd round 2 at" not in text and "one row a part and every layer checkpointed" in text


def rounds(ready, monkeypatch, seconds_for_step):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms)
    points = [types.SimpleNamespace(c=c * 10, r=1.20, se=0.01), types.SimpleNamespace(c=c * 20, r=1.40, se=0.01)]
    best = types.SimpleNamespace(alloc=alloc.DEFAULT, c=c * 20, ratio=types.SimpleNamespace(r=1.4), priced=1.4, bytes=10 ** 8)
    monkeypatch.setattr(state, "best", best, raising=False)
    monkeypatch.setattr(state, "trials", {alloc.DEFAULT: points}, raising=False)
    clock, tick = stepper(seconds_for_step)
    measurer = _Measurer()
    out = []
    kdrounds.run_kd_rounds(types.SimpleNamespace(target=types.SimpleNamespace(knee=1.1)), ms, None, clock, prepared, state,
                           1.0, 1.0, "normal", out.append, on_step=tick, measurer=measurer)
    assert measurer.calls == 0                                          # no candidate was measured
    return out


class _Measurer:
    def __init__(self):
        self.longest = {"evaluate": 1.0, "publish": 1.0}
        self.regime = "normal"
        self.calls = 0

    def __call__(self, *a, **k):
        self.calls += 1
        return types.SimpleNamespace(c=1.0)


# ---- the fixed track ----

def test_the_end_to_end_loop_leaves_the_time_its_post_loop_work_needs(tmp_path, monkeypatch):
    s = Stage(tmp_path, hours=0.05)
    real_losses = e2e.example_losses

    def losses(*a, **k):                                                # one evaluation costs 4 s of the fake clock
        s.now["t"] += 4.0
        return real_losses(*a, **k)

    def publish(task, ms, publisher, state, r, note, log):              # one export costs 6 s
        s.now["t"] += 6.0
        state.export_seconds = max(state.export_seconds, 6.0)
        return True
    monkeypatch.setattr(e2e, "example_losses", losses)
    monkeypatch.setattr(e2e, "publish_if_better", publish)
    report = s.run(eval_seconds=40.0)
    assert report is not None
    measure_seconds = 4.0                                               # run_stages' measure("after e2e") costs one evaluation
    assert s.clock.remaining() >= measure_seconds
    s.now["t"] += measure_seconds                                       # ... and ends before the worker's deadline
    assert s.clock.remaining() >= 0.0


def test_the_loop_reserve_counts_the_evaluations_that_follow_it(tmp_path):
    s = Stage(tmp_path)
    loop = e2e._Loop(s.task, s.ms, s.state, s.prepared, s.clock, s.publisher, s.lines.append, 256, 20.0, None, 0.0, 100.0)
    loop.eval_cost, loop.step_seconds = 4.0, 1.0
    s.state.export_seconds = 6.0
    reserve = max(constants.EXPORT_RESERVE_MIN_SECONDS, constants.EXPORT_RESERVE_FACTOR * 6.0)
    left = reserve + constants.E2E_POST_LOOP_EVALUATIONS * 4.0 + 1.0
    s.now["t"] = s.clock.exit_time() - left - 0.5
    assert not loop.out_of_time()
    s.now["t"] = s.clock.exit_time() - left + 0.5
    assert loop.out_of_time()


def test_no_second_export_when_the_state_is_the_one_already_published():
    st = types.SimpleNamespace(best_note="e2e")
    assert fixed_route.already_published(st, "e2e") and not fixed_route.already_published(st, "e2e-average")
    assert not fixed_route.already_published(types.SimpleNamespace(best_note="blockap"), "e2e")


def test_the_route_does_not_export_a_state_the_stage_published(tmp_path, monkeypatch, capsys):
    from src import worker
    from tests.test_fixed_route import SPEC_W2, fixed_task, instruct_rows
    calls = []
    real = fixed_route.publish_if_better

    def spy(task, ms, publisher, state_, r, note, log):
        calls.append((note, state_.best_note))
        return real(task, ms, publisher, state_, r, note, log)
    monkeypatch.setattr(fixed_route, "publish_if_better", spy)

    def rows(n, offset=0):
        return instruct_rows(n * 8 if n == 300 else n, offset)
    argv, env, ckpt = fixed_task(tmp_path, SPEC_W2, rows=rows)
    argv[argv.index("--hours-to-complete") + 1] = "0.04"
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(constants, "BLOCKAP_MAX_STEPS", 100)
    monkeypatch.setattr(constants, "BLOCKAP_LR_PROBE_STEPS", 10)
    monkeypatch.setattr(constants, "E2E_EVAL_SECONDS", 5.0)
    assert worker.main(argv + ["--attempt", "1"]) == 0
    capsys.readouterr()
    after_e2e = [c for c in calls if c[0] in ("e2e", "e2e-average")]
    assert all(note != held for note, held in after_e2e)                # never offered again under the note it holds
