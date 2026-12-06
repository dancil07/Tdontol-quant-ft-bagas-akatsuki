"""The aimed rounds (Bidik-Pulih) and the round-time rules together, under a real clock that the fakes move.
The point set is run c1f46a95 (RESCOPE-2 lock §4): c_s 4.046e-05, r_s 1.03468, e_target 0.0355, landing 1 + (1 - f) * pre_error
with f 0.35. The clock is a real `Clock` whose `now` is the fake time that `route.time` also reads, so a round and a
measurement cost exactly the seconds the fakes add: layers 500 s (450 s of training), post 40 s, one measurement + one
publication 4 + 33 s, hence tail_slack(max(40, 37)) = 60 s and the floor 0.7 x 500 s = 350 s."""
import dataclasses
from types import SimpleNamespace

import pytest
import torch

from src.core import ablate, constants
from src.core.clock import Clock
from src.core.loss import Ratio, price_z
from src.freeform import alloc, blockap, measure, recovery, rounds, route
from src.freeform.search import Trial
from tests.test_ff_aim_route import CURV, F_TRUE, KNEE, POINTS
from tests.test_ff_collect import ready  # noqa: F401  (fixture)
from tests.test_ff_rounds_stage import staged
from tests.test_ff_speed import _cast_teacher_blocks, _restore_teacher_blocks

SE, LAYERS, TRAIN, POST = 0.002, 500.0, 450.0, 40.0
LONGEST = {"evaluate": 508.0, "measure": 4.0, "publish": 33.0}
STOP_LINE = "qc.freeform: block-ap stopped after round {n}: {left}s left, the last round's layers 500s and post 40s"
CUT_LINE = "qc.freeform: block-ap round {n} cut by the clock"       # route.py:795
AIM_DONE = "qc.aim: rounds done after round"                        # route.py:848


class FakeTime:
    """route.time and the Clock's `now`: it moves only when a fake round or a fake measurement says so."""
    def __init__(self):
        self.now = 1_000_000.0

    def time(self):
        return self.now


@pytest.fixture(autouse=True)
def fresh_reading():
    ablate.reset(); yield; ablate.reset()


def run(ready, tmp_path, monkeypatch, remaining0, cut_round=None, rounds_max=6):  # noqa: F811
    """run_blockap_rounds with the heavy parts faked; `remaining0` seconds on the clock at the start (exit reserve
    already taken off). Returns (c of each run_round call, log lines, state, returned candidates, clock)."""
    monkeypatch.setattr(constants, "FF_ROUND_MAX", rounds_max)
    ft = FakeTime(); monkeypatch.setattr(route, "time", ft)
    clock = Clock((remaining0 + constants.EXIT_RESERVE_SECONDS) / 3600.0, now=ft.time)
    assert clock.remaining() == pytest.approx(remaining0)
    task, ms, prepared, state, pub = staged(ready, tmp_path)
    task = dataclasses.replace(task, target=SimpleNamespace(knee=KNEE, penalty_curvature=CURV))
    state.trials = {state.best.alloc: [Trial(c, r, r, 1e9) for c, r in POINTS]}
    c_s, r_s = POINTS[-1]
    state.best = dataclasses.replace(state.best, c=c_s, ratio=Ratio(r_s, SE, 100))
    p = recovery.fit_exponent(POINTS)
    ran, lines = [], []
    monkeypatch.setattr(blockap, "prepare_rounds", lambda *a, **k: object())
    monkeypatch.setattr(blockap, "find_lr", lambda *a, **k: (1e-3, 0.01))

    def run_round(state_, ms_, data_, c, alloc_, steps, lr, log, layer_seconds=None, should_stop=None):
        ran.append(c)
        if cut_round == len(ran):                      # the clock runs out in the middle of the round
            ft.now += clock.remaining() + 1.0
            assert should_stop()
            return None
        ft.now += LAYERS
        return SimpleNamespace(summary=None, seconds=LAYERS, train_seconds=TRAIN)

    monkeypatch.setattr(blockap, "run_round", run_round)

    def measurer(summary, c, alloc_, seconds, tag="blockap"):
        ft.now += POST
        r = 1 + (1 - F_TRUE) * (r_s - 1) * (c / c_s) ** p
        cand = measure.Candidate(c=c, alloc=alloc.DEFAULT, summary=None, ratio=Ratio(r, SE, 100), priced=r, bytes=10 ** 6,
                                 score=r, note=tag, published=True)
        if cand.score < state.best.score:              # what the real measurer's _keep_best does for a published candidate
            state.best = cand
        return cand
    measurer.longest = dict(LONGEST)
    out = route.run_blockap_rounds(task, ms, pub, clock, prepared, state, lines.append, seq_tokens=64, measurer=measurer)
    return ran, lines, state, out, clock


def test_A_the_clock_gives_one_round_and_round_time_stops_it_with_the_aim_on(ready, tmp_path, monkeypatch):  # noqa: F811
    ran, lines, state, out, clock = run(ready, tmp_path, monkeypatch, remaining0=900.0)
    left = round(clock.remaining())                    # 900 - 500 - 40 = 360 < 500 + 60 and 360 - 60 < 0.7 x 500
    assert left == 360 and len(ran) == 1 and len(out) == 1
    assert STOP_LINE.format(n=1, left=left) in lines                                    # route.py:817
    r1 = out[0].ratio.r
    assert f"qc.aim: round 1 landed r={r1:.5f} recovery=" in "\n".join(lines)           # route.py:807
    assert not any(AIM_DONE in l for l in lines) and not any(CUT_LINE.format(n=1) == l for l in lines)
    assert state.best is out[0] and state.best.c == pytest.approx(ran[0]) and state.best.published
    assert any(l.startswith("qc.aim: round 1 c=") for l in lines)                       # the aim was on, not the HEAD ladder


def test_B_the_clock_gives_two_rounds_and_round_two_runs_at_the_aimed_c(ready, tmp_path, monkeypatch):  # noqa: F811
    ran, lines, state, out, clock = run(ready, tmp_path, monkeypatch, remaining0=1200.0)
    text = "\n".join(lines)
    assert len(ran) == 2 and len(out) == 2
    # the proposal of rounds.next_aimed_c after round 1, derived here from the same inputs
    c_s, r_s = POINTS[-1]
    aim = rounds.aim_from(POINTS, c_s, r_s)
    rounds.observe(aim, ran[0], out[0].ratio.r)
    e_target = rounds.aim_target(rounds.round_target(KNEE, CURV, SE, price_z("normal")), KNEE)
    nxt = rounds.next_aimed_c(aim, e_target, [(ran[0], out[0].ratio.r)])
    assert nxt is not None
    assert ran[1] == pytest.approx(nxt[0], rel=1e-9)
    assert any(l.startswith(f"qc.aim: round 2 c={nxt[0]:.4g} ") for l in lines)         # route.py:853
    left = round(clock.remaining())                    # 1200 - 2 x 540 = 120
    assert left == 120 and STOP_LINE.format(n=2, left=left) in lines                    # round-time stop, route.py:817
    assert AIM_DONE not in text and "block-ap stopped after round 1" not in text


def test_C_round_two_cut_by_the_clock_keeps_round_one_published(ready, tmp_path, monkeypatch):  # noqa: F811
    ran, lines, state, out, clock = run(ready, tmp_path, monkeypatch, remaining0=1200.0, cut_round=2)
    assert len(ran) == 2 and len(out) == 1             # round 2 started, was cut, produced no candidate
    assert CUT_LINE.format(n=2) in lines               # route.py:795
    assert state.best is out[0] and state.best.c == pytest.approx(ran[0]) and state.best.published
    assert any(l.startswith(f"qc: final: c={ran[0]:.4g} ") for l in lines)             # the last line names round 1's c
    assert not any("landed r=" in l and "round 2" in l for l in lines)


def test_find_lr_lines_reach_the_route_log(ready, tmp_path, monkeypatch):  # noqa: F811
    """find_lr logs `qc.speed: teacher_once off: teacher dtype <a> is not <b>` (blockap.py:388) when the teacher block's
    dtype is not the dtype of the stored inputs. run_blockap_rounds must hand its own `log` to find_lr (route.py:775)."""
    task, ms, prepared, state, pub = staged(ready, tmp_path)
    rows = blockap.prepare_rounds(state, ms, prepared, seq_tokens=64)                # prepared with the teacher as it is
    assert rows is not None
    saved = _cast_teacher_blocks(state, ms, torch.float32)
    try:
        monkeypatch.setattr(blockap, "prepare_rounds", lambda *a, **k: rows)
        monkeypatch.setattr(blockap, "run_round", lambda *a, **k: None)               # stop after the probe
        lines = []
        route.run_blockap_rounds(task, ms, pub, Clock(10.0), prepared, state, lines.append, seq_tokens=64)
    finally:
        _restore_teacher_blocks(saved)
    want = "qc.speed: teacher_once off: teacher dtype torch.float32 is not torch.bfloat16"
    assert lines.count(want) == 1 and any(l.startswith("qc.freeform: block-ap lr ") for l in lines)
