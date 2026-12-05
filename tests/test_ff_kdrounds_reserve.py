"""run_kd_rounds keeps one evaluation and one publication back before the exit, from the longest ones the task has seen."""
from types import SimpleNamespace

import pytest

from src.core import constants
from src.freeform import kd, kdrounds, route


class FakeClock:
    def __init__(self, remaining):
        self.left = remaining
        self.now = 0.0

    def remaining(self):
        return self.left

    def elapsed(self):
        return self.now


class FakeMeasurer:
    def __init__(self, longest=None):
        self.longest = dict(longest or {"evaluate": 0.0, "publish": 0.0})
        self.regime = "template"
        self.calls = 0

    def __call__(self, summary, c, alloc, quantise_seconds, tag="gptq"):
        self.calls += 1
        return SimpleNamespace(c=c, note=tag)


def run(monkeypatch, clock_seconds, longest=None, later_remaining=None, pass_measurer=True, rounds=2):
    """Run the rounds with a fake clock. The first round leaves `later_remaining` seconds on the clock."""
    budgets, lines = [], []
    clock = FakeClock(clock_seconds)
    measurer = FakeMeasurer(longest)

    def fake_run_kd(state, ms, prepared, tensors, teacher, regime, clk, log, budget_seconds, on_step=None):
        budgets.append(budget_seconds)
        if later_remaining is not None and len(budgets) == 1:
            clk.left = later_remaining
        return SimpleNamespace(price_before=1.5, price_after=1.3, summary=object(), seconds=1.0)

    monkeypatch.setattr(kd, "run_kd", fake_run_kd)
    monkeypatch.setattr(kd, "_labelled_rows", lambda train: [0] * 100)
    monkeypatch.setattr(route, "quantise_for_kd", lambda state, ms, c, alloc: {})
    monkeypatch.setattr(constants, "KD_MAX_ROUNDS", rounds)
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 10)
    if not pass_measurer:
        monkeypatch.setattr(route, "_Measurer", lambda *a, **k: measurer)
    alloc = object()
    state = SimpleNamespace(teacher=None, best=SimpleNamespace(
        alloc=alloc, c=1e-3, ratio=SimpleNamespace(r=1.1), priced=1.1, bytes=1e8), trials={alloc: [
        SimpleNamespace(c=1e-4, r=1.10, se=0.01), SimpleNamespace(c=2e-4, r=1.20, se=0.01)]})
    task = SimpleNamespace(target=SimpleNamespace(knee=1.1))
    prepared = SimpleNamespace(train=[])
    kwargs = {"measurer": measurer} if pass_measurer else {}
    kdrounds.run_kd_rounds(task, None, None, clock, prepared, state, 1.0, 1.0, "template", lines.append, **kwargs)
    return budgets, lines, measurer


def test_a_later_round_keeps_one_evaluation_and_one_publication_back(monkeypatch):
    longest = {"evaluate": 3.0, "publish": 36.0}
    budgets, lines, _ = run(monkeypatch, 1000.0, longest, later_remaining=560.0)
    assert len(budgets) == 2
    reserve = constants.STAGE_RESERVE_FACTOR * 39.0
    assert 0 < budgets[1] <= 560.0 - reserve
    print("later round budget", budgets[1], "of 560 with a reserve of", reserve)


def test_the_first_round_keeps_it_back_too(monkeypatch):
    longest = {"evaluate": 3.0, "publish": 36.0}
    budgets, lines, _ = run(monkeypatch, 100.0, longest, rounds=1)
    reserve = constants.STAGE_RESERVE_FACTOR * 39.0
    assert budgets == [min(constants.KD_FIRST_SHARE * 100.0, 100.0 - reserve)]


def test_no_round_is_started_with_30_seconds_left(monkeypatch):
    budgets, lines, measurer = run(monkeypatch, 30.0, {"evaluate": 3.0, "publish": 36.0})
    assert budgets == [] and measurer.calls == 0


def test_without_the_argument_the_budgets_are_todays(monkeypatch):
    budgets, lines, _ = run(monkeypatch, 1000.0, None, later_remaining=560.0, pass_measurer=False)
    assert budgets == [pytest.approx(constants.KD_FIRST_SHARE * 1000.0), pytest.approx(560.0)]     # no reserve at all
    assert len(budgets) == 2
