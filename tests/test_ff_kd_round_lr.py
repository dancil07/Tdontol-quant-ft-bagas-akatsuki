"""A short scale-distillation round uses a larger peak rate, so that the scales travel as far as in the long round."""
import math

import pytest
import torch

from src.core import constants
from src.freeform import kd
from tests.test_ff_collect import free_c, ready  # noqa: F401  (module fixture)
from tests.test_ff_kd import clock_for, tensors_at


@pytest.fixture(autouse=True)
def small_data(monkeypatch):
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 16)


def test_round_lr_values():
    assert kd.round_lr(1434) == constants.KD_LR and kd.round_lr(5000) == constants.KD_LR
    assert kd.round_lr(236) == pytest.approx(constants.KD_LR * 1434 / 236) and kd.round_lr(236) == pytest.approx(6.08e-4, rel=1e-2)
    assert kd.round_lr(50) == constants.KD_LR_MAX
    assert kd.round_lr(0) == constants.KD_LR_MAX


def test_run_kd_uses_the_rate_for_its_planned_total(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms) * 30
    recorded = []
    real_step = torch.optim.Adam.step

    def step(self, *a, **k):
        recorded.append(self.param_groups[0]["lr"])
        return real_step(self, *a, **k)
    monkeypatch.setattr(torch.optim.Adam, "step", step)
    clock, tick = clock_for()
    out = []
    res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, out.append,
                    budget_seconds=40.0, token_budget=256, on_step=tick)
    assert res is not None
    planned = [l for l in out if "steps planned, peak rate" in l]
    assert len(planned) == 1
    total = int(planned[0].split("qc.e2e: kd: ")[1].split(" steps")[0])
    peak = kd.round_lr(total)
    assert planned[0] == f"qc.e2e: kd: {total} steps planned, peak rate {peak:.1e}"
    print("mini run: total", total, "peak", peak, "steps taken", res.steps)
    assert len(recorded) == res.steps - res.skipped
    timing = kd._TIMING_STEPS
    assert recorded[:timing] == [constants.KD_LR] * timing                            # the timing steps keep KD_LR
    for k in range(timing + 1, len(recorded) + 1):                                    # the rate of step k is set after step k - 1
        want = peak * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (k - 1) / total)))
        assert recorded[k - 1] == pytest.approx(want, abs=1e-12, rel=0)
