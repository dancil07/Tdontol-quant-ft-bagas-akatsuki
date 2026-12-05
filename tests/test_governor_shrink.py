"""An out-of-memory error shrinks the step: twice the parts at least, until one row a part with every layer checkpointed;
only a failure there ends the stage."""
import pytest
import torch

from src.core import constants
from src.core.governor import Governor, StepPlan, plan_layers
from src.fixed import e2e
from src.freeform import kd
from tests.test_e2e_loop import Stage
from tests.test_ff_collect import free_c, ready  # noqa: F401
from tests.test_ff_kd import clock_for, tensors_at

GIB = 2 ** 30


@pytest.fixture(autouse=True)
def small_data(monkeypatch):
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 16)


def test_the_plan_after_one_and_two_out_of_memory_calls_has_twice_and_four_times_the_parts():
    g = Governor(26, 174_000.0, lambda: 40 * GIB)
    assert g.plan(8192, 48).parts == 1
    g.on_oom()
    assert g.plan(8192, 48).parts == 2
    g.on_oom()
    assert g.plan(8192, 48).parts == 4
    assert g.bytes_per_token_layer == pytest.approx(174_000.0 * constants.E2E_OOM_GROWTH ** 2)       # the estimate still grows


def test_the_parts_grow_without_a_gpu_budget_too_and_stop_at_one_row_with_every_layer_checkpointed():
    g = Governor(4, 1.0, lambda: None)
    assert g.plan(100, 3) == StepPlan(0, 1)
    g.on_oom()
    assert g.plan(100, 3) == StepPlan(0, 2)
    g.on_oom()
    assert g.plan(100, 3) == StepPlan(0, 3)                      # one row a part; every layer is still free to checkpoint
    g.on_oom()
    assert g.plan(100, 3) == StepPlan(4, 3)                      # the last resort: every layer checkpointed


def test_the_shrink_is_kept_for_the_next_steps():
    g = Governor(26, 174_000.0, lambda: 40 * GIB)
    g.plan(8192, 48)
    g.on_oom()
    assert g.plan(4096, 24).parts >= 2


def test_the_loss_holds_one_chunk_not_the_whole_part():
    row = constants.E2E_LOSS_BYTES_PER_LOGIT * 256_000
    chunk = max(1, constants.LOSS_CHUNK_ELEMENTS // 256_000)
    # per-token figure: 8192 positions of 256k logits would hold 33 GB; one chunk holds about 4 GB
    old = plan_layers(8192, 48, 26, 184_320.0, 40 * GIB, fixed_bytes_per_token=row)
    new = plan_layers(8192, 48, 26, 184_320.0, 40 * GIB, loss_row_bytes=row, loss_chunk_positions=chunk)
    assert new[1] == 1 and old[1] >= 1 and new[0] < old[0]       # fewer layers need checkpointing
    assert plan_layers(8192, 48, 26, 184_320.0, 40 * GIB, loss_row_bytes=row, loss_chunk_positions=chunk) == \
        plan_layers(8192, 48, 26, 184_320.0, 40 * GIB, loss_row_bytes=row, loss_chunk_positions=chunk, min_parts=1)
    assert plan_layers(8192, 48, 26, 184_320.0, 40 * GIB, loss_row_bytes=row, loss_chunk_positions=chunk, min_parts=4)[1] == 4


def test_the_governor_observation_leaves_out_the_chunk():
    row, chunk, tokens = 1000.0, 10, 100
    a = Governor(8, 5.0, lambda: 10 ** 9)
    b = Governor(8, 5.0, lambda: 10 ** 9, loss_row_bytes=row, loss_chunk_positions=chunk)
    a.observe(tokens, 3, tokens * 4 * 50)
    b.observe(tokens, 3, tokens * 4 * 50 + row * chunk)
    assert b.bytes_per_token_layer == pytest.approx(a.bytes_per_token_layer)


class Spy:
    """Records the parts of the last plan so a fake loss can fail until the plan is small enough (four parts, or one row
    a part when the batch has fewer rows)."""
    parts = 0
    rows = 0

    @property
    def fits(self):
        return self.parts >= min(4, self.rows)


def test_a_distillation_step_that_runs_out_of_memory_until_four_parts_completes(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms) * 30
    gov = Governor(ms.n_layers, 1.0, lambda: None)
    real_plan = gov.plan
    seen = Spy()

    def plan(tokens, rows):
        out = real_plan(tokens, rows)
        seen.parts, seen.rows = out.parts, rows
        return out
    gov.plan = plan
    real = kd.kd_loss
    ooms = {"n": 0}

    def fake(*a, **k):
        if not seen.fits:
            ooms["n"] += 1
            raise torch.OutOfMemoryError("simulated")
        return real(*a, **k)
    monkeypatch.setattr(kd, "kd_loss", fake)
    clock, tick = clock_for()
    out = []
    res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, out.append,
                    budget_seconds=40.0, token_budget=256, on_step=tick, governor=gov)
    assert res is not None and res.steps >= 16 and ooms["n"] >= 2
    text = "\n".join(out)
    assert "qc.e2e: out of memory: 2 parts a step now" in text and "qc.e2e: out of memory: 4 parts a step now" in text
    assert "kd stopped" not in text


def test_a_distillation_step_that_never_fits_ends_the_round_only_at_one_row_with_every_layer_checkpointed(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready
    c = free_c(state, ms) * 30
    gov = Governor(ms.n_layers, 1.0, lambda: None)
    monkeypatch.setattr(kd, "kd_loss", lambda *a, **k: (_ for _ in ()).throw(torch.OutOfMemoryError("simulated")))
    clock, tick = clock_for()
    out = []
    res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, c), state.teacher, "normal", clock, out.append,
                    budget_seconds=40.0, token_budget=256, on_step=tick, governor=gov)
    assert res is None                                              # an aborted round gives no candidate
    text = "\n".join(out)
    assert "kd stopped at step 0" in text and "one row a part" in text and gov.plan(256, 3).checkpointed == ms.n_layers


def test_an_end_to_end_step_that_runs_out_of_memory_until_four_parts_completes(tmp_path, monkeypatch):
    s = Stage(tmp_path)
    seen = Spy()
    real_plan = e2e.governor.Governor.plan

    def plan(self, tokens, rows):
        out = real_plan(self, tokens, rows)
        seen.parts, seen.rows = out.parts, rows
        return out
    monkeypatch.setattr(e2e.governor.Governor, "plan", plan)
    real = e2e.step_losses

    def fake(*a, **k):
        if not seen.fits:
            raise torch.OutOfMemoryError("simulated")
        return real(*a, **k)
    monkeypatch.setattr(e2e, "step_losses", fake)
    report = s.run()
    assert report is not None and report.steps > 20
    text = "\n".join(s.lines)
    assert "qc.e2e: out of memory: 2 parts a step now" in text and "qc.e2e: out of memory: 4 parts a step now" in text
    assert "e2e stopped" not in text
