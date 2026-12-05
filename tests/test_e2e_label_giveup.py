"""The label stage gives up and returns to distillation when it makes the held-out loss worse (S12-F4)."""

import pytest
import torch

from src.core.loss import example_losses
from src.fixed import e2e
from tests.test_e2e_loop import Stage, clean


def _patch_label_val(monkeypatch, shift):
    """While the label stage is on, the evaluation reads the best val so far plus `shift`."""
    real = e2e._Loop.evaluate

    def evaluate(self):
        val, r = real(self)
        return (self.best.val + shift, r) if self.in_label else (val, r)

    monkeypatch.setattr(e2e._Loop, "evaluate", evaluate)


def test_a_worse_label_stage_is_given_up_and_distillation_goes_on(tmp_path, monkeypatch):
    _patch_label_val(monkeypatch, 10.0)
    s = Stage(tmp_path, memorised=False)
    report = s.run()
    text = "\n".join(s.lines)
    assert report.label_stage and report.label_given_up
    assert text.count("e2e label stage: 1.00 label CE + 0.00 KD from") == 1          # no re-entry
    given = [i for i, l in enumerate(s.lines) if l.startswith("e2e label stage given up: val ")]
    assert len(given) == 1
    assert "is worse than" in s.lines[given[0]] and s.lines[given[0]].endswith("at its start; back to distillation")
    steps_before = [l for l in s.lines[:given[0]] if l.startswith("e2e step ")]
    steps_after = [l for l in s.lines[given[0]:] if l.startswith("e2e step ")]
    assert any(" ce " in l for l in steps_before)                                    # the label stage had begun
    assert steps_after and not any(" ce " in l for l in steps_after)                 # KD steps again
    with torch.no_grad():
        final = float(example_losses(s.state.model, list(s.prepared.calibration.examples), "cpu", 4096).mean())
    assert final == pytest.approx(report.best_val if report.picked != "average" else final, rel=1e-6)
    clean(s)


def test_a_better_label_stage_runs_as_before(tmp_path, monkeypatch):
    _patch_label_val(monkeypatch, -0.01)
    s = Stage(tmp_path, memorised=False)
    report = s.run()
    text = "\n".join(s.lines)
    assert report.label_stage and not report.label_given_up
    assert "given up" not in text
    steps = [l for l in s.lines if l.startswith("e2e step ")]
    assert " ce " in steps[-1]                                                       # the label stage ran to the end
    clean(s)
