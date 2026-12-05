import dataclasses
import pytest
from src.core import constants
from src.core.clock import Clock
from src.core.probes import Regime
from src.core.publish import Publisher, verify_output
from src.freeform import alloc, measure, route
from src.freeform.search import Trial
from tests.test_ff_collect import ready

def staged(ready, tmp_path, memorised=True):
    task, ms, prepared, state, first, lines = ready
    task = dataclasses.replace(task, output_dir=tmp_path / "out", scratch_dir=tmp_path / "scratch")
    prepared = dataclasses.replace(prepared, regime=Regime(0.5 if memorised else 0.95, 0.5, memorised))      # the freeform path reads rho_cal
    pub = Publisher(task.output_dir, task.scratch_dir, "t1", "freeform", None)
    state.best = measure.Candidate(c=state.c0, alloc=alloc.DEFAULT, summary=None, ratio=None, priced=1.01, bytes=10 ** 9,
                                   score=1e9, published=True)
    state.trials = {alloc.DEFAULT: [Trial(state.c0 / 3, 1.004, 1.007, 2e9), Trial(state.c0, 1.02, 1.023, 1e9)]}
    return task, ms, prepared, state, pub

def test_rounds_run_publish_and_stop_at_the_round_limit(ready, tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "FF_BLOCKAP_MAX_STEPS", 40); monkeypatch.setattr(constants, "FF_BLOCKAP_LR_PROBE_STEPS", 8)
    monkeypatch.setattr(constants, "FF_ROUND_MAX", 3)
    task, ms, prepared, state, pub = staged(ready, tmp_path); lines = []
    out = route.run_blockap_rounds(task, ms, pub, Clock(10.0), prepared, state, lines.append, seq_tokens=64)   # real clock, loose budget
    text = "\n".join(lines)
    assert len(out) == 3 and "qc.freeform: block-ap lr" in text and text.count("qc.freeform: block-ap round") >= 3
    assert all(c.note.startswith("blockap c=") for c in out) and all(c.ratio is not None for c in out)
    assert [c.c for c in out] == sorted(c.c for c in out) or len({c.c for c in out}) == 3
    if any(c.published for c in out):
        assert verify_output(task.output_dir, "t1", "freeform", None) is None
        assert state.best is min((c for c in out if c.published), key=lambda c: c.score)

def test_rounds_are_skipped_without_sequences(ready, tmp_path):
    task, ms, prepared, state, pub = staged(ready, tmp_path); lines = []
    assert route.run_blockap_rounds(task, ms, pub, Clock(10.0), prepared, state, lines.append, seq_tokens=10 ** 6) == []
    assert any("block-ap skipped: not enough sequences" in l for l in lines)

def test_rounds_are_skipped_outside_the_memorised_regime(ready, tmp_path):
    task, ms, prepared, state, pub = staged(ready, tmp_path, memorised=False); lines = []
    assert route.run_blockap_rounds(task, ms, pub, Clock(10.0), prepared, state, lines.append, seq_tokens=64) == []
    assert any("block-ap skipped" in l for l in lines)

def test_rounds_stop_when_the_clock_has_no_room(ready, tmp_path):
    task, ms, prepared, state, pub = staged(ready, tmp_path); lines = []
    assert route.run_blockap_rounds(task, ms, pub, Clock(0.017), prepared, state, lines.append, seq_tokens=64) == []   # 61 s: one second left
