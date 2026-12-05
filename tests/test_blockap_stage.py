# tests/test_blockap_stage.py
import numpy as np, pytest, torch
from src.core import constants
from src.core.clock import Clock
from src.fixed import blockap
from tests.test_blockap import W2, plan, setup

def test_plan_steps_reproduces_the_target_logs():
    assert blockap.plan_steps(3532, 26, 0.031) == 1500
    assert blockap.plan_steps(3531, 32, 0.052) == 800
    assert blockap.plan_steps(5334, 36, 0.074) == 800
    assert blockap.plan_steps(30, 26, 0.05) == 0 and blockap.plan_steps(400, 26, 0.05) == 100

def test_lr_finder_rejects_a_diverging_candidate(tmp_path, monkeypatch):
    ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = setup(tmp_path)
    monkeypatch.setattr(constants, "BLOCKAP_LR_GRID", (1.0, 1e5))
    codes = [m.codes.clone() for m in blockap.block_quant(sb[0])]
    lr_q, lr_w, step_s = blockap.find_lr(sb[0], tb[0], fp_in, q_in, torch.arange(0, 36), torch.arange(36, 40), calls.kwargs[0], 2,
                                         torch.Generator().manual_seed(0))
    assert (lr_q, lr_w) == (constants.BLOCKAP_LR_QUANT, constants.BLOCKAP_LR_WEIGHT_2BIT) and step_s > 0
    assert all(torch.equal(m.codes, c) and m.mode == "frozen" for m, c in zip(blockap.block_quant(sb[0]), codes))
    assert blockap.find_lr(sb[0], tb[0], fp_in, q_in, torch.arange(0, 36), torch.arange(36, 40), calls.kwargs[0], 3,
                           torch.Generator().manual_seed(0))[1] == constants.BLOCKAP_LR_WEIGHT

class Stage:
    """Smallest stand-ins for the objects run_blockap reads."""
    def __init__(self, tmp_path, n_tokens=4000, hours=1.0, now=None):
        from types import SimpleNamespace
        from src.core.data import Example
        from src.fixed.route import FixedState
        self.ms, teacher, student, quant, *_ = setup(tmp_path)
        rng = np.random.default_rng(1)
        train = [Example(tuple(rng.integers(5, 30, 40).tolist()), (-100,) * 40) for _ in range(n_tokens // 40)]
        self.prepared = SimpleNamespace(model=teacher, train=train, device=torch.device("cpu"))
        self.state = FixedState(teacher, student, quant, float("inf"), "floor")
        self.task = SimpleNamespace(spec=W2, track="fixed")
        self.clock = Clock(hours, started_at=0.0, now=now or (lambda: 0.0)); self.lines = []

def test_stage_trains_every_block_and_brings_the_student_closer(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "BLOCKAP_MAX_STEPS", 100); monkeypatch.setattr(constants, "BLOCKAP_LR_PROBE_STEPS", 10)
    s = Stage(tmp_path); ids = torch.from_numpy(np.random.default_rng(2).integers(5, 30, (8, 24)))
    def gap(): return float((s.state.model(ids).logits.float() - s.state.teacher(ids).logits.float()).pow(2).mean())
    with torch.no_grad(): before = gap()
    report = blockap.run_blockap(s.task, s.ms, s.state, s.prepared, s.clock, s.lines.append, seq_tokens=24)
    with torch.no_grad(): after = gap()
    assert report is not None and len(report.results) == 2 and report.steps == 100 and report.sequences >= 100
    assert after < before and all(q.mode == "frozen" for q in s.state.quant.values())
    text = "\n".join(s.lines)
    for needle in ("block-ap: activation budget", "block-ap: lr probe on layer 1", "block-ap layer 1/2: mse", "block-ap layer 2/2: mse", "freeze flips"):
        assert needle in text, needle

def test_stage_is_skipped_without_data_or_time(tmp_path):
    s = Stage(tmp_path, n_tokens=80)
    assert blockap.run_blockap(s.task, s.ms, s.state, s.prepared, s.clock, s.lines.append, seq_tokens=24) is None
    assert any("skipped" in line for line in s.lines)
    s = Stage(tmp_path / "b", hours=0.016)          # 57.6 seconds: shorter than the exit reserve
    assert blockap.run_blockap(s.task, s.ms, s.state, s.prepared, s.clock, s.lines.append, seq_tokens=24) is None

def test_deadline_inside_a_block(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "BLOCKAP_MAX_STEPS", 100); monkeypatch.setattr(constants, "BLOCKAP_LR_PROBE_STEPS", 10)
    t = {"now": 0.0}; s = Stage(tmp_path, now=lambda: t["now"])
    monkeypatch.setattr(blockap, "find_lr", lambda *a, **k: (1e-4, 2e-5, 0.01))
    original = blockap.train_block
    def slow(*a, **kw):
        t["now"] = 3600.0 * 1.0 - 61.0          # one second before the exit time: the first block still runs, the second does not
        return original(*a, **kw)
    monkeypatch.setattr(blockap, "train_block", slow)
    report = blockap.run_blockap(s.task, s.ms, s.state, s.prepared, s.clock, s.lines.append, seq_tokens=24)
    assert report is not None and len(report.results) == 1 and report.results[0].steps < 100
    assert all(q.mode == "frozen" for q in s.state.quant.values())
