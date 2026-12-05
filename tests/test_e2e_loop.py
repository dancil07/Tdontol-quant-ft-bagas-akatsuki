import math
from types import SimpleNamespace
import numpy as np, pytest, torch
from src.core import constants, resources
from src.core.clock import Clock
from src.core.data import Calibration, Example
from src.core.loss import example_losses
from src.core.model import load_model
from src.core.modelspec import read_modelspec
from src.core.publish import Publisher, verify_output
from src.fixed import checkpoint, e2e
from src.fixed.route import FixedState
from tests.synth_hf import make_hf_model_dir
from tests.test_trainable import W2

def test_plan_follows_the_regime_and_the_clock():
    p = e2e.plan_e2e(2212.0, 1.5, 180.0, 5.0, 4_980_000, 8192, True, 2_610_000_000, 2e-5)
    assert p.projected_steps == math.floor(2212.0 / (1.5 + 5.0 / 120.0)) and p.cycle_steps == math.ceil(4_980_000 / 8192)
    assert p.label_at is None and p.every_position and p.reuse_teacher and p.lr == 2e-5
    q = e2e.plan_e2e(2774.0, 1.9, 180.0, 11.0, 33_860_000, 8192, False, 8_190_000_000, 1e-5)
    assert q.label_at == pytest.approx(1387.0) and not q.every_position and not q.reuse_teacher
    tiny = e2e.plan_e2e(2099.0, 1.3, 180.0, 5.0, 1_180_000, 8192, True, 6_740_000_000, 2e-5)
    assert tiny.cycle_steps == math.ceil(2 * 180.0 / 1.3)                        # one epoch (145 steps) is shorter than two evaluations

def test_pick_lr():
    assert e2e.pick_lr({0.5: 0.30, 1.0: 0.20, 2.0: 0.25}) == 1.0
    assert e2e.pick_lr({0.5: 0.2, 1.0: 0.2, 2.0: math.nan}) == 1.0 and e2e.pick_lr({0.5: 0.3, 1.0: math.inf, 2.0: math.nan}) == 0.5
    assert e2e.pick_lr({0.5: math.nan, 1.0: math.nan}) == 0.5

class Stage:
    """The smallest objects run_e2e reads, with a fake clock that only advances through on_step."""
    def __init__(self, tmp_path, hours=0.05, memorised=True, rows=40):
        d = make_hf_model_dir(tmp_path / "m", hidden=128); self.ms = read_modelspec(d)
        teacher, student = load_model(d, "cpu"), load_model(d, "cpu"); quant = checkpoint.quantise_model(student, self.ms, W2)
        rng = np.random.default_rng(1)
        def example():
            ids = [1] + [int(v) for v in rng.integers(5, 30, 23)]; return Example(tuple(ids), (-100,) * 8 + tuple(ids[8:]))
        train = [example() for _ in range(rows)]; cal = tuple(example() for _ in range(8))
        cal_losses = example_losses(teacher, list(cal), "cpu", 4096)
        calibration = Calibration(cal, tuple(float(v) for v in cal_losses), float(cal_losses.mean()))
        self.prepared = SimpleNamespace(model=teacher, train=train, calibration=calibration, cal_losses=cal_losses, device=torch.device("cpu"),
                                        regime=SimpleNamespace(memorised=memorised), traits=SimpleNamespace(n_params=self.ms.n_params),
                                        tokenizer=SimpleNamespace(max_sequence_len=lambda: 64))
        self.state = FixedState(teacher, student, quant, float("inf"), "floor")
        self.task = SimpleNamespace(spec=W2, track="fixed", task_id="t1", output_dir=tmp_path / "out", scratch_dir=tmp_path / "scratch", model_dir=d)
        self.publisher = Publisher(self.task.output_dir, self.task.scratch_dir, "t1", "fixed", None)
        self.now = {"t": 0.0}; self.clock = Clock(hours, started_at=0.0, now=lambda: self.now["t"]); self.lines = []
    def tick(self, seconds):
        def on_step(step): self.now["t"] += seconds
        return on_step
    def run(self, **kw):
        kw.setdefault("token_budget", 256); kw.setdefault("eval_seconds", 20.0); kw.setdefault("on_step", self.tick(1.0))
        return e2e.run_e2e(self.task, self.ms, self.state, self.prepared, self.clock, self.publisher, self.lines.append, **kw)
    def kds(self):
        return [float(l.split(" kd ")[1].split()[0]) for l in self.lines if l.startswith("e2e step ")]

def clean(stage):
    emb = stage.state.model.get_input_embeddings()
    assert not hasattr(emb, "parametrizations") and not any(p.requires_grad for p in stage.state.model.parameters())
    assert all(q.mode == "frozen" and q.on_weight_grad is None for q in stage.state.quant.values())

def test_e2e_trains_publishes_and_leaves_a_plain_model(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "E2E_LR_2BIT", 2e-3)                       # only 100 steps: the paper's rate is too small to show
    s = Stage(tmp_path); report = s.run()
    assert report is not None and report.steps > 20 and report.best_val <= report.start_val and not report.label_stage
    kds = s.kds(); assert len(kds) >= 3 and kds[-1] < kds[0]                   # the distillation signal falls
    text = "\n".join(s.lines)
    for needle in ("e2e start: val loss", "training ", "e2e plan:", "e2e step ", "e2e end: step", "e2e KD on every position"):
        assert needle in text, needle
    clean(s)
    assert s.clock.remaining() < 30.0                                            # the time is used up to near the reserve
    if report.best_val < report.start_val:
        assert verify_output(s.task.output_dir, "t1", "fixed", None) is None
    with torch.no_grad():
        final = float(example_losses(s.state.model, list(s.prepared.calibration.examples), "cpu", 4096).mean())
    assert final == pytest.approx(report.best_val if report.picked != "average" else final, rel=1e-6)

def test_a_diverging_run_ends_on_the_start_state(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "E2E_LR_2BIT", 10.0); monkeypatch.setattr(constants, "E2E_LR_GRID", (1.0,))
    s = Stage(tmp_path); ids = torch.from_numpy(np.random.default_rng(3).integers(5, 30, (2, 12)))
    with torch.no_grad(): before = s.state.model(ids).logits.clone()
    report = s.run()
    assert report.best_val == report.start_val and report.picked == "start"
    with torch.no_grad(): assert torch.equal(s.state.model(ids).logits, before)
    clean(s)

def test_label_stage_switches_to_cross_entropy(tmp_path):
    s = Stage(tmp_path, memorised=False); report = s.run()
    text = "\n".join(s.lines)
    assert report.label_stage and "e2e label stage: 1.00 label CE + 0.00 KD from" in text
    steps = [l for l in s.lines if l.startswith("e2e step ")]
    assert any(" ce " in l for l in steps) and " ce " not in steps[0] and "e2e cycle 0 done" in text
    clean(s)

def test_teacher_cache_is_reused_in_later_epochs(tmp_path):
    s = Stage(tmp_path, rows=12); report = s.run()                               # one epoch is only a few steps
    assert report.reused_steps > 0 and any(l.startswith("e2e teacher reuse:") for l in s.lines)

def test_out_of_memory_is_retried(tmp_path, monkeypatch):
    s = Stage(tmp_path); calls = {"n": 0}; real = e2e.step_losses
    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 5: raise torch.OutOfMemoryError("simulated")
        return real(*a, **k)
    monkeypatch.setattr(e2e, "step_losses", flaky)
    report = s.run()
    assert report is not None and report.steps > 20 and any("out of memory" in l for l in s.lines)
    clean(s)

def test_memory_pressure_drops_the_teacher_cache(tmp_path, monkeypatch):
    s = Stage(tmp_path, rows=12); used = {"v": 10}
    monkeypatch.setattr(resources, "ram_limit_bytes", lambda *a, **k: 100 * 2 ** 30)
    monkeypatch.setattr(resources, "ram_used_bytes", lambda *a, **k: used["v"] * 2 ** 30)
    def on_step(step):
        s.now["t"] += 1.0
        if step == 30: used["v"] = 95
    report = s.run(on_step=on_step)
    assert report is not None and any("teacher cache dropped" in l for l in s.lines)
    clean(s)

def test_lr_probe_runs_when_the_budget_allows(tmp_path):
    s = Stage(tmp_path, hours=0.2, rows=24); report = s.run()                  # 650 fake steps: enough for three short probes
    text = "\n".join(s.lines)
    assert report is not None and "e2e lr probe: multipliers" in text and "using x" in text
    assert report.best_val <= report.start_val
    clean(s)

def test_no_time_or_no_rows_skips_the_stage(tmp_path):
    s = Stage(tmp_path, hours=0.016)
    assert s.run() is None and any("e2e skipped" in l for l in s.lines)
    s2 = Stage(tmp_path / "b", rows=0)
    assert s2.run() is None and any("e2e skipped" in l for l in s2.lines)

def test_a_calibration_row_without_a_reference_does_not_block_the_stage(tmp_path):
    s = Stage(tmp_path)
    blank = Example(tuple([1] + [7] * 23), (-100,) * 24)                          # no labelled position: no loss, reference null
    cal = s.prepared.calibration
    s.prepared.calibration = Calibration((blank,) + cal.examples, (None,) + cal.reference_losses, cal.reference_loss)
    s.prepared.cal_losses = torch.cat([torch.tensor([math.nan], dtype=torch.float64), s.prepared.cal_losses])
    report = s.run()
    assert report is not None and math.isfinite(report.start_val) and math.isfinite(report.best_val)
    assert report.best_val <= report.start_val
    clean(s)

def test_a_budget_shorter_than_one_evaluation_interval_skips_the_stage(tmp_path):
    s = Stage(tmp_path, hours=0.05)                                              # 115 s budget
    assert s.run(eval_seconds=500.0) is None and any("one evaluation interval" in l for l in s.lines)
