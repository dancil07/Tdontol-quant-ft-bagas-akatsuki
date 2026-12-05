import numpy as np, pytest, torch
from src.core import constants, prepare as P, probes
from src.core.clock import Clock
from src.core.contract import parse_task
from src.core.loss import example_losses
from src.core.modelspec import read_modelspec
from src.freeform import tplfit
from tests.test_data import CHAT
from tests.test_prepare import chat_rows, make_task

@pytest.fixture()
def chat(tmp_path, monkeypatch):
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 16)                 # mini model: 300 train rows
    argv, env, ckpt = make_task(tmp_path, CHAT, chat_rows)
    task = parse_task(argv, env, tmp_path / "cache", ckpt); ms = read_modelspec(task.model_dir)
    return task, ms, P.prepare(task, ms, Clock(task.hours), lambda line: None)

def test_fit_rows_pick_labelled_rows_with_template_positions(chat):
    task, ms, prepared = chat
    masks = probes.template_masks(prepared.train)
    picked = tplfit.fit_rows(prepared.train, masks, 50)
    assert 0 < len(picked) <= 50 and picked == sorted(set(picked)) and all(masks[i].any() for i in picked)
    assert tplfit.fit_rows(prepared.train, [np.zeros_like(m) for m in masks], 50) == []

def test_fit_lowers_the_template_loss_and_merges_into_the_head(chat, monkeypatch):
    task, ms, prepared = chat; model = prepared.model
    monkeypatch.setattr(constants, "TEMPLATE_MIN_GAIN", -10.0)                 # whatever the result, it is adopted
    head = model.get_output_embeddings().weight; before = head.detach().clone(); lines = []
    fit = tplfit.template_fit(model, ms, prepared, lines.append, steps=60, generator=torch.Generator().manual_seed(0))
    assert fit is not None and fit.adopted and fit.steps == 60 and fit.rows > 0 and fit.positions_per_row > 0
    assert fit.template_after < fit.template_before and fit.kl_after >= 0.0
    assert not torch.equal(model.get_output_embeddings().weight, before) and head.dtype == torch.bfloat16
    text = "\n".join(lines)
    for needle in ("qc.tplfit: template fit (head):", "template fit step 1/60:", "template fit merged into the weights",
                   "qc: the fitted model against the original: r "):
        assert needle in text, needle
    now = example_losses(model, list(prepared.calibration.examples), prepared.device, 4096)
    assert float(now.mean() / prepared.cal_losses.mean()) == pytest.approx(fit.ratio.r, rel=1e-6)
    assert not any(p.requires_grad for p in model.parameters())

def test_fit_is_judged_on_the_merged_model_and_can_be_rejected(chat, monkeypatch):
    task, ms, prepared = chat; model = prepared.model
    monkeypatch.setattr(constants, "TEMPLATE_MIN_GAIN", 10.0)                  # cannot be reached
    before = model.get_output_embeddings().weight.detach().clone(); lines = []
    fit = tplfit.template_fit(model, ms, prepared, lines.append, steps=20, generator=torch.Generator().manual_seed(0))
    assert fit is not None and not fit.adopted and torch.equal(model.get_output_embeddings().weight, before)
    assert any("not adopted" in l for l in lines)

def test_no_template_rows_skips_the_fit(chat, monkeypatch):
    task, ms, prepared = chat; lines = []
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 10 ** 6)
    assert tplfit.template_fit(prepared.model, ms, prepared, lines.append, steps=5) is None
    assert any("at least 1000000 are needed" in l for l in lines)
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 16); lines.clear()
    monkeypatch.setattr(probes, "template_masks", lambda examples: [np.zeros(len(e.input_ids), dtype=bool) for e in examples])
    assert tplfit.template_fit(prepared.model, ms, prepared, lines.append, steps=5) is None
    assert any("template fit skipped: no train row has template positions" in l for l in lines)

def test_fit_follows_the_clock_budget(chat, monkeypatch):
    from tests.test_ff_kd import clock_for
    task, ms, prepared = chat; model = prepared.model
    monkeypatch.setattr(constants, "TEMPLATE_MIN_GAIN", -10.0)
    clock, tick = clock_for(seconds_per_step=1.0); lines = []
    fit = tplfit.template_fit(model, ms, prepared, lines.append, generator=torch.Generator().manual_seed(0),
                              clock=clock, budget_seconds=40.0, on_step=tick)
    assert fit is not None and fit.steps == 40                                  # 1 s a step, 40 s: 40 steps, not TPLFIT_STEPS

def test_fit_is_skipped_when_too_few_steps_fit(chat):
    from tests.test_ff_kd import clock_for
    task, ms, prepared = chat; model = prepared.model
    head = model.get_output_embeddings().weight; before = head.detach().clone()
    clock, tick = clock_for(seconds_per_step=1.0); lines = []
    fit = tplfit.template_fit(model, ms, prepared, lines.append, generator=torch.Generator().manual_seed(0),
                              clock=clock, budget_seconds=5.0, on_step=tick)
    assert fit is None and torch.equal(model.get_output_embeddings().weight, before)        # bit for bit the same head
    assert any("template fit skipped: 5 steps fit in 5s, at least 20 are needed" in l for l in lines)
