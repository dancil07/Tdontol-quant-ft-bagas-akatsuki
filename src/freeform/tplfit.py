"""Template fit: adapt the output matrix with a low-rank update so that the template positions of the chat format cost
less loss, then judge the merged model.

Only the output matrix changes, in place. The body of the model is never differentiated: one forward without
gradients gives the final hidden states and the original logits, and the update is trained on the selected positions
only. For a model whose output matrix is tied to the embedding that is one shared parameter, so the embedding moves
with it; the decision to adopt or reject is therefore taken on the merged model."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch

from src.core import constants, data, probes, resources
from src.core.data import Example
from src.core.loss import Ratio, example_losses, priced, ratio
from src.core.prepare import scoring_token_budget
from src.freeform.batches import token_batches

_IGNORE = -100
_TIMING_STEPS = 3


@dataclass
class TemplateFit:
    rows: int
    positions_per_row: float
    steps: int
    template_before: float      # nat per row, on the rows of the fit, before the update
    template_after: float       # nat per row, with the update on the logits (the fit's own number, before the merge)
    kl_after: float             # nat per row, KL(original || fitted) at the other supervised positions
    ratio: Ratio | None
    priced: float
    adopted: bool
    seconds: float


def fit_rows(train: Sequence[Example], masks: Sequence[np.ndarray], limit: int) -> list[int]:
    """Indices of the labelled rows with at least one template position, at most `limit`, spread evenly."""
    usable = [i for i, m in enumerate(masks) if m.any()]
    return [usable[j] for j in data.subset_indices(len(usable), limit)]


class _Rows:
    """The supervised positions of the fit rows, split into template and other, as logit positions (t - 1) and targets."""

    def __init__(self, train: Sequence[Example], masks: Sequence[np.ndarray], picked: list[int]):
        self.lengths = [len(train[i].input_ids) for i in picked]
        self.ids = [train[i].input_ids for i in picked]
        self.cols: list[np.ndarray] = []      # logit position t - 1 of every supervised position t >= 1
        self.targets: list[np.ndarray] = []
        self.template: list[np.ndarray] = []  # bool, same length
        for i in picked:
            ex = train[i]
            ts = np.asarray([t for t in range(1, len(ex.input_ids)) if ex.labels[t] != _IGNORE], dtype=np.int64)
            # template_masks has one bool per supervised position t >= 1, in order: map them onto the positions
            self.cols.append(ts - 1)
            self.targets.append(np.asarray(ex.input_ids, dtype=np.int64)[ts])
            self.template.append(np.asarray(masks[i], dtype=bool))


def _batch_tensors(rows: _Rows, batch: list[int], device):
    width = max(rows.lengths[i] for i in batch)
    ids = torch.zeros((len(batch), width), dtype=torch.long)  # device: cpu staging, moved by .to(device) below
    mask = torch.zeros((len(batch), width), dtype=torch.long)  # device: cpu staging, moved by .to(device) below
    sel_row, sel_col, sel_target, sel_template = [], [], [], []
    for b, i in enumerate(batch):
        n = rows.lengths[i]
        ids[b, :n] = torch.as_tensor(np.asarray(rows.ids[i], dtype=np.int64), device=ids.device)
        mask[b, :n] = 1
        sel_row.append(np.full(len(rows.cols[i]), b, dtype=np.int64))
        sel_col.append(rows.cols[i])
        sel_target.append(rows.targets[i])
        sel_template.append(rows.template[i])
    cat = lambda parts: torch.from_numpy(np.concatenate(parts))  # device: cpu index staging, moved below
    return (ids.to(device), mask.to(device), cat(sel_row).to(device), cat(sel_col).to(device),
            cat(sel_target).to(device), cat(sel_template).to(device))


def _forward(model, head, ids, mask, sel_row, sel_col):
    """Hidden states at the input of the output matrix and the original logits, at the selected positions only."""
    captured = {}
    handle = head.register_forward_pre_hook(lambda module, args: captured.__setitem__("h", args[0]))
    try:
        with torch.no_grad():
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            return captured["h"][sel_row, sel_col].float(), logits[sel_row, sel_col].float()
    finally:
        handle.remove()


def _losses(orig: torch.Tensor, h: torch.Tensor, target: torch.Tensor, is_template: torch.Tensor, n_rows: int,
            a: torch.Tensor | None, b: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
    """(template nats per row, KL nats per row) of the original logits plus the low-rank update."""
    fit = orig if a is None else orig + (h @ a.T) @ b.T
    logp = torch.log_softmax(fit, dim=-1)
    nll = -logp.gather(1, target.unsqueeze(1)).squeeze(1)
    template = nll[is_template].sum() / n_rows
    other = ~is_template
    if not bool(other.any()):
        return template, template * 0.0
    logp_orig = torch.log_softmax(orig[other], dim=-1)
    kl = (logp_orig.exp() * (logp_orig - logp[other])).sum() / n_rows
    return template, kl


def _evaluate(model, head, rows: _Rows, budget: int, device, a, b) -> tuple[float, float]:
    """(template, KL) nats per row over all the fit rows, with the update (a, b) or without it."""
    template, kl = 0.0, 0.0
    for batch in token_batches(rows.lengths, budget, torch.Generator().manual_seed(0)):
        ids, mask, sel_row, sel_col, target, is_template = _batch_tensors(rows, batch, device)
        h, orig = _forward(model, head, ids, mask, sel_row, sel_col)
        with torch.no_grad():
            t, k = _losses(orig, h, target, is_template, len(batch), a, b)
        template += float(t) * len(batch)
        kl += float(k) * len(batch)
    return template / len(rows.lengths), kl / len(rows.lengths)


def template_fit(model, ms, prepared, log: Callable[[str], None], *, steps: int | None = None,
                 token_budget: int | None = None, generator: torch.Generator | None = None, clock=None,
                 budget_seconds: float | None = None,
                 on_step: Callable[[int], None] | None = None) -> TemplateFit | None:
    """With a `clock` and `budget_seconds`, the first steps are timed on the clock and the number of steps becomes what
    fits the budget (at most `steps`); under TPLFIT_MIN_STEPS the fit is not run and the weights stay as they are.
    `time.perf_counter` only stamps the log lines."""
    began = time.perf_counter()
    train = prepared.train
    masks = probes.template_masks(train)
    candidates = fit_rows(train, masks, len(train))
    if not candidates:
        log("qc.tplfit: template fit skipped: no train row has template positions")
        return None
    if len(candidates) < constants.RECOVERY_MIN_ROWS:
        log(f"qc.tplfit: template fit skipped: {len(candidates)} labelled train rows with template positions, "
            f"at least {constants.RECOVERY_MIN_ROWS} are needed")
        return None
    picked = fit_rows(train, masks, constants.TPLFIT_ROWS)
    rows = _Rows(train, masks, picked)
    positions = float(np.mean([m.sum() for m in (masks[i] for i in picked)]))
    steps = constants.TPLFIT_STEPS if steps is None else steps
    generator = torch.Generator().manual_seed(0) if generator is None else generator
    device = prepared.device
    # the fit holds about five float32 tensors per labelled logit (logits, log-softmax, gradients), not one: a quarter
    # of the scoring budget, but never less than one longest sequence
    longest = prepared.tokenizer.max_sequence_len()
    budget = token_budget or max(longest, scoring_token_budget(longest, ms.vocab, resources.gpu_free_bytes(0)) // 4)
    log(f"qc.tplfit: template fit (head): {len(picked)} labelled train rows, {positions:.1f} template positions a row")

    head = model.get_output_embeddings()
    weight = head.weight
    vocab, hidden = weight.shape
    a = (torch.randn(constants.TPLFIT_RANK, hidden, generator=generator, device=generator.device)
         / math.sqrt(hidden)).to(device).requires_grad_(True)
    b = torch.zeros((vocab, constants.TPLFIT_RANK), dtype=torch.float32, device=device, requires_grad=True)
    original = weight.detach().clone()

    template_before, _ = _evaluate(model, head, rows, budget, device, None, None)
    optimiser = torch.optim.Adam([a, b], lr=constants.TPLFIT_LR)
    done = 0
    timed = clock is not None and budget_seconds is not None
    time_before = clock.elapsed() if timed else 0.0
    while done < steps:
        for batch in token_batches(rows.lengths, budget, generator):
            if done >= steps:
                break
            ids, mask, sel_row, sel_col, target, is_template = _batch_tensors(rows, batch, device)
            h, orig = _forward(model, head, ids, mask, sel_row, sel_col)
            template, kl = _losses(orig, h, target, is_template, len(batch), a, b)
            loss = template + constants.TPLFIT_KL_WEIGHT * kl
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            done += 1
            if on_step is not None:
                on_step(done)
            if timed and done == _TIMING_STEPS:
                per_step = max((clock.elapsed() - time_before) / _TIMING_STEPS, 1e-9)
                fits = int(budget_seconds / per_step)
                if fits < constants.TPLFIT_MIN_STEPS:
                    log(f"qc.tplfit: template fit skipped: {fits} steps fit in {budget_seconds:.0f}s, at least "
                        f"{constants.TPLFIT_MIN_STEPS} are needed")
                    return None
                steps = min(steps, fits)
                timed = False
            if done == 1 or done % 25 == 0 or done == steps:
                log(f"qc.tplfit: template fit step {done}/{steps}: template {float(template.detach()):.2f} nats/row, "
                    f"KL {float(kl.detach()):.3f} nats/row, {time.perf_counter() - began:.0f}s")

    # the numbers of the fit itself: the body is the original one, the update is applied to the logits
    template_after, kl_after = _evaluate(model, head, rows, budget, device, a.detach(), b.detach())
    with torch.no_grad():
        merged = (original.float() + b.detach() @ a.detach()).to(original.dtype)
        weight.copy_(merged)
    del a, b, optimiser
    log(f"qc.tplfit: template fit merged into the weights ({time.perf_counter() - began:.0f}s)")
    # the merged model is judged against the original on the calibration rows
    cal = example_losses(model, list(prepared.calibration.examples), device, budget)
    r = ratio(cal, prepared.cal_losses)
    price = priced(r, "template")
    adopted = price < 1.0 - constants.TEMPLATE_MIN_GAIN
    log(f"qc: the fitted model against the original: r {r.r:.5f} se {r.se:.5f}, priced {price:.5f}"
        + ("" if adopted else ", not adopted"))
    if not adopted:
        with torch.no_grad():
            weight.copy_(original)
    return TemplateFit(rows=len(picked), positions_per_row=positions, steps=steps, template_before=template_before,
                       template_after=template_after, kl_after=kl_after, ratio=r, priced=price, adopted=adopted,
                       seconds=time.perf_counter() - began)
