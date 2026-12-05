"""Probes that classify a task: reference check, memorisation regime, vocabulary and template positions."""

import math
from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import torch

from src.core import constants
from src.core.data import Calibration, Example

_IGNORE = -100


def _finite_mean(values: torch.Tensor) -> float:
    v = values.double()
    v = v[torch.isfinite(v)]
    return float(v.mean()) if len(v) else math.nan


@dataclass(frozen=True)
class ReferenceCheck:
    ours: float
    evaluator: float
    gap: float  # |ours - evaluator| / evaluator


def reference_check(cal_losses: torch.Tensor, calibration: Calibration) -> ReferenceCheck:
    ours = _finite_mean(cal_losses)
    evaluator = calibration.reference_loss
    return ReferenceCheck(ours, evaluator, abs(ours - evaluator) / evaluator)


@dataclass(frozen=True)
class Regime:
    rho_cal: float
    rho_test: float
    memorised: bool


def regime(train_losses: torch.Tensor, cal_losses: torch.Tensor, reference_loss: float) -> Regime:
    """Memorisation regime from the train rows' loss.

    `reference_loss` is QUANT_TARGET.reference_loss: the eval loss of the reference model on the task's eval set
    (not the reference loss on the calibration rows)."""
    train = _finite_mean(train_losses)
    rho_cal = train / _finite_mean(cal_losses)
    rho_test = train / reference_loss
    memorised = not (rho_cal >= constants.REGIME_RHO_CAL or rho_test >= constants.REGIME_RHO_TEST)
    return Regime(rho_cal, rho_test, memorised)


@dataclass(frozen=True)
class Vocabulary:
    n_types: int
    n_tokens: int
    n_rare: int
    new_type_rate: float
    closed: bool
    seen: np.ndarray  # bool [vocab]


def vocabulary(examples: Iterable[Example], vocab_size: int) -> Vocabulary:
    counts = np.zeros(vocab_size, dtype=np.int64)
    for e in examples:
        if e.input_ids:
            counts += np.bincount(np.asarray(e.input_ids, dtype=np.int64), minlength=vocab_size)[:vocab_size]
    n_tokens = int(counts.sum())
    n_rare = int(((counts > 0) & (counts < constants.RARE_TYPE_COUNT)).sum())
    rate = n_rare / n_tokens if n_tokens else 0.0
    return Vocabulary(int((counts > 0).sum()), n_tokens, n_rare, rate,
                      rate < constants.CLOSED_VOCABULARY_RATE, counts > 0)


def _spans(example: Example) -> list[list[int]]:
    """Runs of consecutive supervised positions t >= 1, as token ids."""
    spans, run = [], []
    for t in range(1, len(example.labels)):
        if example.labels[t] != _IGNORE:
            run.append(example.input_ids[t])
        elif run:
            spans.append(run)
            run = []
    if run:
        spans.append(run)
    return spans


def _constant_length(spans: list[list[int]], from_end: bool) -> int:
    """How many offsets from one side of the spans are template: the most common token at the offset, among the
    spans longer than the offset, covers at least TEMPLATE_AGREEMENT of them."""
    length = 0
    for j in range(constants.TEMPLATE_MAX_TOKENS):
        tokens = [s[-1 - j] if from_end else s[j] for s in spans if len(s) > j]
        if not tokens:
            break
        if max(Counter(tokens).values()) < constants.TEMPLATE_AGREEMENT * len(tokens):
            break
        length += 1
    return length


def template_masks(examples: Sequence[Example]) -> list[np.ndarray]:
    """Per example: bool per supervised position t >= 1 (the order of position_losses), True at template positions."""
    per_example = [_spans(e) for e in examples]
    all_spans = [s for spans in per_example for s in spans]
    prefix = _constant_length(all_spans, False)
    suffix = _constant_length(all_spans, True)
    masks = []
    for spans in per_example:
        parts = []
        for s in spans:
            m = np.zeros(len(s), dtype=bool)
            if len(s) <= prefix + suffix:
                m[:] = True
            else:
                m[:prefix] = True
                if suffix:
                    m[-suffix:] = True
            parts.append(m)
        masks.append(np.concatenate(parts) if parts else np.zeros(0, dtype=bool))
    return masks


@dataclass(frozen=True)
class TemplateProbe:
    positions_per_row: float
    nats_per_row: float
    r_without: float
    se: float
    template: bool


def template_probe(position_losses: Sequence[np.ndarray], masks: Sequence[np.ndarray]) -> TemplateProbe:
    a, b, positions, nats = [], [], [], []
    for loss, mask in zip(position_losses, masks):
        n = len(loss)
        if n == 0:
            continue
        a.append(float(loss.sum()) / n)
        b.append(float(loss[~mask].sum()) / n)
        positions.append(float(mask.sum()))
        nats.append(float(loss[mask].sum()))
    if not a:
        return TemplateProbe(0.0, 0.0, 1.0, float("inf"), False)
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    r = float(b_arr.mean() / a_arr.mean())
    n = len(a_arr)
    se = float(np.std(b_arr - r * a_arr, ddof=1) / (math.sqrt(n) * a_arr.mean())) if n > 1 else float("inf")
    template = (1.0 - r) >= max(constants.TEMPLATE_MIN_GAIN, constants.TEMPLATE_GAIN_SE * se)
    return TemplateProbe(float(np.mean(positions)), float(np.mean(nats)), r, se, bool(template))


@dataclass(frozen=True)
class TaskTraits:
    track: str
    data_kind: str
    bits: int | None
    group_size: int | None
    n_params: int
    tied_head: bool
    vocab: int
    hours: float
    n_gpus: int
    vram_bytes: int | None
    ram_bytes: int
    memorised: bool
    template: bool
    vocabulary_closed: bool
