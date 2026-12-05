"""The evaluator's loss on examples, the paired loss ratio, the risk price and the effective-bytes score.

The loss follows G.O.D/validator/evaluation/quant_loss.py (example_loss): mean negative log-probability over the
supervised positions t >= 1, the label at t being predicted from the logits at t - 1.
"""

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from src.core import constants
from src.core.contract import QuantTarget
from src.core.data import Example

_IGNORE = -100


def position_losses(model, examples: Sequence[Example], device, token_budget: int) -> list[np.ndarray]:
    """Per example: float64 negative log-probabilities at the supervised positions t >= 1, in position order. The float32
    log-softmax runs over at most LOSS_CHUNK_ELEMENTS // vocabulary positions at a time."""
    out: list[np.ndarray] = [np.zeros(0, dtype=np.float64) for _ in examples]
    order = sorted(range(len(examples)), key=lambda i: len(examples[i].input_ids), reverse=True)
    batches: list[list[int]] = []
    current: list[int] = []
    for i in order:
        longest = len(examples[current[0]].input_ids) if current else len(examples[i].input_ids)
        if current and longest * (len(current) + 1) > token_budget:
            batches.append(current)
            current = []
        current.append(i)
    if current:
        batches.append(current)
    with torch.no_grad():
        for batch in batches:
            width = max(len(examples[i].input_ids) for i in batch)
            ids = torch.zeros((len(batch), width), dtype=torch.long)  # device: cpu staging, moved by .to(device) below
            mask = torch.zeros((len(batch), width), dtype=torch.long)  # device: cpu staging, moved by .to(device) below
            rows, cols, targets, owners = [], [], [], []
            for b, i in enumerate(batch):
                ex = examples[i]
                n = len(ex.input_ids)
                ids[b, :n] = torch.tensor(ex.input_ids, dtype=torch.long)  # device: cpu staging, copied into the cpu ids
                mask[b, :n] = 1
                for t in range(1, n):
                    if ex.labels[t] != _IGNORE:
                        rows.append(b)
                        cols.append(t - 1)
                        targets.append(ex.input_ids[t])
                        owners.append(i)
            if not rows:
                continue
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).logits
            selected = logits[torch.tensor(rows, device=logits.device), torch.tensor(cols, device=logits.device)]
            target_ids = torch.tensor(targets, device=selected.device)
            step = max(1, constants.LOSS_CHUNK_ELEMENTS // selected.shape[-1])
            parts = []
            for lo in range(0, selected.shape[0], step):
                logp = torch.log_softmax(selected[lo:lo + step].float(), dim=-1)
                parts.append(-logp.gather(1, target_ids[lo:lo + step].unsqueeze(1)).squeeze(1))
                del logp
            nll = torch.cat(parts).double().cpu().numpy()
            owners_arr = np.asarray(owners)
            for i in set(owners):
                out[i] = nll[owners_arr == i]
    return out


def example_losses(model, examples: Sequence[Example], device, token_budget: int) -> torch.Tensor:
    """float64 [n]: the mean loss of each example, NaN for an example without a supervised position."""
    per_pos = position_losses(model, examples, device, token_budget)
    return torch.tensor([float(p.mean()) if len(p) else float("nan") for p in per_pos], dtype=torch.float64)  # device: cpu result for cpu callers


@dataclass(frozen=True)
class Ratio:
    r: float
    se: float
    n: int


def ratio(student: torch.Tensor, reference: torch.Tensor) -> Ratio:
    """Paired loss ratio over the rows whose reference loss is finite, with its standard error."""
    student = student.double()
    reference = reference.double()
    usable = torch.isfinite(reference)
    stu, ref = student[usable].cpu().numpy(), reference[usable].cpu().numpy()
    n = len(ref)
    if n == 0:
        return Ratio(math.inf, math.inf, 0)
    if not np.isfinite(stu).all():
        return Ratio(math.inf, math.inf, n)
    r = float(stu.mean() / ref.mean())
    if n < 2:
        return Ratio(r, math.inf, n)
    se = float(np.std(stu - r * ref, ddof=1) / (math.sqrt(n) * ref.mean()))
    return Ratio(r, se, n)


def price_z(regime: str) -> float:
    """Standard errors in the risk margin; regime is "normal", "template" or "memorised"."""
    if regime == "normal":
        return constants.PRICE_Z_NORMAL
    if regime == "template":
        return constants.PRICE_Z_TEMPLATE
    if regime == "memorised":
        return constants.PRICE_Z_MEMORISED
    raise ValueError(f"unknown regime {regime!r}")


def priced(ratio: Ratio, regime: str) -> float:
    """The ratio plus its risk margin; regime is "normal", "template" or "memorised"."""
    return ratio.r + max(constants.PRICE_MARGIN_MIN, price_z(regime) * ratio.se)


def effective_bytes(n_bytes: int, priced_r: float, target: QuantTarget) -> float:
    if priced_r > target.cap:
        return math.inf
    return n_bytes * math.exp(target.penalty_curvature * max(0.0, priced_r - target.knee) ** 2)
