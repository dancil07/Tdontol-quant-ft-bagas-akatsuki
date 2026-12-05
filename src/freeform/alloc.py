"""Step allocation for the freeform stage: row steps from Fisher sensitivity, column steps from the input Hessian."""
import math
from dataclasses import dataclass

import torch

from src.core import constants
from src.freeform.stats import Fisher


@dataclass(frozen=True)
class Allocation:
    col_power: float
    smooth: float


DEFAULT = Allocation(constants.ALLOC_COL_POWER, constants.ALLOC_SMOOTH)


def alternatives() -> tuple[Allocation, ...]:
    """The four alternatives in the order of the target log: two column powers, then two smoothings."""
    return (*(Allocation(p, constants.ALLOC_SMOOTH) for p in constants.ALLOC_COL_POWER_ALTERNATIVES),
            *(Allocation(constants.ALLOC_COL_POWER, s) for s in constants.ALLOC_SMOOTH_ALTERNATIVES))


def smoothed(s: torch.Tensor, eps: float) -> torch.Tensor:
    return (1 - eps) * s + eps * s.mean()


def row_steps(c: float, sensitivity: torch.Tensor, eps: float) -> torch.Tensor:
    if not bool(torch.isfinite(sensitivity).all()) or not bool((sensitivity > 0).any()):
        raise ValueError("row sensitivities must be finite and not all zero")
    return c / smoothed(sensitivity.double(), eps).sqrt().to(sensitivity.dtype)


def col_steps(col_sensitivity: torch.Tensor, dead: torch.Tensor | None, power: float) -> torch.Tensor:
    live = torch.ones_like(col_sensitivity, dtype=torch.bool) if dead is None else ~dead
    steps = torch.ones_like(col_sensitivity)
    if not bool(live.any()):
        return steps
    c = col_sensitivity[live].double()
    steps[live] = ((c / c.mean()) ** -power).to(steps.dtype)
    return steps


def apply_ceiling(row_step: torch.Tensor, weight: torch.Tensor, col_step: torch.Tensor,
                  kmax: float) -> tuple[torch.Tensor, int]:
    """Cap each row step at kmax times the RMS of that row of weight / col_step; return the capped steps and the hit count."""
    rms = (weight.double() / col_step.double()).pow(2).mean(1).sqrt()
    limit = kmax * rms
    zero = rms == 0
    capped = torch.minimum(row_step.double(), limit)
    hit = (row_step.double() > limit) & ~zero
    capped = torch.where(zero, torch.ones_like(capped), capped)
    return capped.to(row_step.dtype), int(hit.sum())


def first_c(n_weights: int, reference_loss: float, excess: float) -> float:
    """Step scale from the second-order estimate: loss increase per token = c^2 x N / 24."""
    return math.sqrt(24 * excess * reference_loss / n_weights)


def embedding_sensitivity(fisher: Fisher, tied: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if not tied:
        return fisher.embed_rows, fisher.embed_cols
    diag = torch.diagonal(fisher.head_input)
    s = fisher.embed_rows + fisher.head_rows * diag.mean()
    c = fisher.embed_cols + fisher.head_rows.sum() * diag
    return s, c
