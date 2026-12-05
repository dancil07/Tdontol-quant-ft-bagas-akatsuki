"""Batches of rows by token count, shared by the template fit and the scale distillation."""
from typing import Sequence

import torch


def token_batches(lengths: Sequence[int], token_budget: int, generator: torch.Generator) -> list[list[int]]:
    """Every row index once, shuffled with `generator`, grouped so that (longest row x rows) <= token_budget.
    A row that alone exceeds the budget is a batch of its own."""
    perm = torch.randperm(len(lengths), generator=generator, device=generator.device).tolist()
    batches: list[list[int]] = []
    current: list[int] = []
    longest = 0
    for i in perm:
        n = max(longest, int(lengths[i]))
        if current and n * (len(current) + 1) > token_budget:
            batches.append(current)
            current, n = [], int(lengths[i])
        current.append(i)
        longest = n
    if current:
        batches.append(current)
    return batches
