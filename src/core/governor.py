"""Memory governor of the end-to-end stage: how many blocks to checkpoint (and whether to split the batch) so that the
stored activations fit the free GPU memory, learned from measured peaks. No branch on a model name or type."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from src.core import constants, resources


def analytic_bytes_per_token_layer(hidden: int, intermediate: int) -> float:
    """First estimate of the activation bytes one token keeps in one layer (bf16): 2 x (16 hidden + 6 intermediate)."""
    return resources.activation_bytes_per_token_layer(hidden, intermediate)


def margin(measurements: Sequence[float]) -> float:
    return constants.E2E_MEMORY_MARGIN * max(measurements)


_MAX_PARTS = 1 << 16  # a bound on the doubling only; a plan never has more parts than rows


def loss_bytes(tokens: int, loss_row_bytes: float, loss_chunk_positions: int) -> float:
    """What the loss holds at its peak in a part of `tokens` positions at most: one chunk of positions' logits and their
    softmax copies (`loss_row_bytes` a position, `loss_chunk_positions` positions a chunk), whatever the length of the part."""
    return loss_row_bytes * min(tokens, loss_chunk_positions)


def plan_layers(tokens: int, rows: int, n_layers: int, bytes_per_token_layer: float, budget_bytes: int,
                fixed_bytes_per_token: float = 0.0, loss_row_bytes: float = 0.0, loss_chunk_positions: int = 0,
                min_parts: int = 1) -> tuple[int, int]:
    """(layers to checkpoint, parts the batch is split into): the batch is halved while not even one layer fits, and is
    never split into fewer than `min_parts` (capped at the rows). `fixed_bytes_per_token` is what the loss holds per
    token whatever the layers do; `loss_row_bytes` x at most `loss_chunk_positions` is what the chunked loss holds in a
    part, however long the part is. Both are taken off the budget before the layers are counted."""
    parts = max(1, min(min_parts, rows))

    def kept_for(p: int) -> int:
        per_part = math.ceil(tokens / p)
        room = budget_bytes - per_part * fixed_bytes_per_token - loss_bytes(per_part, loss_row_bytes, loss_chunk_positions)
        return min(n_layers, math.floor(room / (per_part * bytes_per_token_layer)))

    kept = kept_for(parts)
    while kept < 1 and parts < rows:
        parts = min(parts * 2, rows)
        kept = kept_for(parts)
    return n_layers - max(kept, 0), parts


@dataclass(frozen=True)
class StepPlan:
    checkpointed: int
    parts: int


class Governor:
    def __init__(self, n_layers: int, analytic: float, budget: Callable[[], int | None],
                 fixed_bytes_per_token: float = 0.0, loss_row_bytes: float = 0.0, loss_chunk_positions: int = 0):
        self.n_layers = n_layers
        self.fixed_bytes_per_token = fixed_bytes_per_token
        self.loss_row_bytes = loss_row_bytes
        self.loss_chunk_positions = loss_chunk_positions
        self.bytes_per_token_layer = analytic
        self._budget = budget
        self._measured: list[float] = []
        self.min_parts = 1                    # grows with every out-of-memory error and stays: a smaller step is kept
        self._all_checkpointed = False        # set when one row a part ran out of memory: only checkpointing is left
        self._last_rows: int | None = None
        self._last_parts = 1

    def plan(self, tokens: int, rows: int) -> StepPlan:
        budget = self._budget()
        if budget is None:
            checkpointed, parts = 0, max(1, min(self.min_parts, rows))
        else:
            checkpointed, parts = plan_layers(tokens, rows, self.n_layers, self.bytes_per_token_layer, budget,
                                              self.fixed_bytes_per_token, self.loss_row_bytes, self.loss_chunk_positions,
                                              self.min_parts)
        if self._all_checkpointed:
            checkpointed = self.n_layers
        self._last_rows, self._last_parts = rows, parts
        return StepPlan(checkpointed, parts)

    def observe(self, tokens: int, kept_layers: int, peak_bytes: int | None) -> None:
        """Only the first E2E_MEMORY_MEASUREMENTS peaks that are known count; the embedding and head add one layer's worth."""
        if peak_bytes is None or len(self._measured) >= constants.E2E_MEMORY_MEASUREMENTS:
            return
        held = tokens * self.fixed_bytes_per_token + loss_bytes(tokens, self.loss_row_bytes, self.loss_chunk_positions)
        layers_part = max(peak_bytes - held, 0.0)
        self._measured.append(max(layers_part / (tokens * (kept_layers + 1)), 1.0))
        self.bytes_per_token_layer = margin(self._measured)

    def on_oom(self) -> None:
        """The estimate per layer grows and the next plan has at least twice the parts of the one that failed (until one
        row a part; a failure there leaves every layer checkpointed)."""
        self.bytes_per_token_layer *= constants.E2E_OOM_GROWTH
        if self._last_rows is not None and self._last_parts >= self._last_rows:
            self._all_checkpointed = True
        grown = 2 * max(self.min_parts, self._last_parts)
        self.min_parts = min(grown, _MAX_PARTS)


def ram_pressure(limit: int, used: int | None) -> bool:
    return used is not None and used > constants.E2E_RAM_PRESSURE * limit


class Checkpointed:
    """Context manager: the first n chosen blocks run their forward under activation checkpointing."""

    def __init__(self, blocks: list[torch.nn.Module]):
        self.blocks = blocks

    def __enter__(self) -> "Checkpointed":
        return self

    def __exit__(self, *exc) -> None:
        self._clear()

    def _clear(self) -> None:
        for block in self.blocks:
            vars(block).pop("forward", None)

    def choose(self, n_checkpointed: int) -> None:
        self._clear()
        for block in self.blocks[:n_checkpointed]:
            block.forward = self._wrap(block.forward)

    @staticmethod
    def _wrap(original: Callable) -> Callable:
        def forward(*args, **kwargs):
            return checkpoint(original, *args, use_reentrant=False, **kwargs)
        return forward
