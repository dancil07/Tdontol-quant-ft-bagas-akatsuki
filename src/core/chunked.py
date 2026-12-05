"""Logits only where the loss needs them. The model's decoder runs to the final hidden states, the rows of the positions
that carry a loss are taken, and the output head (with the soft-cap the model's own forward applies) turns them into
logits a chunk of at most LOSS_CHUNK_ELEMENTS // vocabulary positions at a time. For a loss with gradients only one
chunk's logits are alive: every chunk's loss is back-propagated on its own into a leaf copy of the hidden states, and the
collected gradient then goes through the decoder once. No branch on a model name or type; config values are read
generically."""

import math
from collections.abc import Callable

import torch

from src.core import constants
from src.core.model import decoder_module


def chunk_positions(vocab: int) -> int:
    """Positions whose logits are held at once."""
    return max(1, constants.LOSS_CHUNK_ELEMENTS // vocab)


def softcap_of(model) -> float | None:
    """The final logit soft-cap of the model's config (`final_logit_softcapping`), None when it has none."""
    config = model.config
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    cap = getattr(text, "final_logit_softcapping", None)
    return None if cap is None else float(cap)


def hidden_states(model, ms, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """[B, T, hidden]: what the decoder gives the output head. The WHOLE model's forward runs (no key-value cache, the
    head on one position only, `logits_to_keep=1`) and a forward hook on the decoder keeps its last hidden state; those
    one-position logits are ignored. The hook is removed also when the forward raises."""
    captured: list[torch.Tensor] = []
    hook = decoder_module(model, ms).register_forward_hook(
        lambda module, args, out: captured.append(out if isinstance(out, torch.Tensor) else out[0]))
    try:
        model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=1)
    finally:
        hook.remove()
    return captured[0]


def head_difference(model, ms, ids: torch.Tensor, mask: torch.Tensor, cols: torch.Tensor,
                    softcap: float | None) -> float:
    """Largest difference between our head logits and the model's own at the positions `cols` of the one row `ids`
    [1, T], relative to the largest own logit (at least 1). Infinite when the model's forward does not take
    `logits_to_keep`. One extra forward without gradients."""
    with torch.no_grad():
        captured: list[torch.Tensor] = []
        hook = decoder_module(model, ms).register_forward_hook(
            lambda module, args, out: captured.append(out if isinstance(out, torch.Tensor) else out[0]))
        try:
            own = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=cols).logits[0]
        except TypeError:
            return math.inf
        finally:
            hook.remove()
        mine = head_logits(model, captured[0][0, cols], softcap)
        scale = max(float(own.abs().max()), 1.0)
        return float((mine.float() - own.float()).abs().max()) / scale


def check_positions(n_tokens: int, device) -> torch.Tensor:
    """Up to HEAD_CHECK_POSITIONS columns of a row of `n_tokens` real tokens, spread over the row."""
    last = max(n_tokens - 2, 0)
    cols = sorted({0, last // 2, last})[:constants.HEAD_CHECK_POSITIONS]
    return torch.as_tensor(cols, dtype=torch.long, device=device)


def head_agrees(model, ms, ids: torch.Tensor, mask: torch.Tensor, cols: torch.Tensor, softcap: float | None,
                log: Callable[[str], None] | None) -> bool:
    """False, with a log line, when the head's logits made here differ from the model's own by more than
    HEAD_CHECK_TOLERANCE: the model's wrapper does something after its decoder that this path does not know."""
    d = head_difference(model, ms, ids, mask, cols, softcap)
    if d <= constants.HEAD_CHECK_TOLERANCE:
        return True
    if log is not None:
        log(f"qc.e2e: the head's logits differ from the model's own (max {d:.3g}): full logits for this stage")
    return False


def head_logits(model, hidden: torch.Tensor, softcap: float | None) -> torch.Tensor:
    """The output head on `hidden` [N, hidden], then the soft-cap as the model's own forward applies it."""
    logits = model.get_output_embeddings()(hidden)
    if softcap is not None:
        logits = torch.tanh(logits / softcap) * softcap
    return logits


def backward_in_chunks(hidden: torch.Tensor, chunk_loss: Callable[[torch.Tensor, int, int], torch.Tensor],
                       step: int) -> float:
    """The sum of `chunk_loss(rows, lo, hi)` over chunks of `step` rows of `hidden` [N, h] (the loss of each chunk
    already weighted as it is to count in the total). With `hidden` in a graph the gradients are accumulated: each
    chunk's loss is back-propagated into a leaf copy of its rows, and the collected gradient goes through `hidden` once.
    NaN, with nothing sent back through the model, when a chunk's loss is not finite."""
    n = int(hidden.shape[0])
    if not hidden.requires_grad:
        with torch.no_grad():
            total = 0.0
            for lo in range(0, n, step):
                total += float(chunk_loss(hidden[lo:lo + step], lo, min(lo + step, n)).detach())
        return total
    flat = hidden.detach()
    grad = torch.empty_like(flat)
    total = 0.0
    for lo in range(0, n, step):
        hi = min(lo + step, n)
        leaf = flat[lo:hi].clone().requires_grad_(True)
        loss = chunk_loss(leaf, lo, hi)
        value = float(loss.detach())
        if not math.isfinite(value):
            return math.nan
        loss.backward()
        grad[lo:hi] = leaf.grad
        total += value
        del loss, leaf
    if n:
        hidden.backward(grad)
    return total
