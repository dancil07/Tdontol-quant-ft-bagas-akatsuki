"""Block calls recorded from the model's own forward, so no code per architecture is needed.

A forward pre-hook on every block captures the keyword arguments the model passes to it (rotary tables, masks and
so on); `run_block` replays a block with them. A recording is valid only for the sequence length it was made at.
"""
from dataclasses import dataclass

import torch


@dataclass
class BlockCalls:
    kwargs: list[dict]  # per block: keyword arguments of its forward, recorded at batch size 1
    tokens: int         # sequence length at recording; callers use the recording only for this length
    dropped: list[str]  # sorted unique names of keyword arguments that were not plain data and so not kept


class _StopAtFirstBlock(Exception):
    def __init__(self, hidden: torch.Tensor):
        super().__init__("stopped at the first block")
        self.hidden = hidden


def _detach(value):
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, tuple):
        return tuple(_detach(v) for v in value)
    if isinstance(value, list):
        return [_detach(v) for v in value]
    if isinstance(value, dict):
        return {k: _detach(v) for k, v in value.items()}
    return value


def _is_plain(value) -> bool:
    if value is None or isinstance(value, (bool, int, float, str, torch.Tensor)):
        return True
    if isinstance(value, (tuple, list)):
        return all(_is_plain(v) for v in value)
    if isinstance(value, dict):
        return all(_is_plain(v) for v in value.values())
    return False


def _hidden_of(args) -> torch.Tensor:
    if not args or not isinstance(args[0], torch.Tensor):
        raise ValueError("the first positional argument of a block must be the hidden state tensor")
    return args[0]


def record_calls(model, blocks: list[torch.nn.Module], input_ids: torch.Tensor) -> BlockCalls:
    if input_ids.dim() != 2 or input_ids.shape[0] != 1:
        raise ValueError(f"record_calls needs input_ids of shape [1, T], got {tuple(input_ids.shape)}")
    seen: dict[int, dict] = {}
    dropped: set[str] = set()
    handles = []

    def make_hook(index: int):
        def hook(module, args, kwargs):
            _hidden_of(args)
            # only plain data is kept: any other object may be state that changes with every call
            kept = {k: _detach(v) for k, v in kwargs.items() if _is_plain(v)}
            dropped.update(k for k in kwargs if k not in kept)
            seen.setdefault(index, kept)
        return hook

    try:
        for i, blk in enumerate(blocks):
            handles.append(blk.register_forward_pre_hook(make_hook(i), with_kwargs=True))
        with torch.no_grad():
            model(input_ids)
    finally:
        for h in handles:
            h.remove()
    missing = [i for i in range(len(blocks)) if i not in seen]
    if missing:
        raise ValueError(f"the forward did not call blocks {missing}")
    return BlockCalls(kwargs=[seen[i] for i in range(len(blocks))], tokens=int(input_ids.shape[1]),
                      dropped=sorted(dropped))


def first_hidden(model, blocks: list[torch.nn.Module], input_ids: torch.Tensor) -> torch.Tensor:
    def hook(module, args, kwargs):
        raise _StopAtFirstBlock(_hidden_of(args).detach())

    handle = blocks[0].register_forward_pre_hook(hook, with_kwargs=True)
    try:
        with torch.no_grad():
            model(input_ids)
    except _StopAtFirstBlock as stop:
        return stop.hidden
    finally:
        handle.remove()
    raise ValueError("the forward finished without calling the first block")


def run_block(block: torch.nn.Module, hidden: torch.Tensor, kwargs: dict) -> torch.Tensor:
    out = block(hidden, **kwargs)
    return out[0] if isinstance(out, tuple) else out


def replay_error(model, blocks: list[torch.nn.Module], calls: BlockCalls, input_ids: torch.Tensor) -> float:
    """Relative max error of replaying the blocks with the recorded kwargs against the model's own last block output."""
    if input_ids.dim() != 2 or input_ids.shape[1] != calls.tokens:
        raise ValueError(f"input_ids must have {calls.tokens} tokens, got shape {tuple(input_ids.shape)}")
    seen = {}

    def hook(module, args, output):
        seen["o"] = (output[0] if isinstance(output, tuple) else output).detach()

    handle = blocks[-1].register_forward_hook(hook)
    try:
        with torch.no_grad():
            model(input_ids)
    finally:
        handle.remove()
    with torch.no_grad():
        x = first_hidden(model, blocks, input_ids)
        for blk, kw in zip(blocks, calls.kwargs):
            x = run_block(blk, x, kw)
    ref = seen["o"].float(); x = x.float()
    rms = ref.pow(2).mean().sqrt().item()
    return float((x - ref).abs().max().item() / max(rms, 1e-12))
