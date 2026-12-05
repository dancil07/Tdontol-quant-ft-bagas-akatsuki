"""Loading a model directory and finding its blocks and linear layers."""

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from src.core.modelspec import ModelSpec, _LAYER_RE


def load_model(model_dir: Path, device, dtype: torch.dtype = torch.bfloat16) -> torch.nn.Module:
    """The model from local files only, in eval mode with no gradients."""
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=dtype, local_files_only=True, trust_remote_code=False)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _layer_prefix(ms: ModelSpec) -> str:
    prefixes = set()
    for lin in ms.linears:
        m = _LAYER_RE.search(lin.name)
        if m:
            prefixes.add(lin.name[:m.start()] + ".layers")
    if len(prefixes) != 1:
        raise ValueError(f"expected exactly one layer prefix, found {sorted(prefixes)}")
    return next(iter(prefixes))


def decoder_module(model, ms: ModelSpec) -> torch.nn.Module:
    """The base module under the causal-LM head (embedding, blocks, final norm): the parent of the block container,
    found through the same prefix as the blocks. Called on ids and mask it returns the final hidden states first."""
    return model.get_submodule(_layer_prefix(ms).removesuffix(".layers"))


def block_modules(model, ms: ModelSpec) -> list[torch.nn.Module]:
    """The decoder blocks in layer order: the container found through the prefix the linear names share."""
    blocks = model.get_submodule(_layer_prefix(ms))
    if len(blocks) != ms.n_layers:
        raise ValueError(f"{len(blocks)} blocks in the model, {ms.n_layers} layers in the spec")
    return [blocks[i] for i in range(ms.n_layers)]


def set_module(model, name: str, module: torch.nn.Module) -> None:
    """Replace the submodule `name` (a dotted path) with `module`."""
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, module)


def linear_modules(model, ms: ModelSpec) -> dict[str, torch.nn.Linear]:
    """LinearInfo.name -> the nn.Linear that holds that weight."""
    out = {}
    for lin in ms.linears:
        module = model.get_submodule(lin.name.removesuffix(".weight"))
        if not isinstance(module, torch.nn.Linear):
            raise ValueError(f"{lin.name} is a {type(module).__name__}, not nn.Linear")
        if tuple(module.weight.shape) != (lin.out_features, lin.in_features):
            raise ValueError(f"{lin.name} has shape {tuple(module.weight.shape)}, spec says "
                             f"{(lin.out_features, lin.in_features)}")
        out[lin.name] = module
    return out
