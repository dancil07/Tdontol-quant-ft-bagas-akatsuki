"""The trained parameters of the fixed track as float32 masters.

Embedding, head and 1-D parameters (norms, biases) are stored as float32 `Parameter`s behind a `Cast` parametrisation
that gives the model the dtype it was loaded in, so small optimiser updates accumulate in the master and the forward
(and the export, which reads `module.weight`) sees the rounded value. The quantisation scales are float32 already.
No branch on a model name or type."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch.nn.utils import parametrize

from src.core.modelspec import ModelSpec
from src.fixed.quantizer import QuantLinear

GROUP_ORDER = ("scales", "embed", "head", "norms")


class Cast(torch.nn.Module):
    """Parametrisation: the float32 master -> the dtype the model computes in."""

    def __init__(self, dtype: torch.dtype):
        super().__init__()
        self.dtype = dtype

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        return w.to(self.dtype)


@dataclass
class Trainable:
    groups: dict[str, list[torch.nn.Parameter]]
    n_params: int
    # master -> (dtype of the model, [(owner module, attribute name), ...]); a tied matrix has two owners
    _owners: dict[int, tuple[torch.dtype, list[tuple[torch.nn.Module, str]]]] = field(default_factory=dict, repr=False)

    def parameters(self) -> list[torch.nn.Parameter]:
        return [p for g in GROUP_ORDER for p in self.groups[g]]

    def snapshot(self) -> list[torch.Tensor]:
        return [p.detach().clone() for p in self.parameters()]

    def load(self, values: Sequence[torch.Tensor]) -> None:
        params = self.parameters()
        if len(values) != len(params):
            raise ValueError(f"{len(values)} values for {len(params)} parameters")
        with torch.no_grad():
            for p, v in zip(params, values):
                p.copy_(v)

    def restore(self) -> None:
        """Give the model plain parameters of its own dtype back (the cast values), all frozen."""
        for g in ("embed", "head", "norms"):
            for master in self.groups[g]:
                dtype, owners = self._owners[id(master)]
                value = getattr(owners[0][0], owners[0][1]).detach().to(dtype).clone()
                plain = torch.nn.Parameter(value, requires_grad=False)
                for module, name in owners:
                    parametrize.remove_parametrizations(module, name, leave_parametrized=False)
                    setattr(module, name, plain)
        for p in self.parameters():
            p.requires_grad_(False)


def _owners_by_parameter(model: torch.nn.Module) -> dict[int, list[tuple[torch.nn.Module, str]]]:
    owners: dict[int, list[tuple[torch.nn.Module, str]]] = {}
    for module in model.modules():
        for name, p in module._parameters.items():
            if p is not None:
                owners.setdefault(id(p), []).append((module, name))
    return owners


def make_trainable(model: torch.nn.Module, ms: ModelSpec, quant: dict[str, QuantLinear]) -> Trainable:
    """Scales of every QuantLinear, the embedding, the head (when not the embedding's own object) and every other
    1-D parameter become trainable; everything else stays frozen."""
    scales = [quant[name].scale for name in sorted(quant)]
    embed = model.get_input_embeddings().weight
    head_weight = model.get_output_embeddings().weight
    head = [] if head_weight is embed else [head_weight]
    special = {id(embed), id(head_weight)} | {id(s) for s in scales}
    norms, seen = [], set()
    for p in model.parameters():
        if p.ndim == 1 and id(p) not in special and id(p) not in seen:
            seen.add(id(p))
            norms.append(p)
    owners = _owners_by_parameter(model)
    trainable = Trainable({"scales": scales, "embed": [embed], "head": head, "norms": norms}, 0)

    for p in model.parameters():
        p.requires_grad_(False)
    for g in ("embed", "head", "norms"):
        for p in trainable.groups[g]:
            dtype = p.dtype
            p.data = p.data.float()            # the one master object, shared by every owner of a tied matrix
            own = owners[id(p)]
            for module, name in own:
                parametrize.register_parametrization(module, name, Cast(dtype), unsafe=True)
            trainable._owners[id(p)] = (dtype, own)
            p.requires_grad_(True)
    for s in scales:
        s.requires_grad_(True)
    trainable.n_params = sum(p.numel() for p in trainable.parameters())
    return trainable


class Ema:
    """Exponential moving average of the trainable parameters, in float32 on the parameters' own devices."""

    def __init__(self, trainable: Trainable, decay: float):
        self.trainable = trainable
        self.decay = decay
        self.updates = 0
        self._values = trainable.snapshot()

    def update(self) -> None:
        with torch.no_grad():
            for e, p in zip(self._values, self.trainable.parameters()):
                e.mul_(self.decay).add_(p.detach(), alpha=1.0 - self.decay)
        self.updates += 1

    def values(self) -> list[torch.Tensor]:
        return [e.clone() for e in self._values]
