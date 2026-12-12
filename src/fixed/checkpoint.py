"""Fixed track: replace the linears of a model by frozen QuantLinear modules, export the torch state as a
pack-quantized checkpoint, and read the file back to compare it bit for bit with the model.

Tensors that are not part of a QuantLinear are read through attribute access by their dotted name (the value the
forward uses), not from model.state_dict()."""

import copy
from pathlib import Path

import numpy as np
import torch

from src.core import stio
from src.core.contract import QuantSpec
from src.core.model import linear_modules
from src.core.modelspec import HEAD_NAME, ModelSpec, TensorInfo
from src.fixed import export
from src.fixed.quantizer import QuantLinear, frozen_from_floor


def quantise_model(model: torch.nn.Module, ms: ModelSpec, spec: QuantSpec) -> dict[str, QuantLinear]:
    """Replace every linear of ms.linears by frozen_from_floor(...); the keys are LinearInfo.name."""
    quant = {}
    for name, linear in linear_modules(model, ms).items():
        q = frozen_from_floor(linear, spec.weight_bits, spec.group_size, spec.symmetric)
        parent, _, child = name.removesuffix(".weight").rpartition(".")
        setattr(model.get_submodule(parent), child, q)
        quant[name] = q
    return quant


def _attribute(model: torch.nn.Module, name: str) -> torch.Tensor:
    parent, _, attr = name.rpartition(".")
    return getattr(model.get_submodule(parent), attr)


def _is_head_of_tied(ms: ModelSpec, name: str) -> bool:
    return ms.tied_head and name == HEAD_NAME


def _other_tensors(ms: ModelSpec) -> list[TensorInfo]:
    linears = {lin.name for lin in ms.linears}
    return [t for t in ms.tensors if t.name not in linears and not _is_head_of_tied(ms, t.name)]


def _bf16_bits(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def _check_quant(ms: ModelSpec, quant: dict[str, QuantLinear]) -> None:
    if set(quant) != {lin.name for lin in ms.linears}:
        raise ValueError("quant does not cover exactly the linears of the model spec")
    for name, q in quant.items():
        if q.mode != "frozen":
            raise ValueError(f"{name} is not frozen")
        if not bool(torch.isfinite(q.scale).all()):
            raise ValueError(f"{name} has a scale that is not finite")


def export_model(path: Path, model: torch.nn.Module, ms: ModelSpec, spec: QuantSpec,
                 quant: dict[str, QuantLinear]) -> int:
    """Write the checkpoint of the model's current state and return the bytes written. Raises ValueError before
    anything is written when a QuantLinear is not frozen or a tensor is not finite."""
    _check_quant(ms, quant)
    for t in _other_tensors(ms):
        if not bool(torch.isfinite(_attribute(model, t.name).detach()).all()):
            raise ValueError(f"{t.name} has a value that is not finite")
    return export.write_fixed_checkpoint(
        Path(path), ms, spec, lambda lin: quant[lin.name].export(),
        lambda t: _bf16_bits(_attribute(model, t.name)))


def output_config(ms: ModelSpec, spec: QuantSpec) -> dict:
    """The input config plus the quantization_config block."""
    config = copy.deepcopy(ms.config)
    config["quantization_config"] = export.quantization_config(spec)
    return config


def read_back_problem(path: Path, model: torch.nn.Module, ms: ModelSpec, spec: QuantSpec,
                      quant: dict[str, QuantLinear]) -> str | None:
    """None when every tensor in the file equals the model state bit for bit (codes, scale bits, zero points and
    every other tensor as BF16); otherwise the first difference as a string.

    A symmetric spec never writes weight_zero_point (the validator's decode assumes the fixed offset
    2**(bits-1) instead), so there is nothing to read back there; this rejects the model's own zero point when
    it is not exactly that fixed value, which is the only way a symmetric candidate can silently decode wrong
    (e.g. block-AP's thaw() makes it trainable again regardless of spec.symmetric).
    """
    try:
        bits = spec.weight_bits
        z0 = 2 ** (bits - 1)
        for lin in ms.linears:
            prefix = lin.name.removesuffix(".weight")
            u, scale_bits, zp = quant[lin.name].export()
            words = np.asarray(stio.open_tensor(path, f"{prefix}.weight_packed"))
            if not np.array_equal(export.unpack_codes(words, bits, lin.in_features), u):
                return f"{prefix}: codes differ from the model"
            if not np.array_equal(np.asarray(stio.open_tensor(path, f"{prefix}.weight_scale")), scale_bits):
                return f"{prefix}: scale bits differ from the model"
            if spec.symmetric:
                if not np.array_equal(zp, np.full_like(zp, z0)):
                    return f"{prefix}: zero point is not the fixed {z0} a symmetric format requires"
            else:
                zwords = np.asarray(stio.open_tensor(path, f"{prefix}.weight_zero_point"))
                if not np.array_equal(export.unpack_zero_points(zwords, bits, lin.out_features), zp):
                    return f"{prefix}: zero points differ from the model"
        for t in _other_tensors(ms):
            if not np.array_equal(np.asarray(stio.open_tensor(path, t.name)), _bf16_bits(_attribute(model, t.name))):
                return f"{t.name} differs from the model"
        return None
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def load_exported(path: Path, model: torch.nn.Module, ms: ModelSpec, spec: QuantSpec) -> dict[str, QuantLinear]:
    """Install the content of a checkpoint into a fresh model (frozen mode) and return the QuantLinear modules.

    A symmetric spec has no weight_zero_point tensor to read: the zero point is the fixed 2**(bits-1) the
    validator's decode assumes, reconstructed here rather than read.
    """
    bits, group = spec.weight_bits, spec.group_size
    quant = {}
    for name, linear in linear_modules(model, ms).items():
        prefix = name.removesuffix(".weight")
        device = linear.weight.device
        scale_bits = np.array(stio.open_tensor(path, f"{prefix}.weight_scale"))
        scale = torch.from_numpy(scale_bits.view(np.int16)).view(torch.bfloat16).to(torch.float32).to(device)
        codes = export.unpack_codes(np.array(stio.open_tensor(path, f"{prefix}.weight_packed")), bits,
                                    linear.in_features)
        if spec.symmetric:
            zp = np.full((linear.out_features, linear.in_features // group), 2 ** (bits - 1), dtype=np.int64)
        else:
            zp = export.unpack_zero_points(np.array(stio.open_tensor(path, f"{prefix}.weight_zero_point")), bits,
                                           linear.out_features).astype(np.int64)
        q = QuantLinear(linear.weight, linear.bias, bits, group, scale, torch.from_numpy(zp).to(device), spec.symmetric)
        q.freeze(None)
        q.codes = torch.from_numpy(codes).to(device)
        parent, _, child = prefix.rpartition(".")
        setattr(model.get_submodule(parent), child, q)
        quant[name] = q
    with torch.no_grad():
        for t in _other_tensors(ms):
            target = _attribute(model, t.name)
            bits16 = np.array(stio.open_tensor(path, t.name))
            target.copy_(torch.from_numpy(bits16.view(np.int16)).view(torch.bfloat16).to(target.device).to(target.dtype))
    return quant
