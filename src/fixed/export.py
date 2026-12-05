"""Fixed-track checkpoint: bit packing, expected tensor set, quantization config, writer and self check."""

import math
from pathlib import Path
from typing import Callable

import numpy as np

from src.core import stio
from src.core.contract import QuantSpec
from src.core.modelspec import HEAD_NAME, LinearInfo, ModelSpec, TensorInfo

_WORD_BITS = 32
_SUFFIXES = ("weight_packed", "weight_scale", "weight_shape", "weight_zero_point")


def pack_codes(u: np.ndarray, bits: int) -> np.ndarray:
    """uint8 [out, n] -> int32 [out, ceil(n * bits / 32)]. Value i occupies stream bits [i*bits, (i+1)*bits);
    stream bit k is bit k % 32 of word k // 32; words are two's-complement int32."""
    u = np.asarray(u, dtype=np.uint8)
    rows, n = u.shape
    n_words = math.ceil(n * bits / _WORD_BITS)
    stream = np.zeros((rows, n_words * _WORD_BITS), dtype=np.uint8)
    for b in range(bits):
        stream[:, b:n * bits:bits] = (u >> np.uint8(b)) & np.uint8(1)
    packed = np.packbits(stream, axis=1, bitorder="little")  # byte j of a word holds stream bits 8j..8j+7
    return np.ascontiguousarray(packed).view("<u4").astype("<u4").view(np.int32).reshape(rows, n_words)


def unpack_codes(words: np.ndarray, bits: int, n: int) -> np.ndarray:
    """Inverse of pack_codes: int32 [out, words] -> uint8 [out, n]."""
    words = np.ascontiguousarray(np.asarray(words, dtype=np.int32))
    rows = words.shape[0]
    stream = np.unpackbits(words.astype("<i4").view(np.uint8).reshape(rows, -1), axis=1, bitorder="little")
    u = np.zeros((rows, n), dtype=np.uint8)
    for b in range(bits):
        u |= stream[:, b:n * bits:bits] << np.uint8(b)
    return u


def pack_zero_points(u: np.ndarray, bits: int) -> np.ndarray:
    """uint8 [out, groups] -> int32 [ceil(out * bits / 32), groups], packed along dimension 0."""
    return np.ascontiguousarray(pack_codes(np.asarray(u, dtype=np.uint8).T, bits).T)


def unpack_zero_points(words: np.ndarray, bits: int, out: int) -> np.ndarray:
    """Inverse of pack_zero_points: int32 [words, groups] -> uint8 [out, groups]."""
    return np.ascontiguousarray(unpack_codes(np.asarray(words).T, bits, out).T)


def expected_fixed_tensors(ms: ModelSpec, spec: QuantSpec) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Tensor name -> (safetensors dtype, shape) of the checkpoint we write. Quantised linears become the packed
    entries, every other tensor stays BF16 at its own shape. lm_head.weight is required for an untied model and
    never written for a tied one (the validator treats a stored head of a tied model as optional)."""
    linears = {lin.name: lin for lin in ms.linears}
    bits = spec.weight_bits
    expected: dict[str, tuple[str, tuple[int, ...]]] = {}
    for t in sorted(ms.tensors, key=lambda t: t.name):
        lin = linears.get(t.name)
        if lin is None:
            if ms.tied_head and t.name == HEAD_NAME:
                continue
            expected[t.name] = ("BF16", t.shape)
            continue
        if lin.in_features % spec.group_size:
            raise ValueError(
                f"{lin.name}: in_features {lin.in_features} is not a multiple of group size {spec.group_size}")
        prefix = lin.name[: -len(".weight")]
        groups = lin.in_features // spec.group_size
        expected[f"{prefix}.weight_packed"] = ("I32", (lin.out_features, math.ceil(lin.in_features * bits / _WORD_BITS)))
        expected[f"{prefix}.weight_scale"] = ("BF16", (lin.out_features, groups))
        expected[f"{prefix}.weight_shape"] = ("I64", (2,))
        if not spec.symmetric:
            expected[f"{prefix}.weight_zero_point"] = (
                "I32", (math.ceil(lin.out_features * bits / _WORD_BITS), groups))
    return expected


def quantization_config(spec: QuantSpec) -> dict:
    """The quantization_config block of config.json (compressed-tensors, pack-quantized)."""
    return {
        "quant_method": "compressed-tensors", "format": "pack-quantized", "ignore": ["lm_head"],
        "kv_cache_scheme": None,
        "config_groups": {"group_0": {
            "targets": ["Linear"], "format": "pack-quantized",
            "weights": {"type": "int", "strategy": "group", "num_bits": spec.weight_bits,
                        "group_size": spec.group_size, "symmetric": spec.symmetric, "actorder": None,
                        "scale_dtype": f"torch.{spec.scale_dtype}"},
            "input_activations": None, "output_activations": None}}}


def write_fixed_checkpoint(path: Path, ms: ModelSpec, spec: QuantSpec,
                           quantised: Callable[[LinearInfo], tuple[np.ndarray, np.ndarray, np.ndarray]],
                           others: Callable[[TensorInfo], np.ndarray]) -> int:
    """Write the checkpoint (tensors in name order, one tensor in memory at a time) and return the bytes written.

    quantised(linear) returns (u_codes uint8 [out, in], scale_bits uint16 [out, groups], u_zp uint8 [out, groups]);
    others(tensor) returns BF16 bit patterns (uint16).
    """
    expected = expected_fixed_tensors(ms, spec)
    linears = {lin.name[: -len(".weight")]: lin for lin in ms.linears}
    infos = {t.name: t for t in ms.tensors}
    cache: dict = {}  # holds the packed arrays of the linear being written, nothing else

    def packed(prefix: str) -> dict[str, np.ndarray]:
        if cache.get("prefix") != prefix:
            cache.clear()
            lin = linears[prefix]
            u, scale_bits, zp = quantised(lin)
            cache["prefix"] = prefix
            cache["arrays"] = {
                "weight_packed": pack_codes(u, spec.weight_bits),
                "weight_scale": np.ascontiguousarray(scale_bits, dtype=np.uint16),
                "weight_shape": np.array([lin.out_features, lin.in_features], dtype=np.int64),
                "weight_zero_point": pack_zero_points(zp, spec.weight_bits),
            }
        return cache["arrays"]

    def lazy(name: str) -> Callable[[], np.ndarray]:
        prefix, _, suffix = name.rpartition(".")
        if name in infos:
            return lambda: others(infos[name])
        return lambda: packed(prefix)[suffix]

    entries = [(name, dtype, shape, lazy(name)) for name, (dtype, shape) in expected.items()]
    return stio.write_safetensors(Path(path), entries)


def _bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint32) << np.uint32(16)).view(np.float32)


def self_check(path: Path, ms: ModelSpec, spec: QuantSpec) -> str | None:
    """First problem found in the written checkpoint as a string, or None. Never raises."""
    try:
        header = stio.read_header(Path(path))
        got = {k: (v["dtype"], tuple(v["shape"])) for k, v in header.items()}
        expected = expected_fixed_tensors(ms, spec)
        for name in sorted(set(expected) | set(got)):
            if name not in got:
                return f"missing tensor {name}"
            if name not in expected:
                return f"unexpected tensor {name}"
            if got[name] != expected[name]:
                return f"{name}: header has {got[name]}, expected {expected[name]}"
        for lin in ms.linears:
            prefix = lin.name[: -len(".weight")]
            shape = stio.open_tensor(Path(path), f"{prefix}.weight_shape").tolist()
            if shape != [lin.out_features, lin.in_features]:
                return f"{prefix}.weight_shape is {shape}, expected {[lin.out_features, lin.in_features]}"
            scale = _bf16_to_f32(np.asarray(stio.open_tensor(Path(path), f"{prefix}.weight_scale")))
            if not (np.isfinite(scale).all() and (scale > 0).all()):
                return f"{prefix}.weight_scale has a value that is not positive and finite"
        return None
    except Exception as e:
        return f"{type(e).__name__}: {e}"
