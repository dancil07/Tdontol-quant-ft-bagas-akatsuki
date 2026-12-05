"""Torch-free safetensors reader and writer (numpy only)."""

import json
import math
import struct
from pathlib import Path
from typing import Callable, Iterable, Union

import numpy as np

# safetensors dtype string -> (numpy type, bytes per element). BF16 and F16 are handled as uint16 bit patterns.
_DTYPES: dict[str, tuple[type, int]] = {
    "BOOL": (np.bool_, 1),
    "U8": (np.uint8, 1), "I8": (np.int8, 1),
    "I16": (np.int16, 2), "U16": (np.uint16, 2),
    "I32": (np.int32, 4), "U32": (np.uint32, 4),
    "I64": (np.int64, 8), "U64": (np.uint64, 8),
    "F16": (np.uint16, 2), "BF16": (np.uint16, 2),
    "F32": (np.float32, 4), "F64": (np.float64, 8),
}

TensorData = Union[np.ndarray, Callable[[], np.ndarray]]


def _dtype(name: str) -> tuple[type, int]:
    try:
        return _DTYPES[name]
    except KeyError:
        raise ValueError(f"unknown safetensors dtype {name!r}") from None


def _read_header_raw(path: Path) -> tuple[dict, int]:
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: file too short for a safetensors header")
        (n,) = struct.unpack("<Q", raw)
        body = f.read(n)
    if len(body) != n:
        raise ValueError(f"{path}: truncated safetensors header")
    try:
        header = json.loads(body)
    except ValueError as e:
        raise ValueError(f"{path}: safetensors header is not JSON") from e
    if not isinstance(header, dict):
        raise ValueError(f"{path}: safetensors header is not an object")
    return header, 8 + n


def read_header(path: Path) -> dict[str, dict]:
    """Tensor name -> {"dtype", "shape", "data_offsets"}, without __metadata__."""
    header, _ = _read_header_raw(Path(path))
    header.pop("__metadata__", None)
    return header


def data_start(path: Path) -> int:
    """Byte offset where the tensor data begins."""
    return _read_header_raw(Path(path))[1]


def open_tensor(path: Path, name: str) -> np.ndarray:
    """Read-only memmap of one tensor. BF16 and F16 come back as uint16 bit patterns."""
    path = Path(path)
    header, start = _read_header_raw(path)
    try:
        info = header[name]
    except KeyError:
        raise KeyError(f"{name} not in {path}") from None
    np_type, _ = _dtype(info["dtype"])
    shape = tuple(info["shape"])
    begin, end = info["data_offsets"]
    if end == begin:
        out = np.empty(shape, dtype=np_type)
        out.flags.writeable = False
        return out
    return np.memmap(path, dtype=np_type, mode="r", offset=start + begin, shape=shape)


def to_bf16_bits(array: np.ndarray, dtype: str) -> np.ndarray:
    """BF16 bit patterns (uint16, same shape). F32 is rounded to nearest even like torch's bfloat16 cast."""
    if dtype == "BF16":
        return np.asarray(array, dtype=np.uint16)
    if dtype == "F16":
        f32 = np.asarray(array, dtype=np.uint16).view(np.float16).astype(np.float32)
    else:
        f32 = np.asarray(array).astype(np.float32)
    f32 = np.ascontiguousarray(f32)
    u = f32.view(np.uint32)
    rounded = ((u + (np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1)))) >> np.uint32(16)).astype(np.uint16)
    nan = np.isnan(f32)
    if nan.any():  # keep NaN a (quiet) NaN instead of letting the carry turn it into inf
        rounded = np.where(nan, ((u >> np.uint32(16)) | np.uint32(0x40)).astype(np.uint16), rounded)
    return rounded.reshape(np.shape(array))


def write_safetensors(path: Path, tensors: Iterable[tuple[str, str, tuple[int, ...], TensorData]]) -> int:
    """Write a safetensors file and return the bytes written.

    The header is computed from names, dtypes and shapes alone. A fourth element may be a zero-argument
    callable; it is called when its turn to be written comes and its result is dropped right after.
    """
    entries = list(tensors)
    header: dict = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, dtype, shape, _ in entries:
        _, itemsize = _dtype(dtype)
        nbytes = math.prod(shape) * itemsize
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    body = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    body += b" " * (-(8 + len(body)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(body)))
        f.write(body)
        f.flush()  # header is on disk before the first (possibly lazy) tensor is produced
        for name, dtype, shape, data in entries:
            arr = data() if callable(data) else data
            np_type, _ = _dtype(dtype)
            if arr.dtype != np.dtype(np_type) or tuple(arr.shape) != tuple(shape):
                raise ValueError(
                    f"{name}: array is {arr.dtype}{tuple(arr.shape)}, declared {dtype}{tuple(shape)}")
            f.write(np.ascontiguousarray(arr).astype(arr.dtype.newbyteorder("<"), copy=False).data)
            del arr, data
        return f.tell()
