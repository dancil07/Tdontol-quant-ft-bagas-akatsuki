"""Side information of the freeform codec: row and column classes, byte-plane packing, bf16 scale helpers, patches."""

import numpy as np
import zstandard

from src.core.constants import (CLASS_STEPS_PER_OCTAVE, COL_CLASS_BIAS, COL_CLASS_COUNT, ROW_CLASS_BIAS,
                                ROW_CLASS_COUNT, SIDEINFO_ZSTD_LEVEL)

_ROW_BLOCK_ELEMENTS = 1 << 22  # bounds the float64 temporaries of the class computation


def _class(magnitude: np.ndarray, bias: int, count: int) -> np.ndarray:
    """0 where the magnitude is 0, else clip(rint(steps * log2(m)) + bias, 1, count - 1)."""
    out = np.zeros(len(magnitude), dtype=np.uint8)
    nz = magnitude > 0
    out[nz] = np.clip(np.rint(CLASS_STEPS_PER_OCTAVE * np.log2(magnitude[nz])) + bias, 1, count - 1).astype(np.uint8)
    return out


def classes_from_levels(levels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(row classes uint8 [R], column classes uint8 [C]) of an integer level matrix."""
    rows, cols = levels.shape
    step = max(1, _ROW_BLOCK_ELEMENTS // max(1, cols))
    a = np.empty(rows, dtype=np.float64)
    for i in range(0, rows, step):
        a[i:i + step] = np.abs(levels[i:i + step]).mean(axis=1, dtype=np.float64)
    live = np.flatnonzero(a > 0)
    b = np.zeros(cols, dtype=np.float64)
    for i in range(0, len(live), step):
        idx = live[i:i + step]
        b += (np.abs(levels[idx]) / a[idx, None]).sum(axis=0)
    if len(live):
        b /= len(live)
    return _class(a, ROW_CLASS_BIAS, ROW_CLASS_COUNT), _class(b, COL_CLASS_BIAS, COL_CLASS_COUNT)


def pack_array(a: np.ndarray) -> bytes:
    """One zstd frame of the little-endian byte planes of an array (plane 0 = least significant bytes)."""
    a = np.ascontiguousarray(a).reshape(-1)
    le = a.astype(a.dtype.newbyteorder("<"), copy=False)
    planes = le.view(np.uint8).reshape(len(le), le.dtype.itemsize).T
    return zstandard.ZstdCompressor(level=SIDEINFO_ZSTD_LEVEL).compress(np.ascontiguousarray(planes).tobytes())


def round_bf16(x: np.ndarray) -> np.ndarray:
    """float32 rounded to the nearest bf16 value (ties to even), kept as float32."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)
    return np.where(np.isfinite(x), r, x)


def is_bf16_exact(x: np.ndarray) -> bool:
    x = np.ascontiguousarray(x, dtype=np.float32)
    return bool(((x.view(np.uint32) & np.uint32(0xFFFF)) == 0).all())


def pack_patches(pos: np.ndarray, val: np.ndarray) -> tuple[bytes, str, bytes]:
    """(position blob, "U32" | "U64", value blob). Positions are stored as consecutive differences, the first absolute."""
    pos = np.asarray(pos, dtype=np.int64).reshape(-1)
    delta = np.diff(pos, prepend=0)
    wide = len(delta) > 0 and int(delta.max()) > 2 ** 32 - 1
    name = "U64" if wide else "U32"
    return pack_array(delta.astype(np.uint64 if wide else np.uint32)), name, pack_array(np.asarray(val, dtype=np.int32))
