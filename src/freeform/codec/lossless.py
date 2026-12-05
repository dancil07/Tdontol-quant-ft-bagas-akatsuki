"""Lossless bf16 chunk coding: split the 16-bit patterns into a high and a low byte plane, one zstd frame each."""

import numpy as np
import zstandard

from src.core import constants


def encode_chunk(bits: np.ndarray) -> tuple[bytes, bytes]:
    """Return (zstd frame of the high bytes, zstd frame of the low bytes) of a uint16 array."""
    bits = np.ascontiguousarray(bits, dtype=np.uint16).reshape(-1)
    hi = (bits >> np.uint16(8)).astype(np.uint8)
    lo = (bits & np.uint16(0xFF)).astype(np.uint8)
    cctx = zstandard.ZstdCompressor(level=constants.ZSTD_LEVEL)  # one object per call: not thread-safe when shared
    return cctx.compress(hi), cctx.compress(lo)
