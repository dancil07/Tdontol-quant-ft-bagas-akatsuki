"""Interleaved rANS stream encoder (numpy). The matching decoder lives in decoder/decode.py.

State is int64 with the invariant 2**31 <= x < 2**63, renormalisation moves 32-bit words, and the frequencies of a
context sum to 2**RANS_PROB_BITS. Lane l of K lanes holds the positions p with p % K == l of a chunk.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.core.constants import RANS_PROB_BITS

_TOTAL = 1 << RANS_PROB_BITS
_LOWER = 1 << 31  # the lower bound of the state; also the initial state of every lane


@dataclass(frozen=True)
class GlobalTables:
    freq: np.ndarray  # int64 [G + 1]; the last entry is the identity symbol with frequency 65536
    crel: np.ndarray  # int64 [G + 1]; cumulative frequency inside its context
    cabs: np.ndarray  # int64 [G + 1]; (context << 16) + crel, increasing globally
    base: np.ndarray  # int64 [n_ctx + 1]; first global index of each context; base[n_ctx] is the identity symbol
    n_ctx: int


def global_tables(freqs: Sequence[np.ndarray]) -> GlobalTables:
    """Concatenate per-context frequency tables and append the identity context (one symbol, frequency 65536)."""
    parts = []
    for f in freqs:
        f = np.asarray(f, dtype=np.int64)
        if f.ndim != 1 or len(f) == 0 or f.min() < 1 or int(f.sum()) != _TOTAL:
            raise ValueError(f"a context needs frequencies of at least 1 that sum to {_TOTAL}")
        parts.append(f)
    n_ctx = len(parts)
    parts.append(np.array([_TOTAL], dtype=np.int64))
    freq = np.concatenate(parts)
    sizes = np.array([len(p) for p in parts], dtype=np.int64)
    base = np.concatenate(([0], np.cumsum(sizes)[:-1]))  # start index of every context, identity included
    ctx_of = np.repeat(np.arange(n_ctx + 1, dtype=np.int64), sizes)
    csum = np.cumsum(freq)
    crel = csum - freq - (csum[base] - freq[base])[ctx_of]
    cabs = (ctx_of << RANS_PROB_BITS) + crel
    assert (np.diff(cabs) > 0).all()
    return GlobalTables(freq=freq, crel=crel, cabs=cabs, base=base, n_ctx=n_ctx)


class StreamEncoder:
    """Pushes chunks in the REVERSE of decode order; `finish` returns states and words laid out for a forward decoder."""

    def __init__(self, lanes: int):
        if lanes < 1:
            raise ValueError("lanes must be positive")
        self.lanes = lanes
        self._x = np.full(lanes, _LOWER, dtype=np.int64)
        self._blocks: list[np.ndarray] = []  # one block per push, each already in decode order

    def push(self, g: np.ndarray, gt: GlobalTables) -> None:
        """One chunk: int32 global symbol indices in decode order, padded here to a multiple of `lanes`."""
        g = np.asarray(g).reshape(-1)
        n = len(g)
        if n == 0:
            return
        k = self.lanes
        steps = -(-n // k)
        grid = np.full(steps * k, len(gt.freq) - 1, dtype=np.int64)  # pad with the identity symbol
        grid[:n] = g
        grid = grid.reshape(steps, k)
        freq, crel = gt.freq, gt.crel
        x = self._x
        out: list[np.ndarray] = []
        for s in range(steps - 1, -1, -1):
            gs = grid[s]
            f = freq.take(gs)
            m = (x >> 47) >= f
            if m.any():
                out.append((x[m] & 0xFFFFFFFF).astype(np.uint32))  # lanes ascending: reversing the step list gives decode order
                x = np.where(m, x >> 32, x)
            q, r = np.divmod(x, f)
            x = (q << RANS_PROB_BITS) + r + crel.take(gs)
        self._x = x
        self._blocks.append(np.concatenate(out[::-1]) if out else np.zeros(0, dtype=np.uint32))

    def finish(self) -> tuple[np.ndarray, np.ndarray]:
        """(state int64 [lanes], words uint32 [n]); the decoder reads the words forward."""
        words = np.concatenate(self._blocks[::-1]) if self._blocks else np.zeros(0, dtype=np.uint32)
        return self._x.copy(), words.astype(np.uint32, copy=False)
