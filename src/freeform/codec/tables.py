"""Context model of the freeform codec: (row class, column class) -> context, per-context frequency tables."""

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import zstandard

from src.core.constants import (COL_CLASS_COUNT, MIN_CONTEXT_SYMBOLS, RANS_PROB_BITS, ROW_CLASS_COUNT,
                                SIDEINFO_ZSTD_LEVEL, TABLE_HALF_WIDTH)

_TOTAL = 1 << RANS_PROB_BITS
_V = 2 * TABLE_HALF_WIDTH + 1  # alphabet width of a histogram row
_PAIRS = ROW_CLASS_COUNT * COL_CLASS_COUNT
_BLOCK_ELEMENTS = 1 << 20


@dataclass(frozen=True)
class TableSet:
    pair_ctx: np.ndarray  # uint16 [32, 16]: (row class, column class) -> context
    values: tuple[np.ndarray, ...]  # per context: int16, strictly increasing
    freqs: tuple[np.ndarray, ...]  # per context: int64, every entry >= 1, sum 65536


def _row_blocks(rows: int, cols: int):
    step = max(1, _BLOCK_ELEMENTS // max(1, cols))
    for i in range(0, rows, step):
        yield slice(i, min(rows, i + step))


def pair_histogram(levels, row_cls, col_cls) -> np.ndarray:
    """int64 [32, 16, 511]: counts of each level, clamped to [-255, 255], per (row class, column class)."""
    levels = np.asarray(levels)
    col_part = np.asarray(col_cls, dtype=np.int64)[None, :]
    hist = np.zeros(_PAIRS * _V, dtype=np.int64)
    for sl in _row_blocks(*levels.shape):
        pair = np.asarray(row_cls[sl], dtype=np.int64)[:, None] * COL_CLASS_COUNT + col_part
        key = pair * _V + (np.clip(levels[sl], -TABLE_HALF_WIDTH, TABLE_HALF_WIDTH).astype(np.int64) + TABLE_HALF_WIDTH)
        hist += np.bincount(key.reshape(-1), minlength=_PAIRS * _V)
    return hist.reshape(ROW_CLASS_COUNT, COL_CLASS_COUNT, _V)


def _normalise(counts: np.ndarray) -> np.ndarray:
    """Frequencies >= 1 proportional to the counts that sum to 65536; the difference goes one by one to the largest."""
    f = np.maximum(1, np.rint(counts * (_TOTAL / counts.sum()))).astype(np.int64)
    d = _TOTAL - int(f.sum())
    order = np.argsort(-f, kind="stable")
    n, i = len(f), 0
    while d != 0:
        j = order[i % n]
        i += 1
        if d > 0:
            f[j] += 1
            d -= 1
        elif f[j] > 1:
            f[j] -= 1
            d += 1
    return f


def _context_table(row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(values int16, freqs int64) of one context from its 511 counts."""
    total = int(row.sum())
    if total == 0:
        return np.array([0], dtype=np.int16), np.array([_TOTAL], dtype=np.int64)
    kept = np.flatnonzero((row > 0) & (row * _TOTAL >= total))
    allv = np.arange(_V)
    pos = np.searchsorted(kept, allv)
    lo = kept[np.clip(pos - 1, 0, len(kept) - 1)]
    hi = kept[np.clip(pos, 0, len(kept) - 1)]
    near = np.where(np.abs(allv - lo) <= np.abs(hi - allv), lo, hi)  # ties go to the smaller value
    near[kept] = kept
    merged = np.bincount(np.searchsorted(kept, near), weights=row, minlength=len(kept))
    return (kept - TABLE_HALF_WIDTH).astype(np.int16), _normalise(merged)


def build_tables_from_counts(counts: np.ndarray) -> TableSet:
    """Context 0 is the zero context (row or column class 0); then own contexts, class-sum pools, one last pool."""
    pc = counts.sum(axis=2)
    rc, cc = np.meshgrid(np.arange(ROW_CLASS_COUNT), np.arange(COL_CLASS_COUNT), indexing="ij")
    valid = (rc >= 1) & (cc >= 1)
    own = valid & (pc >= MIN_CONTEXT_SYMBOLS)
    gid = rc + cc
    pool = np.bincount(gid[valid & ~own], weights=pc[valid & ~own], minlength=ROW_CLASS_COUNT + COL_CLASS_COUNT)
    pair_ctx = np.zeros((ROW_CLASS_COUNT, COL_CLASS_COUNT), dtype=np.int64)
    members: list[list[tuple[int, int]]] = [[]]  # the pairs of each context; the zero context holds none
    for r, c in zip(*np.nonzero(own)):
        pair_ctx[r, c] = len(members)
        members.append([(r, c)])
    pooled = {}
    for gi in range(len(pool)):
        if pool[gi] >= MIN_CONTEXT_SYMBOLS:
            pooled[gi] = len(members)
            members.append([])
    last = None
    for r, c in zip(*np.nonzero(valid & ~own)):
        g = int(gid[r, c])
        if g in pooled:
            ctx = pooled[g]
        else:
            if last is None:
                last = len(members)
                members.append([])
            ctx = last
        pair_ctx[r, c] = ctx
        members[ctx].append((r, c))
    values, freqs = [], []
    for m in members:
        row = np.zeros(_V, dtype=np.int64)
        for r, c in m:
            row += counts[r, c]
        v, f = _context_table(row)
        values.append(v)
        freqs.append(f)
    return TableSet(pair_ctx=pair_ctx.astype(np.uint16), values=tuple(values), freqs=tuple(freqs))


def build_tables(samples: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> TableSet:
    counts = np.zeros((ROW_CLASS_COUNT, COL_CLASS_COUNT, _V), dtype=np.int64)
    for levels, rc, cc in samples:
        counts += pair_histogram(levels, rc, cc)
    return build_tables_from_counts(counts)


def global_values(ts: TableSet) -> np.ndarray:
    """int32 [G]: the level of every global symbol index."""
    return np.concatenate(ts.values).astype(np.int32)


def _nearest_lut(ts: TableSet) -> np.ndarray:
    """int32 [n_ctx, 511]: (context, level + 255) -> global index of the nearest level in that context's table."""
    allv = np.arange(_V)
    lut = np.empty((len(ts.values), _V), dtype=np.int32)
    base = 0
    for c, v in enumerate(ts.values):
        kept = v.astype(np.int64) + TABLE_HALF_WIDTH
        pos = np.searchsorted(kept, allv)
        lo = kept[np.clip(pos - 1, 0, len(kept) - 1)]
        hi = kept[np.clip(pos, 0, len(kept) - 1)]
        near = np.where(np.abs(allv - lo) <= np.abs(hi - allv), lo, hi)
        near[kept] = kept
        lut[c] = base + np.searchsorted(kept, near)
        base += len(v)
    return lut


def symbol_indices(levels, row_cls, col_cls, ts: TableSet) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(g int32 [R, C], patch positions int64 increasing (flat index), patch values int32).

    A level missing from its context's table is coded as the nearest present level and listed as a patch.
    """
    levels = np.asarray(levels)
    rows, cols = levels.shape
    lut = _nearest_lut(ts).reshape(-1)
    gv = global_values(ts)
    g = np.empty((rows, cols), dtype=np.int32)
    pos_parts = []
    col_cls = np.asarray(col_cls, dtype=np.intp)[None, :]
    for sl in _row_blocks(rows, cols):
        ctx = ts.pair_ctx[np.asarray(row_cls[sl], dtype=np.intp)[:, None], col_cls].astype(np.int64)
        lv = levels[sl]
        gb = lut.take(ctx * _V + (np.clip(lv, -TABLE_HALF_WIDTH, TABLE_HALF_WIDTH).astype(np.int64) + TABLE_HALF_WIDTH))
        g[sl] = gb
        bad = np.flatnonzero((gv.take(gb) != lv).reshape(-1))
        pos_parts.append(bad + sl.start * cols)
    pos = np.concatenate(pos_parts).astype(np.int64) if pos_parts else np.zeros(0, dtype=np.int64)
    return g, pos, levels.reshape(-1)[pos].astype(np.int32)


def conditional_entropy_bits(levels, row_cls, col_cls) -> float:
    """Empirical H(level | row class, column class) in total bits, on the original levels (a measuring tool, slow)."""
    levels = np.asarray(levels)
    lo = int(levels.min())
    span = int(levels.max()) - lo + 1
    pair = np.asarray(row_cls, dtype=np.int64)[:, None] * COL_CLASS_COUNT + np.asarray(col_cls, dtype=np.int64)[None, :]
    key = (pair * span + (levels.astype(np.int64) - lo)).reshape(-1)
    uniq, cnt = np.unique(key, return_counts=True)
    tot = np.bincount(uniq // span, weights=cnt, minlength=_PAIRS)
    return float((cnt * np.log2(tot[uniq // span] / cnt)).sum())


def stream_bits(g: np.ndarray, ts: TableSet) -> float:
    """Sum of (16 - log2 frequency) over the coded symbols."""
    freq = np.concatenate(ts.freqs)
    cost = RANS_PROB_BITS - np.log2(freq)
    return float(np.bincount(np.asarray(g).reshape(-1), minlength=len(freq)) @ cost)


def pack_tables(ts: TableSet) -> bytes:
    """One zstd frame of: pair_ctx uint16 [512], symbols per context uint16 [nx], values int16 [ng], freq - 1 uint16 [ng]."""
    raw = (ts.pair_ctx.astype("<u2").tobytes()
           + np.array([len(v) for v in ts.values], dtype="<u2").tobytes()
           + np.concatenate(ts.values).astype("<i2").tobytes()
           + (np.concatenate(ts.freqs) - 1).astype("<u2").tobytes())
    return zstandard.ZstdCompressor(level=SIDEINFO_ZSTD_LEVEL).compress(raw)


def cost_from_counts(counts: np.ndarray, ts: TableSet) -> tuple[float, int]:
    """(stream bits, patch count) of a histogram [32, 16, 511] when coded with `ts`.

    Each of the 511 levels maps to the nearest symbol of its context's table, the same mapping as symbol_indices.
    """
    freq = np.concatenate(ts.freqs)
    cost = RANS_PROB_BITS - np.log2(freq)
    lut = _nearest_lut(ts)[ts.pair_ctx.reshape(-1).astype(np.int64)]  # [512, 511] global symbol per (pair, level)
    flat = np.asarray(counts, dtype=np.int64).reshape(_PAIRS, _V)
    bits = float((flat * cost[lut]).sum())
    missing = global_values(ts)[lut] != (np.arange(_V) - TABLE_HALF_WIDTH)[None, :]
    return bits, int(flat[missing].sum())
