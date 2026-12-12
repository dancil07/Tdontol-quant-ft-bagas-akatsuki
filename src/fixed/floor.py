"""Fixed-track floor: numpy min-max quantiser with a per-group clip search, written as a pack-quantized checkpoint."""

import copy
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.core import constants, stio
from src.core.contract import QuantSpec
from src.core.cpu import usable_cpus
from src.core.modelspec import ModelSpec, tensor_files
from src.fixed import export

_SCALE_FLOOR = np.float32(constants.SCALE_FLOOR)  # fallback scale of a degenerate group, exact in BF16
_SCALE_FLOOR_BITS = np.uint16(_SCALE_FLOOR.view(np.uint32) >> np.uint32(16))


def _bf16_floats(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)


_now = time.perf_counter  # the timer of the probe and the timing line; tests replace it


def quantise_linear(w_bits: np.ndarray, bits: int, group_size: int, symmetric: bool = False,
                    grid: tuple[float, ...] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantise one weight matrix (BF16 bits, [out, in]) to codes per (row, group).

    Returns (u_codes uint8 [out, in], scale_bits uint16 [out, groups], u_zp uint8 [out, groups]). For each group
    the clip ratio of grid (default constants.FLOOR_CLIP_GRID) with the smallest squared error wins. All arithmetic is float32
    with the scale already rounded to BF16; the squared error per ratio is summed in float64.

    Asymmetric (symmetric=False): the zero point zp is free, chosen per group to centre the clipped range
    [c*wmin, c*wmax]; u_zp is that search result, written to the checkpoint.

    Symmetric (symmetric=True): the zero point is fixed at z0 = 2**(bits-1) for every (row, group), never
    searched and never written to the checkpoint (the validator's decode assumes it: w = (u - z0) * scale). The
    scale instead widens to cover both sides of the clipped range through the fixed point: scale = c *
    max(-wmin/z0, wmax/(qmax-z0)). u_zp is returned as the constant z0 so callers have one shape for both cases.
    """
    grid = constants.FLOOR_CLIP_GRID if grid is None else grid
    out, n = w_bits.shape
    groups = n // group_size
    qmax = np.float32(2 ** bits - 1)
    z0 = np.float32(2 ** (bits - 1))
    w = _bf16_floats(np.ascontiguousarray(w_bits, dtype=np.uint16)).reshape(out, groups, group_size)
    wmin = np.minimum(w.min(axis=-1), np.float32(0))
    wmax = np.maximum(w.max(axis=-1), np.float32(0))

    best_err = np.full((out, groups), np.inf, dtype=np.float64)
    best_u = np.zeros((out, groups, group_size), dtype=np.uint8)
    best_scale = np.zeros((out, groups), dtype=np.uint16)
    best_zp = np.full((out, groups), z0, dtype=np.uint8) if symmetric else np.zeros((out, groups), dtype=np.uint8)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for ratio in grid:  # one ratio at a time: memory does not grow with the grid
            c = np.float32(ratio)
            if symmetric:
                scale_raw = c * np.maximum(-wmin / z0, wmax / (qmax - z0))
            else:
                lo, hi = c * wmin, c * wmax
                scale_raw = (hi - lo) / qmax
            scale_bits = stio.to_bf16_bits(scale_raw, "F32")
            scale = _bf16_floats(scale_bits)
            bad = ~(np.isfinite(scale) & (scale > 0))
            scale_bits = np.where(bad, _SCALE_FLOOR_BITS, scale_bits)
            scale = np.where(bad, _SCALE_FLOOR, scale)
            if symmetric:
                zp = None  # fixed at z0; best_zp is seeded once and never revisited
                u = np.clip(np.rint(w / scale[..., None]) + z0, 0, qmax)
                err = ((w - (u - z0) * scale[..., None]) ** 2).sum(axis=-1, dtype=np.float64)
            else:
                lo = c * wmin
                zp = np.clip(np.rint(-lo / scale), 0, qmax)
                u = np.clip(np.rint(w / scale[..., None]) + zp[..., None], 0, qmax)
                err = ((w - (u - zp[..., None]) * scale[..., None]) ** 2).sum(axis=-1, dtype=np.float64)
            err = np.where(np.isnan(err), np.inf, err)
            better = err < best_err
            if ratio == grid[0]:
                better[:] = True  # the first ratio always seeds the result, even when its error is not finite
            best_err = np.where(better, err, best_err)
            best_u = np.where(better[..., None], u.astype(np.uint8), best_u)
            best_scale = np.where(better, scale_bits, best_scale)
            if not symmetric:
                best_zp = np.where(better, zp.astype(np.uint8), best_zp)
    return best_u.reshape(out, n), best_scale, best_zp


def choose_grid(ms: ModelSpec, spec: QuantSpec, workers: int) -> tuple[float, ...]:
    """Size the clip grid from a measured probe on the real worker pool: quantise min(workers, chunks available)
    chunks at once through a ThreadPoolExecutor(max_workers=workers) with the full grid (the chunks come from the first
    linears in order, of the size write_floor uses), take the wall clock of that batch as the throughput, and project
    the quantisation time of all linears from it. Threads do not scale linearly, so the pool is measured, not
    extrapolated. When the projection exceeds constants.FLOOR_QUANTISE_SECONDS keep
    k = max(1, floor(n * limit / projected)) ratios spread evenly over the same range, always including 1.0. No model
    name or size enters the rule."""
    full = constants.FLOOR_CLIP_GRID
    if not ms.linears:
        return full
    workers = max(1, workers)
    dtypes = {t.name: t.dtype for t in ms.tensors}
    files = tensor_files(ms)
    batch: list[np.ndarray] = []
    for lin in ms.linears:
        if len(batch) >= workers:
            break
        weight = stio.open_tensor(files[lin.name], lin.name)
        rows = max(1, constants.FLOOR_CHUNK_ELEMENTS // lin.in_features)
        for r in range(0, lin.out_features, rows):
            if len(batch) >= workers:
                break
            batch.append(stio.to_bf16_bits(np.asarray(weight[r:min(r + rows, lin.out_features)]), dtypes[lin.name]))
    elements = sum(b.size for b in batch)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        start = _now()
        list(pool.map(lambda bits: quantise_linear(bits, spec.weight_bits, spec.group_size, spec.symmetric, full), batch))
        seconds = max(_now() - start, 1e-9)
    total = sum(x.out_features * x.in_features for x in ms.linears)
    projected = total / (elements / seconds)
    if projected <= constants.FLOOR_QUANTISE_SECONDS:
        return full
    k = max(1, math.floor(len(full) * constants.FLOOR_QUANTISE_SECONDS / projected))
    if k >= len(full):
        return full
    lowest = full[-1]
    return tuple(round(1.0 - (1.0 - lowest) * i / (k - 1), 4) for i in range(k)) if k > 1 else (1.0,)


def write_floor(ms: ModelSpec, spec: QuantSpec, weights_tmp: Path, workers: int,
                grid: tuple[float, ...] | None = None, timing: dict | None = None,
                captured: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None) -> dict:
    """Write the floor checkpoint to weights_tmp and return the output config (input config plus
    quantization_config). ms.config is not changed. grid is the clip grid (default the full one); when timing is a
    dict, timing["quantise"] receives the wall seconds spent quantising, summed over the linears. When captured is
    a dict, captured[lin.name] receives the (u_codes, scale_bits, u_zp) quantise_linear produced for that linear,
    for a caller that wants to check the written file against it (publish_floor's decode guard) without
    re-quantising."""
    files = tensor_files(ms)
    dtypes = {t.name: t.dtype for t in ms.tensors}
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    def quantised(lin):
        weight = stio.open_tensor(files[lin.name], lin.name)
        rows = max(1, constants.FLOOR_CHUNK_ELEMENTS // lin.in_features)
        spans = [(r, min(r + rows, lin.out_features)) for r in range(0, lin.out_features, rows)]

        def one(span):
            bits = stio.to_bf16_bits(np.asarray(weight[span[0]:span[1]]), dtypes[lin.name])
            return quantise_linear(bits, spec.weight_bits, spec.group_size, spec.symmetric, grid)

        started = _now()
        parts = list(pool.map(one, spans)) if pool else [one(s) for s in spans]
        if timing is not None:
            timing["quantise"] = timing.get("quantise", 0.0) + (_now() - started)
        result = tuple(np.concatenate([p[i] for p in parts]) for i in range(3))
        if captured is not None:
            captured[lin.name] = result
        return result

    def others(t):
        return stio.to_bf16_bits(np.asarray(stio.open_tensor(files[t.name], t.name)), t.dtype)

    try:
        export.write_fixed_checkpoint(weights_tmp, ms, spec, quantised, others)
    finally:
        if pool:
            pool.shutdown()
    config = copy.deepcopy(ms.config)
    config["quantization_config"] = export.quantization_config(spec)
    return config


def layout_values(words: np.ndarray, bits: int, n: int, rows_per_chunk: int = 256) -> np.ndarray:
    """uint8 [rows, n]: the values a dense pack-quantized tensor holds, read as the validator's layout states it
    (validator/evaluation/quant_structure.py, packed_layout): value i is stream bits [i*bits, (i+1)*bits), stream
    bit k is bit k % 32 of word k // 32, least significant first, and the words are int32 two's complement.

    Written from that rule alone, never with export.unpack_codes: a packer and an unpacker that are wrong in the
    same way pass a round trip together, not this. A value may straddle two words, so each one is cut out of the
    64-bit window of its first word and the next. Rows are read in chunks to keep the window arrays small."""
    words = np.asarray(words)
    rows = words.shape[0]
    start = np.arange(n, dtype=np.int64) * bits
    first, shift = start // 32, (start % 32).astype(np.uint64)
    mask = np.uint64((1 << bits) - 1)
    values = np.empty((rows, n), dtype=np.uint8)
    for r0 in range(0, rows, rows_per_chunk):
        w = words[r0:r0 + rows_per_chunk].astype(np.int64) & 0xFFFFFFFF  # each word's 32 bits as an unsigned value
        w = np.concatenate([w, np.zeros((w.shape[0], 1), dtype=np.int64)], axis=1).astype(np.uint64)
        window = w[:, first] | (w[:, first + 1] << np.uint64(32))
        values[r0:r0 + rows_per_chunk] = ((window >> shift) & mask).astype(np.uint8)
    return values


def decode_mismatch(path: Path, ms: ModelSpec, spec: QuantSpec,
                    quantised: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]) -> str | None:
    """None when every linear's codes, decoded from the written file exactly as the validator's evaluator would
    (layout_values, this module's own reader of the validator's packed layout; fixed offset 2**(bits-1) when
    spec.symmetric, never reading a weight_zero_point tensor; the written weight_zero_point, packed along dim 0,
    otherwise), reproduce the weight quantise_linear itself intended for that linear; otherwise the first mismatch,
    as a string. Never raises; the caller decides whether that is fatal.

    export.self_check only checks tensor names, dtypes, shapes and that the scale is positive and finite: it
    passed a symmetric checkpoint whose codes were built with a free (asymmetric) zero point never written to
    the file, because every one of those checks still held. This is the guard that actually decodes.
    """
    bits = spec.weight_bits
    z0 = np.float32(2 ** (bits - 1))
    try:
        for lin in ms.linears:
            if lin.name not in quantised:
                continue
            prefix = lin.name[: -len(".weight")]
            u, scale_bits, zp = quantised[lin.name]
            groups = lin.in_features // spec.group_size
            words = np.asarray(stio.open_tensor(path, f"{prefix}.weight_packed"))
            u_file = layout_values(words, bits, lin.in_features)
            scale_file = np.asarray(stio.open_tensor(path, f"{prefix}.weight_scale"))
            if spec.symmetric:
                z_file = z0  # the validator's decode never reads a tensor for a symmetric format
            else:
                zwords = np.asarray(stio.open_tensor(path, f"{prefix}.weight_zero_point"))
                z_file = layout_values(zwords.T, bits, lin.out_features).T.astype(np.float32)[..., None]
            scale_f = _bf16_floats(scale_file)[..., None]
            w_decoded = (u_file.reshape(lin.out_features, groups, spec.group_size).astype(np.float32) - z_file) * scale_f
            # z_own is whatever quantised actually carries (not re-pinned to z0 here): a symmetric zp that drifted
            # away from z0 upstream must show up as a mismatch against z_file's fixed offset, not be hidden by
            # assuming the correct answer on both sides.
            z_own = zp.astype(np.float32)[..., None]
            w_intended = (u.reshape(lin.out_features, groups, spec.group_size).astype(np.float32) - z_own) \
                * _bf16_floats(scale_bits)[..., None]
            if not np.array_equal(u_file, u):
                return f"{prefix}: packed codes decoded from the file differ from the quantiser's own codes"
            if not np.array_equal(w_decoded, w_intended):
                return f"{prefix}: the validator's decode of the written file differs from the weight the quantiser intended"
        return None
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def publish_floor(task, ms: ModelSpec, publisher) -> None:
    """Write the floor checkpoint into the scratch directory, check it, and publish it. Raises RuntimeError with
    the reason when the self-check or the decode guard fails (the floor is not published: export.self_check
    alone cannot see a wrong zero-point offset, see decode_mismatch). No torch."""
    task.scratch_dir.mkdir(parents=True, exist_ok=True)
    weights_tmp = task.scratch_dir / "floor-model.safetensors"
    weights_tmp.unlink(missing_ok=True)
    workers = usable_cpus()
    grid = choose_grid(ms, task.spec, workers)
    timing: dict = {}
    captured: dict = {}
    started = _now()
    config = write_floor(ms, task.spec, weights_tmp, workers, grid, timing, captured)
    written = _now()
    reason = export.self_check(weights_tmp, ms, task.spec) or decode_mismatch(weights_tmp, ms, task.spec, captured)
    checked = _now()
    if reason:
        raise RuntimeError(f"fixed floor failed its self-check: {reason}")
    publisher.publish_fixed(weights_tmp, config, None, "floor")
    published = _now()
    quantise = timing.get("quantise", 0.0)
    print(f"[worker] floor: quantise {quantise:.1f}s, write {written - started - quantise:.1f}s, "
          f"self-check {checked - written:.1f}s, publish {published - checked:.1f}s, "
          f"clip grid {len(grid)} of {len(constants.FLOOR_CLIP_GRID)} ratios", flush=True)
