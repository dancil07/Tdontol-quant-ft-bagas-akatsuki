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


def quantise_linear(w_bits: np.ndarray, bits: int, group_size: int,
                    grid: tuple[float, ...] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantise one weight matrix (BF16 bits, [out, in]) to asymmetric codes per (row, group).

    Returns (u_codes uint8 [out, in], scale_bits uint16 [out, groups], u_zp uint8 [out, groups]). For each group
    the clip ratio of grid (default constants.FLOOR_CLIP_GRID) with the smallest squared error wins. All arithmetic is float32
    with the scale already rounded to BF16; the squared error per ratio is summed in float64.
    """
    grid = constants.FLOOR_CLIP_GRID if grid is None else grid
    out, n = w_bits.shape
    groups = n // group_size
    qmax = np.float32(2 ** bits - 1)
    w = _bf16_floats(np.ascontiguousarray(w_bits, dtype=np.uint16)).reshape(out, groups, group_size)
    wmin = np.minimum(w.min(axis=-1), np.float32(0))
    wmax = np.maximum(w.max(axis=-1), np.float32(0))

    best_err = np.full((out, groups), np.inf, dtype=np.float64)
    best_u = np.zeros((out, groups, group_size), dtype=np.uint8)
    best_scale = np.zeros((out, groups), dtype=np.uint16)
    best_zp = np.zeros((out, groups), dtype=np.uint8)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for ratio in grid:  # one ratio at a time: memory does not grow with the grid
            c = np.float32(ratio)
            lo, hi = c * wmin, c * wmax
            scale_bits = stio.to_bf16_bits((hi - lo) / qmax, "F32")
            scale = _bf16_floats(scale_bits)
            bad = ~(np.isfinite(scale) & (scale > 0))
            scale_bits = np.where(bad, _SCALE_FLOOR_BITS, scale_bits)
            scale = np.where(bad, _SCALE_FLOOR, scale)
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
        list(pool.map(lambda bits: quantise_linear(bits, spec.weight_bits, spec.group_size, full), batch))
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
                grid: tuple[float, ...] | None = None, timing: dict | None = None) -> dict:
    """Write the floor checkpoint to weights_tmp and return the output config (input config plus
    quantization_config). ms.config is not changed. grid is the clip grid (default the full one); when timing is a
    dict, timing["quantise"] receives the wall seconds spent quantising, summed over the linears."""
    files = tensor_files(ms)
    dtypes = {t.name: t.dtype for t in ms.tensors}
    pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    def quantised(lin):
        weight = stio.open_tensor(files[lin.name], lin.name)
        rows = max(1, constants.FLOOR_CHUNK_ELEMENTS // lin.in_features)
        spans = [(r, min(r + rows, lin.out_features)) for r in range(0, lin.out_features, rows)]

        def one(span):
            bits = stio.to_bf16_bits(np.asarray(weight[span[0]:span[1]]), dtypes[lin.name])
            return quantise_linear(bits, spec.weight_bits, spec.group_size, grid)

        started = _now()
        parts = list(pool.map(one, spans)) if pool else [one(s) for s in spans]
        if timing is not None:
            timing["quantise"] = timing.get("quantise", 0.0) + (_now() - started)
        return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))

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


def publish_floor(task, ms: ModelSpec, publisher) -> None:
    """Write the floor checkpoint into the scratch directory, check it, and publish it. Raises RuntimeError with
    the reason when the self-check fails. No torch."""
    task.scratch_dir.mkdir(parents=True, exist_ok=True)
    weights_tmp = task.scratch_dir / "floor-model.safetensors"
    weights_tmp.unlink(missing_ok=True)
    workers = usable_cpus()
    grid = choose_grid(ms, task.spec, workers)
    timing: dict = {}
    started = _now()
    config = write_floor(ms, task.spec, weights_tmp, workers, grid, timing)
    written = _now()
    reason = export.self_check(weights_tmp, ms, task.spec)
    checked = _now()
    if reason:
        raise RuntimeError(f"fixed floor failed its self-check: {reason}")
    publisher.publish_fixed(weights_tmp, config, None, "floor")
    published = _now()
    quantise = timing.get("quantise", 0.0)
    print(f"[worker] floor: quantise {quantise:.1f}s, write {written - started - quantise:.1f}s, "
          f"self-check {checked - written:.1f}s, publish {published - checked:.1f}s, "
          f"clip grid {len(grid)} of {len(constants.FLOOR_CLIP_GRID)} ratios", flush=True)
