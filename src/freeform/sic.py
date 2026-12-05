"""Column-wise successive quantisation (GPTQ form) with row steps, column steps and per-column LMMSE gains.

Every function takes one matrix or a batch of same-shape matrices (the same leading dimension G on all arguments).
The column loop runs once for the whole batch.
"""
from dataclasses import dataclass

import torch

from src.core import constants

_INT32_LOW = -2147483648.0
_INT32_HIGH = 2147483520.0  # the largest float32 below 2**31, so the cast to int32 cannot overflow


@dataclass
class Quantised:
    levels: torch.Tensor        # int32 [..., R, C]
    row_scale: torch.Tensor     # float32 [..., R], positive, exactly representable in BF16
    col_scale: torch.Tensor     # float32 [..., C], positive, exactly representable in BF16
    residual: torch.Tensor | None = None  # float32 [..., R, C], in level units: working value before rounding minus level; only on request


def round_bf16(x: torch.Tensor) -> torch.Tensor:
    """Round float32 to the nearest BF16 value (ties to even) and keep float32."""
    return x.to(torch.bfloat16).to(torch.float32)


def _floored(x: torch.Tensor) -> torch.Tensor:
    return round_bf16(x).clamp(min=constants.SCALE_FLOOR)


def _levels(x: torch.Tensor) -> torch.Tensor:
    return torch.round(x).clamp(_INT32_LOW, _INT32_HIGH)


def _row_setup(row_step: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (row scale t, mask of rows without a finite step); such rows get t = 1."""
    bad = ~torch.isfinite(row_step)
    t = _floored(torch.where(bad, torch.ones_like(row_step), row_step))
    return torch.where(bad, torch.ones_like(t), t), bad


def _batched(*tensors):
    single = tensors[0].dim() == 2
    return single, [x.unsqueeze(0) if single else x for x in tensors]


@torch.no_grad()
def zsic(weight, u, dead, row_step, col_step, block: int = 128, keep_residual: bool = False) -> Quantised:
    single, (weight, u, dead, row_step, col_step) = _batched(weight, u, dead, row_step, col_step)
    row_step = row_step.float(); col_step = col_step.float()
    t, bad = _row_setup(row_step)
    w = weight.float().clone()
    w[bad] = 0
    g_n, rows, cols = w.shape
    levels = torch.zeros(g_n, rows, cols, dtype=torch.int32, device=w.device)
    col_scale = torch.ones(g_n, cols, dtype=torch.float32, device=w.device)
    residual = torch.zeros(g_n, rows, cols, dtype=torch.float32, device=w.device) if keep_residual else None
    lo, hi = constants.LMMSE_GAIN_RANGE
    t_col = t[:, :, None]
    for start in range(0, cols, block):
        end = min(start + block, cols)
        errs = w.new_zeros(g_n, rows, end - start)
        for j in range(start, end):
            wj = w[:, :, j]
            cs = col_step[:, j:j + 1]                                     # [G, 1]
            dj = dead[:, j:j + 1]
            scaled = wj / (t * cs)
            z = _levels(scaled)
            z = torch.where(dj, torch.zeros_like(z), z)
            if residual is not None:
                res = torch.where(dj | bad, torch.zeros_like(scaled), scaled - z)
                residual[:, :, j] = res
            zz = (z * z).sum(1, keepdim=True)
            gain = (z * (wj / t)).sum(1, keepdim=True) / (cs * zz)
            ok = (zz > 0) & torch.isfinite(gain) & (gain >= lo) & (gain <= hi)
            gain = torch.where(ok, gain, torch.ones_like(gain))
            sj = _floored(cs * gain)
            sj = torch.where(dj, _floored(cs), sj)
            ujj = u[:, j, j][:, None]
            err = (wj - t * sj * z) / ujj
            errs[:, :, j - start] = err
            levels[:, :, j] = z.to(torch.int32)
            col_scale[:, j] = sj[:, 0]
            if j + 1 < end:
                w[:, :, j + 1:end] -= err[:, :, None] * u[:, j, None, j + 1:end]
        if end < cols:
            w[:, :, end:] -= errs @ u[:, start:end, end:]
    out = Quantised(levels, t, col_scale, residual)
    return _unbatched(out) if single else out


def _unbatched(q: Quantised) -> Quantised:
    return Quantised(q.levels[0], q.row_scale[0], q.col_scale[0], None if q.residual is None else q.residual[0])


@torch.no_grad()
def round_only(weight, row_step, col_step, keep_residual: bool = False) -> Quantised:
    single, (weight, row_step, col_step) = _batched(weight, row_step, col_step)
    row_step = row_step.float(); col_step = col_step.float()
    t, bad = _row_setup(row_step)
    w = weight.float().clone()
    w[bad] = 0
    scaled = w / (t[:, :, None] * col_step[:, None, :])
    rounded = _levels(scaled)
    out = Quantised(rounded.to(torch.int32), t, _floored(col_step), scaled - rounded if keep_residual else None)
    return _unbatched(out) if single else out


def reconstruct(q: Quantised) -> torch.Tensor:
    """BF16 [..., R, C]: bf16((row_scale x col_scale) x levels), in this float32 order (same as the decoder)."""
    scale = q.row_scale[..., :, None] * q.col_scale[..., None, :]
    return (scale * q.levels.to(torch.float32)).to(torch.bfloat16)
