"""Fixed-track group quantiser: a torch module that replaces nn.Linear and computes the arithmetic the evaluator
serves (codes, per-group scale and zero point, scale stored as BF16). Latent mode trains; frozen mode keeps integer
codes. No branch on a model name or type."""

from collections.abc import Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F

from src.core import constants


def round_ste(x: torch.Tensor) -> torch.Tensor:
    """Round to the nearest integer (ties to even); the gradient is the identity."""
    return x + (torch.round(x) - x).detach()


def bf16_ste(x: torch.Tensor) -> torch.Tensor:
    """x rounded to bfloat16 (returned in x's own dtype); the gradient is the identity."""
    return x + (x.to(torch.bfloat16).to(x.dtype) - x).detach()


def _check_groups(in_features: int, group_size: int) -> None:
    if group_size <= 0 or in_features % group_size:
        raise ValueError(f"in_features {in_features} is not divisible by group_size {group_size}")


@torch.no_grad()
def init_grid(weight: torch.Tensor, bits: int, group_size: int, symmetric: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Per (row, group) scale and zero point from the search over constants.FLOOR_CLIP_GRID, the same grid as
    floor.quantise_linear picks (float32 arithmetic, scale rounded to BF16, squared error summed in float64, a later
    ratio wins only when its error is strictly smaller, the first ratio always seeds); symmetric picks the same
    branch floor.quantise_linear does (fixed zero point z0 = 2**(bits-1), scale widened to cover both sides
    through it: scale = ratio * max(-wmin/z0, wmax/(qmax-z0))).

    Returns (scale float32 [out, groups], exactly representable in BF16; zero_point int64 [out, groups], the
    constant z0 in every entry when symmetric).
    """
    out, n = weight.shape
    _check_groups(n, group_size)
    groups = n // group_size
    qmax = float(2 ** bits - 1)
    z0 = float(2 ** (bits - 1))
    w = weight.detach().to(torch.float32).reshape(out, groups, group_size)
    wmin = torch.clamp(w.amin(dim=-1), max=0.0)
    wmax = torch.clamp(w.amax(dim=-1), min=0.0)

    best_err = torch.full((out, groups), float("inf"), dtype=torch.float64, device=w.device)
    best_scale = torch.zeros((out, groups), dtype=torch.float32, device=w.device)
    best_zp = torch.full((out, groups), z0, dtype=torch.int64, device=w.device) if symmetric \
        else torch.zeros((out, groups), dtype=torch.int64, device=w.device)
    for i, ratio in enumerate(constants.FLOOR_CLIP_GRID):
        if symmetric:
            scale_raw = ratio * torch.maximum(-wmin / z0, wmax / (qmax - z0))
        else:
            lo, hi = ratio * wmin, ratio * wmax
            scale_raw = (hi - lo) / qmax
        scale = scale_raw.to(torch.bfloat16).to(torch.float32)
        bad = ~(torch.isfinite(scale) & (scale > 0))
        scale = torch.where(bad, torch.full_like(scale, constants.SCALE_FLOOR), scale)
        if symmetric:
            u = torch.clamp(torch.round(w / scale[..., None]) + z0, 0.0, qmax)
            err = ((w - (u - z0) * scale[..., None]) ** 2).sum(dim=-1, dtype=torch.float64)
        else:
            lo = ratio * wmin
            zp = torch.clamp(torch.round(-lo / scale), 0.0, qmax)
            u = torch.clamp(torch.round(w / scale[..., None]) + zp[..., None], 0.0, qmax)
            err = ((w - (u - zp[..., None]) * scale[..., None]) ** 2).sum(dim=-1, dtype=torch.float64)
        err = torch.where(torch.isnan(err), torch.full_like(err, float("inf")), err)
        better = err < best_err
        if i == 0:
            better[:] = True
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, scale, best_scale)
        if not symmetric:
            best_zp = torch.where(better, zp.to(torch.int64), best_zp)
    return best_scale, best_zp


class QuantLinear(torch.nn.Module):
    """Group-quantised replacement for nn.Linear. Starts in latent mode (float32 latent weight, trainable scale,
    straight-through rounding). The zero point is trainable only for an asymmetric format; a symmetric format's is a
    buffer fixed at 2**(bits-1) in every mode (latent, frozen, after thaw), out of parameters()."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None, bits: int, group_size: int,
                 scale: torch.Tensor, zero_point: torch.Tensor, symmetric: bool = False):
        super().__init__()
        self.out_features, self.in_features = weight.shape
        _check_groups(self.in_features, group_size)
        self.bits = bits
        self.group_size = group_size
        self.symmetric = symmetric
        self.mode = "latent"
        self.qmax = float(2 ** bits - 1)
        self.latent = torch.nn.Parameter(weight.detach().to(torch.float32).clone())
        self.scale = torch.nn.Parameter(scale.detach().to(torch.float32).clone())
        if symmetric:
            # Fixed at 2**(bits-1), never searched or trained: a symmetric checkpoint has no tensor to carry a
            # different offset, so this must never be anything else (checkpoint.read_back_problem rejects it
            # otherwise). A plain buffer, not a Parameter, here and after thaw(): no optimiser can move it.
            self.register_buffer("zero_point", zero_point.detach().to(torch.float32).clone())
        else:
            self.zero_point = torch.nn.Parameter(zero_point.detach().to(torch.float32).clone())
        self.register_buffer("codes", None)
        self.on_weight_grad: Callable[[torch.Tensor], None] | None = None
        self.residual: torch.Tensor | None = None  # int16 [out, in] on the CPU, only after freeze(keep_residual=True)
        self.register_buffer("bias", None if bias is None else bias.detach().clone())

    def grid(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(BF16-rounded clamped scale, clamped integer zero point), both [out, groups]."""
        s = bf16_ste(torch.clamp(self.scale, min=constants.SCALE_FLOOR))
        z = torch.clamp(round_ste(self.zero_point.to(torch.float32)), 0.0, self.qmax)
        return s, z

    def _expand(self, t: torch.Tensor) -> torch.Tensor:
        return t.repeat_interleave(self.group_size, dim=1)

    def _latent_codes(self, s_g: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        return torch.clamp(round_ste(self.latent / s_g) + z_g, 0.0, self.qmax)

    def current_codes(self) -> torch.Tensor:
        if self.mode == "frozen":
            return self.codes
        with torch.no_grad():
            s, z = self.grid()
            return self._latent_codes(self._expand(s), self._expand(z)).to(torch.uint8)

    def quantised_weight(self) -> torch.Tensor:
        s, z = self.grid()
        s_g, z_g = self._expand(s), self._expand(z)
        u = self.codes.to(torch.float32) if self.mode == "frozen" else self._latent_codes(s_g, z_g)
        return bf16_ste((u - z_g) * s_g)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias.to(x.dtype)
        if self.mode == "frozen":
            return _FrozenLinear.apply(x, self.scale, self, bias)
        return F.linear(x, self.quantised_weight().to(x.dtype), bias)

    @torch.no_grad()
    def freeze(self, reference: torch.Tensor | None = None, keep_residual: bool = False) -> float:
        """Latent to frozen: uint8 codes and zero points become buffers, the latent weight is dropped, the scale
        stays a Parameter. Returns the fraction of codes that differ from clamp(round(reference / s) + z) on the final
        grid (0.0 when reference is None). With keep_residual the rounding residual of the latent weight is kept in
        `residual` (int16, CPU) as the seed of the code mover; otherwise `residual` is None."""
        if self.mode != "latent":
            raise RuntimeError("freeze() needs latent mode")
        s, z = self.grid()
        s_g, z_g = self._expand(s), self._expand(z)
        codes = self._latent_codes(s_g, z_g).to(torch.uint8)
        flips = 0.0
        if reference is not None:
            nearest = torch.clamp(torch.round(reference.to(torch.float32) / s_g) + z_g, 0.0, self.qmax).to(torch.uint8)
            flips = float((nearest != codes).float().mean())
        zero_point = z.to(torch.uint8)
        # local import: codemoves imports this module
        from src.fixed.codemoves import seed
        self.residual = seed(self.latent, s_g, z_g, codes).cpu() if keep_residual else None
        self.latent = None
        del self.zero_point
        self.register_buffer("zero_point", zero_point)
        self.codes = codes
        self.mode = "frozen"
        return flips

    @torch.no_grad()
    def thaw(self, weight: torch.Tensor) -> None:
        """Frozen to latent with latent = weight; scale and zero point are kept. The zero point becomes a trainable
        Parameter again only for an asymmetric format: a symmetric one stays a float32 buffer at its fixed
        2**(bits-1), out of parameters(), so no optimiser over this module can move it."""
        if self.mode != "frozen":
            raise RuntimeError("thaw() needs frozen mode")
        zero_point = self.zero_point.to(torch.float32)
        del self.zero_point
        if self.symmetric:
            self.register_buffer("zero_point", zero_point)
        else:
            self.zero_point = torch.nn.Parameter(zero_point)
        self.latent = torch.nn.Parameter(weight.detach().to(torch.float32).clone())
        self.codes = None  # the buffer slot stays registered and is empty
        self.residual = None
        self.mode = "latent"

    @torch.no_grad()
    def export(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(codes uint8 [out, in], BF16 bits of the scale uint16 [out, groups], zero points uint8 [out, groups])."""
        s, z = self.grid()
        scale_bits = s.to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
        return (self.current_codes().to(torch.uint8).cpu().numpy(), scale_bits.copy(), z.to(torch.uint8).cpu().numpy())


class _FrozenLinear(torch.autograd.Function):
    """F.linear on integer codes. The weight is rebuilt as a temporary in forward and again in backward, so only the
    input x is saved for backward; codes, zero points and bias are plain references on ctx."""

    @staticmethod
    def forward(ctx, x, scale, module, bias):
        ctx.save_for_backward(x)
        ctx.codes, ctx.zero_point, ctx.bias = module.codes, module.zero_point, bias
        ctx.group_size, ctx.hook = module.group_size, module.on_weight_grad
        ctx.scale = scale.detach()
        return F.linear(x, _frozen_weight(ctx, x.dtype), bias)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        grad_x = grad_scale = None
        if ctx.needs_input_grad[0]:
            grad_x = grad_out @ _frozen_weight(ctx, x.dtype)
        if ctx.needs_input_grad[1] or ctx.hook is not None:
            g = grad_out.reshape(-1, grad_out.shape[-1]).to(torch.float32)
            grad_w = g.T @ x.reshape(-1, x.shape[-1]).to(torch.float32)  # dL/dW float32 [out, in]
            if ctx.hook is not None:
                ctx.hook(grad_w)
            if ctx.needs_input_grad[1]:
                z_g = ctx.zero_point.to(torch.float32).repeat_interleave(ctx.group_size, dim=1)
                centred = (ctx.codes.to(torch.float32) - z_g) * grad_w
                grad_scale = centred.reshape(centred.shape[0], -1, ctx.group_size).sum(-1)
                grad_scale = grad_scale * (ctx.scale >= constants.SCALE_FLOOR)  # the clamp in grid() passes no gradient
        return grad_x, grad_scale, None, None


def _frozen_weight(ctx, dtype: torch.dtype) -> torch.Tensor:
    s = torch.clamp(ctx.scale, min=constants.SCALE_FLOOR).to(torch.bfloat16).to(torch.float32)
    s_g = s.repeat_interleave(ctx.group_size, dim=1)
    z_g = ctx.zero_point.to(torch.float32).repeat_interleave(ctx.group_size, dim=1)
    return ((ctx.codes.to(torch.float32) - z_g) * s_g).to(torch.bfloat16).to(dtype)


def frozen_from_floor(linear: torch.nn.Linear, bits: int, group_size: int, symmetric: bool = False) -> QuantLinear:
    """init_grid on the weight of an nn.Linear, then freeze."""
    scale, zp = init_grid(linear.weight, bits, group_size, symmetric)
    q = QuantLinear(linear.weight, linear.bias, bits, group_size, scale, zp, symmetric)
    q.freeze(None)
    return q


def trainable_scales(modules: Iterable[QuantLinear]) -> list[torch.nn.Parameter]:
    return [m.scale for m in modules]
