"""A linear layer whose weights are latent floats on a fixed row x column grid.

The forward pass rounds the latent to an integer level (straight-through), multiplies by the grid and rounds to BF16
(straight-through), so the weight the block sees is the weight the decoder rebuilds from the levels."""
import torch

from src.core import ablate, constants
from src.freeform import sic


def _ste(rounded: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """The value `rounded` in the forward pass, the gradient of `value` in the backward pass."""
    return rounded.detach() + (value - value.detach())      # exactly `rounded` in the forward pass


class GridLinear(torch.nn.Module):
    def __init__(self, q: sic.Quantised, bias: torch.Tensor | None):
        super().__init__()
        if q.residual is None:
            raise ValueError("GridLinear needs the rounding residual (quantise with keep_residual=True)")
        self.register_buffer("row_scale", q.row_scale.detach().clone().float())
        self.register_buffer("col_scale", q.col_scale.detach().clone().float())
        self.register_buffer("grid", self.row_scale[:, None] * self.col_scale[None, :])
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        limit = constants.FF_GRID_RESIDUAL_LIMIT
        start = q.levels.detach().to(torch.float32) + q.residual.detach().float().clamp(-limit, limit)
        self.latent = torch.nn.Parameter(self.grid * start)

    def _rounded(self) -> torch.Tensor:
        return torch.round(self.latent / self.grid).clamp(sic._INT32_LOW, sic._INT32_HIGH)

    def levels(self) -> torch.Tensor:
        return self._rounded().detach().to(torch.int32)

    def weight(self) -> torch.Tensor:
        """float32 holding the BF16 weight: (row_scale x col_scale) x level, rounded to BF16, gradients straight through."""
        if ablate.off("grid_one_div"):
            level = _ste(self._rounded(), self.latent / self.grid)      # the two divisions of the earlier code
        else:
            ratio = self.latent / self.grid                             # one division, for the rounding and the STE
            level = _ste(torch.round(ratio).clamp(sic._INT32_LOW, sic._INT32_HIGH), ratio)
        w = self.grid * level
        return _ste(sic.round_bf16(w), w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return torch.nn.functional.linear(x, self.weight().to(x.dtype), bias)

    def quantised(self) -> sic.Quantised:
        return sic.Quantised(self.levels(), self.row_scale.clone(), self.col_scale.clone())
