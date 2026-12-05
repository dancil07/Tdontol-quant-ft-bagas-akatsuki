"""Code moves of the end-to-end stage: the sign of the weight gradient is summed into an int16 accumulator per code;
every few steps the codes with the largest accumulators move one level, under a per-V-step cap and a total budget.
No branch on a model name or type."""

import math

import torch

from src.core import constants
from src.fixed.quantizer import QuantLinear

_ACC_MAX = 32767
_CHUNK_ELEMENTS = 1 << 24  # elements per temporary in accumulate()


def units_per_step(projected_steps: int) -> int:
    return max(1, round(constants.CODEMOVE_MOVE * constants.CODEMOVE_UNITS / projected_steps))


def cap_per_vstep(projected_steps: int) -> float:
    lo, hi = constants.CODEMOVE_WINDOW
    v_steps = (hi - lo) * projected_steps / constants.CODEMOVE_EVERY
    return constants.CODEMOVE_BUDGET / v_steps


def wanted(n_codes: int, largest_linear: int, free_bytes: int | None) -> bool:
    """Whether the accumulators (2 bytes a code) and the float32 gradient of the largest linear fit the memory."""
    if free_bytes is None:
        return True
    return bool(2 * n_codes + 8 * largest_linear <= constants.CODEMOVE_MEMORY_FRACTION * free_bytes)


def seed(latent: torch.Tensor, scale_g: torch.Tensor, zero_g: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """The rounding residual of the latent weight in accumulator units (int16); scale_g and zero_g are per element."""
    residual = torch.clamp(latent / scale_g + zero_g - codes.to(latent.dtype), -0.5, 0.5)
    return torch.round(residual * constants.CODEMOVE_UNITS).to(torch.int16)


class CodeMover:
    def __init__(self, quant: dict[str, QuantLinear], seeds: dict[str, torch.Tensor] | None, projected_steps: int):
        self.quant = quant
        self.k = units_per_step(projected_steps)
        self.cap = cap_per_vstep(projected_steps)
        self.acc: dict[str, torch.Tensor] = {}
        for name, q in quant.items():
            if seeds is not None and name in seeds:
                self.acc[name] = seeds[name].to(device=q.codes.device, dtype=torch.int16).clone()
            else:
                self.acc[name] = torch.zeros(q.codes.shape, dtype=torch.int16, device=q.codes.device)
        self.moved = 0
        self.v_steps = 0
        self.cap_hits = 0
        self.total_codes = sum(q.codes.numel() for q in quant.values())
        self._counter = 0

    def attach(self) -> None:
        for name, q in self.quant.items():
            q.on_weight_grad = lambda grad, n=name: self.accumulate(n, grad)

    def detach(self) -> None:
        for q in self.quant.values():
            q.on_weight_grad = None

    @torch.no_grad()
    def accumulate(self, name: str, grad: torch.Tensor) -> None:
        acc = self.acc[name]
        rows = max(1, _CHUNK_ELEMENTS // max(acc.shape[1], 1))
        for i in range(0, acc.shape[0], rows):
            step = torch.sign(grad[i:i + rows]).to(torch.int32) * self.k
            acc[i:i + rows] = torch.clamp(acc[i:i + rows].to(torch.int32) - step, -_ACC_MAX, _ACC_MAX).to(torch.int16)

    @torch.no_grad()
    def v_step(self) -> int:
        self.v_steps += 1
        threshold = round(constants.CODEMOVE_THRESHOLD * constants.CODEMOVE_UNITS)
        total_budget = math.floor(constants.CODEMOVE_BUDGET * self.total_codes)
        moved_now = 0
        for name, q in self.quant.items():
            remaining = total_budget - self.moved
            if remaining <= 0:
                break
            acc = self.acc[name]
            codes = q.codes
            direction = torch.sign(acc)
            room = torch.where(direction > 0, codes.to(torch.int16) < int(q.qmax), codes > 0)
            candidate = (acc.abs() >= threshold) & room
            idx = candidate.flatten().nonzero().squeeze(-1)
            if idx.numel() == 0:
                continue
            limit = min(max(1, math.floor(self.cap * codes.numel())), remaining)
            if idx.numel() > limit:
                size = acc.flatten()[idx].abs().to(torch.int32)
                idx = idx[torch.topk(size, limit).indices]
                self.cap_hits += 1
            sgn = direction.flatten()[idx]
            flat_codes, flat_acc = codes.view(-1), acc.view(-1)
            flat_codes[idx] = (flat_codes[idx].to(torch.int16) + sgn).to(torch.uint8)
            flat_acc[idx] = flat_acc[idx] - sgn * constants.CODEMOVE_UNITS
            self.moved += int(idx.numel())
            moved_now += int(idx.numel())
        return moved_now

    def after_step(self, step: int, progress: float) -> int | None:
        lo, hi = constants.CODEMOVE_WINDOW
        if not (lo <= progress < hi):
            return None
        self._counter += 1
        if self._counter < constants.CODEMOVE_EVERY:
            return None
        self._counter = 0
        return self.v_step()

    def codes(self) -> dict[str, torch.Tensor]:
        return {name: q.codes.clone() for name, q in self.quant.items()}

    @torch.no_grad()
    def load_codes(self, codes: dict[str, torch.Tensor]) -> None:
        for name, q in self.quant.items():
            q.codes.copy_(codes[name])
