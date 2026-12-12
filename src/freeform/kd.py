"""Scale distillation: with the integer levels frozen, the row and column scales are trained against the teacher and
stored in float32.

Every coded matrix becomes a module that holds its levels and trains two log multipliers (one per row, one per
column) on top of the scales it was quantised with. The decoder rebuilds bf16((row x col) x level) in float32 order,
and so does the module, so the student after the round equals the decoder's reconstruction of the stored scales.
Nothing here reads the wall clock for a decision: the step time comes from the Clock that is passed in.

Latent distillation (`run_kd(..., train_levels=True)`) turns it around: the scales stay frozen and the levels of the
block linears are trained, as latents in level units on the frozen grid (`LatentLinear`). The candidate keeps the
default scale dtype, like a gptq or block-AP candidate."""
from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.core import chunked, constants, data, devices, resources
from src.core.governor import Checkpointed, Governor
from src.core.loss import example_losses, priced, ratio
from src.core.model import block_modules, set_module
from src.core.prepare import scoring_token_budget
from src.core.teacher import _MIN_LOG_REST, _MIN_REST_MASS, kd_loss
from src.freeform import measure
from src.freeform.batches import token_batches
from src.freeform.latentkd import unmarked
from src.freeform.sic import Quantised

_IGNORE = -100
_TIMING_STEPS = 3
_MOVED_STEPS = (5, 10, 25, 50, 100)      # steps of a latent round's `lkd moved` line, besides every snapshot
_ADAM_STEPS = (25, 100)                  # steps of its `lkd adam` line, besides every snapshot


def _now() -> float:
    """Wall seconds for the diagnostic lines only, never a decision; NaN when the timer cannot be read."""
    try:
        return time.monotonic()
    except Exception:       # noqa: BLE001  a diagnostic never stops the round
        return math.nan


def diag(log, what: str, make: Callable[[], str | None]) -> None:
    """One diagnostic line of a latent round, never a decision: `make()` builds it (None: no line). When that raises,
    `qc.e2e: lkd diag skipped: <what>: <type>` is printed instead and the round goes on. Neither line carries a
    run-legality marker."""
    try:
        line = make()
    except Exception as e:  # noqa: BLE001  a diagnostic never stops the round
        line = f"qc.e2e: lkd diag skipped: {what}: {type(e).__name__}"
    if line is not None:
        log(unmarked(line))


def _proc_bytes(path: str, key: str) -> int | None:
    """The `key:` line of a /proc file, in kB, as bytes; None when it cannot be read."""
    try:
        with open(path) as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except Exception:       # noqa: BLE001
        return None
    return None


def _cgroup_value(path: str) -> int | str | None:
    """A cgroup memory file: its byte count, the word `max` (no limit), or None when it cannot be read."""
    try:
        with open(path) as f:
            word = f.read().split()[0]
        return "max" if word == "max" else int(word)
    except Exception:       # noqa: BLE001
        return None


def _gib(n: int | str | None) -> str:
    if n is None:
        return "n/a"
    if n == "max" or n >= 2 ** 62:         # no limit: cgroup v2 writes `max`, v1 a page-rounded 2^63
        return "max"
    return f"{n / 2 ** 30:.2f}"


def memory_line() -> str:
    """`rss aG peak bG avail cG cgroup d/eG cuda f/gG` for the diagnostic lines of a latent round: this process's
    resident and peak memory (/proc/self/status), the host's available memory (/proc/meminfo), the memory cgroup's use
    and limit (cgroup v2, else v1) and torch's allocated and reserved CUDA memory. What cannot be read is `n/a`. Never
    raises."""
    try:
        def gib(n) -> str:
            text = _gib(n)
            return text if text == "n/a" else text + "G"
        status = "/proc/self/status"
        used = _cgroup_value("/sys/fs/cgroup/memory.current")
        limit = _cgroup_value("/sys/fs/cgroup/memory.max")
        if used is None:
            used = _cgroup_value("/sys/fs/cgroup/memory/memory.usage_in_bytes")
            limit = _cgroup_value("/sys/fs/cgroup/memory/memory.limit_in_bytes")
        cgroup = "n/a" if used is None else f"{_gib(used)}/{_gib(limit)}G"
        cuda = "n/a"
        try:
            if torch.cuda.is_available():
                cuda = f"{_gib(torch.cuda.memory_allocated())}/{_gib(torch.cuda.memory_reserved())}G"
        except Exception:   # noqa: BLE001
            cuda = "n/a"
        return (f"rss {gib(_proc_bytes(status, 'VmRSS'))} peak {gib(_proc_bytes(status, 'VmHWM'))} "
                f"avail {gib(_proc_bytes('/proc/meminfo', 'MemAvailable'))} cgroup {cgroup} cuda {cuda}")
    except Exception:       # noqa: BLE001  never raises
        return "rss n/a peak n/a avail n/a cgroup n/a cuda n/a"


def _adam_line(optimiser: torch.optim.Optimizer, at: int) -> str:
    """`qc.e2e: lkd adam at step N: mean|u| A share>0.3 B share>0.6 C` over every latent, u = m_hat / (sqrt(v_hat) + eps)
    (the step of Adam in units of its rate), one module at a time, without a graph; raises when no latent has a state."""
    total, over3, over6, count = 0.0, 0, 0, 0
    with torch.no_grad():
        for group in optimiser.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                s = optimiser.state.get(p)
                if not s:
                    continue
                t = float(s["step"])
                u = s["exp_avg_sq"].sqrt()
                u.div_(math.sqrt(1.0 - beta2 ** t)).add_(group["eps"])
                torch.div(s["exp_avg"], u, out=u)
                u.div_(1.0 - beta1 ** t).abs_()
                total += float(u.sum(dtype=torch.float64))
                over3 += int((u > 0.3).sum())
                over6 += int((u > 0.6).sum())
                count += u.numel()
                del u
    if count == 0:
        raise ValueError("no latent has an Adam state")
    return (f"qc.e2e: lkd adam at step {at}: mean|u| {total / count:.4f} share>0.3 {over3 / count:.4f} "
            f"share>0.6 {over6 / count:.4f}")


def compact_levels(levels: torch.Tensor, copy: bool = True) -> torch.Tensor:
    """int16 when every level fits (half the memory of int32), else int32. With `copy` the result never shares memory
    with the input; without it a tensor that is compact already is returned as it is."""
    fits = int(levels.min()) >= -32768 and int(levels.max()) <= 32767
    return levels.to(torch.int16 if fits else torch.int32, copy=copy)


def _weight32(levels, row0, col0, log_row, log_col) -> torch.Tensor:
    """float32 (row x col) x level, in the order of the decoder, before the bf16 rounding."""
    scale = (row0 * torch.exp(log_row))[:, None] * (col0 * torch.exp(log_col))[None, :]
    return scale * levels.to(torch.float32)


class _ScaledLinearFn(torch.autograd.Function):
    """F.linear on frozen levels. Only the input is saved: the weight is rebuilt in backward, where the weight
    gradient G is formed in float32 and reduced at once to d log_row_i = sum_j G_ij W_ij and d log_col_j =
    sum_i G_ij W_ij (W the float32 weight before the bf16 rounding, which passes as the identity)."""

    @staticmethod
    def forward(ctx, x, log_row, log_col, module, bias):
        ctx.save_for_backward(x)
        ctx.levels, ctx.row0, ctx.col0 = module.levels, module.row_scale, module.col_scale
        ctx.log_row, ctx.log_col = log_row.detach(), log_col.detach()
        weight = _weight32(ctx.levels, ctx.row0, ctx.col0, ctx.log_row, ctx.log_col)
        bias = None if bias is None else bias.to(x.dtype)
        return F.linear(x, weight.to(x.dtype), bias)       # bf16 input: exactly the decoder's bf16 weight

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        weight = _weight32(ctx.levels, ctx.row0, ctx.col0, ctx.log_row, ctx.log_col)
        grad_x = grad_row = grad_col = None
        if ctx.needs_input_grad[0]:
            grad_x = grad_out @ weight.to(x.dtype)
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            g = grad_out.reshape(-1, grad_out.shape[-1]).to(torch.float32)
            grad_w = g.T @ x.reshape(-1, x.shape[-1]).to(torch.float32)      # dL/dW, float32 [out, in]
            weighted = grad_w * weight
            if ctx.needs_input_grad[1]:
                grad_row = weighted.sum(1)
            if ctx.needs_input_grad[2]:
                grad_col = weighted.sum(0)
        return grad_x, grad_row, grad_col, None, None


class _Scaled(torch.nn.Module):
    """Frozen levels with the scales they were quantised with, and trainable log multipliers on both."""

    def __init__(self, q: Quantised):
        super().__init__()
        self.register_buffer("levels", compact_levels(q.levels.detach(), copy=False))
        self.register_buffer("row_scale", q.row_scale.detach().to(torch.float32).clone())
        self.register_buffer("col_scale", q.col_scale.detach().to(torch.float32).clone())
        self.log_row = torch.nn.Parameter(torch.zeros_like(self.row_scale))
        self.log_col = torch.nn.Parameter(torch.zeros_like(self.col_scale))

    def scales(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(row scale x exp(log_row), column scale x exp(log_col)), float32."""
        return self.row_scale * torch.exp(self.log_row), self.col_scale * torch.exp(self.log_col)

    def weight(self) -> torch.Tensor:
        """bf16((row x col) x level), in the float32 order of the decoder."""
        return _weight32(self.levels, self.row_scale, self.col_scale, self.log_row, self.log_col).to(torch.bfloat16)

    def quantised(self) -> Quantised:
        """The same levels with the current scales."""
        rs, cs = self.scales()
        return Quantised(self.levels.to(torch.int32), rs.detach().clone(), cs.detach().clone())


class ScaledLinear(_Scaled):
    def __init__(self, q: Quantised, bias: torch.Tensor | None):
        super().__init__(q)
        self.register_buffer("bias", None if bias is None else bias.detach().clone())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _ScaledLinearFn.apply(x, self.log_row, self.log_col, self, self.bias)


class ScaledEmbedding(_Scaled):
    """The input embedding: only the rows that are looked up are rebuilt (plain autograd, a few rows)."""

    def __init__(self, q: Quantised, dtype: torch.dtype):
        super().__init__(q)
        self.dtype = dtype

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        rows = (self.row_scale[ids] * torch.exp(self.log_row[ids]))[..., None]
        cols = (self.col_scale * torch.exp(self.log_col))
        return ((rows * cols) * self.levels[ids].to(torch.float32)).to(self.dtype)


def latent_lr(steps: int, walk: float | None = None) -> float:
    """Peak rate of a latent round of `steps` planned steps: walk / sqrt(0.375 x steps), kept in [LKD_LR_MIN,
    LKD_LR_MAX]; `walk` is LKD_WALK unless given. 0.375 is the mean square of the round's schedule 1/2 (1 + cos(pi t))
    over t in [0, 1], so gradient noise walks a latent about walk levels whatever the step count."""
    walk = constants.LKD_WALK if walk is None else walk
    return min(max(walk / math.sqrt(0.375 * max(int(steps), 1)), constants.LKD_LR_MIN), constants.LKD_LR_MAX)


def _round_levels(latent: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """round(latent) inside [lo, hi], float32, a zero level always +0 (the decoder's levels are integers)."""
    levels = torch.round(latent).clamp_(lo, hi)
    return levels.masked_fill_(levels == 0, 0.0)


class _LatentLinearFn(torch.autograd.Function):
    """F.linear on the bf16 weight (row x col) x round(latent), built without a graph. Only the input is saved: the
    weight is rebuilt in backward, where d latent = (G^T x) x grid is formed in float32 (the rounding passes as the
    identity) and d x = G W."""

    @staticmethod
    def forward(ctx, x, latent, module, bias):
        ctx.save_for_backward(x)
        ctx.module, ctx.latent = module, latent.detach()
        weight = (module.grid() * _round_levels(ctx.latent, module.lo, module.hi)).to(torch.bfloat16)
        bias = None if bias is None else bias.to(x.dtype)
        return F.linear(x, weight.to(x.dtype), bias)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        module = ctx.module
        grid = module.grid()
        grad_x = grad_latent = None
        if ctx.needs_input_grad[0]:
            weight = (grid * _round_levels(ctx.latent, module.lo, module.hi)).to(torch.bfloat16)
            grad_x = grad_out @ weight.to(x.dtype)
        if ctx.needs_input_grad[1]:
            g = grad_out.reshape(-1, grad_out.shape[-1]).to(torch.float32)
            grad_latent = (g.T @ x.reshape(-1, x.shape[-1]).to(torch.float32)) * grid      # dL/dW x grid, [out, in]
        return grad_x, grad_latent, None, None


class LatentLinear(torch.nn.Module):
    """A block linear whose levels are trained as a latent in level units on the frozen grid it was quantised with: the
    weight is bf16((row x col) x round(latent)) in the decoder's float32 order, round(latent) inside the range of the
    starting levels. The latent starts at level + LKD_START_RESIDUAL x the rounding residual (within
    FF_GRID_RESIDUAL_LIMIT; 0.0: exactly the level), so the starting weight is the quantised one. The scales are frozen
    buffers; the latent is the only parameter."""

    def __init__(self, q: Quantised, bias: torch.Tensor | None):
        super().__init__()
        levels = q.levels.detach()
        self.lo, self.hi = float(levels.min()), float(levels.max())
        self.register_buffer("row_scale", q.row_scale.detach().to(torch.float32).clone())
        self.register_buffer("col_scale", q.col_scale.detach().to(torch.float32).clone())
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        latent = levels.to(torch.float32)
        if q.residual is not None and constants.LKD_START_RESIDUAL != 0.0:
            limit = constants.FF_GRID_RESIDUAL_LIMIT
            residual = q.residual.detach().to(torch.float32)
            latent = latent + constants.LKD_START_RESIDUAL * residual.clamp(-limit, limit)
        self.latent = torch.nn.Parameter(latent)

    def grid(self) -> torch.Tensor:
        """The step of every weight, row x col, float32."""
        return self.row_scale[:, None] * self.col_scale[None, :]

    def levels(self) -> torch.Tensor:
        return _round_levels(self.latent.detach(), self.lo, self.hi)

    def weight(self) -> torch.Tensor:
        """bf16((row x col) x level), in the float32 order of the decoder."""
        return (self.grid() * self.levels()).to(torch.bfloat16)

    def quantised(self) -> Quantised:
        """The current levels with the frozen scales."""
        return Quantised(self.levels().to(torch.int32), self.row_scale.clone(), self.col_scale.clone())

    def clamp_(self) -> None:
        """Keep the latent where it rounds inside the starting range (after an optimiser step)."""
        limit = constants.FF_GRID_RESIDUAL_LIMIT
        with torch.no_grad():
            self.latent.clamp_(self.lo - limit, self.hi + limit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _LatentLinearFn.apply(x, self.latent, self, self.bias)


def kept_state(prices: Sequence[tuple[int, float]], edge: float) -> int:
    """The step whose state a latent round keeps, from its snapshots (step, priced ratio) in step order, the last one
    being the final state: the final state, unless an earlier snapshot is lower by more than `edge` (then the lowest
    earlier one, the earliest on a tie). A final state whose price is not finite loses to any finite earlier one."""
    last_step, last_price = prices[-1]
    earlier = [(p, s) for s, p in prices[:-1] if math.isfinite(p)]
    if not earlier:
        return last_step
    low_price, low_step = min(earlier)
    if not math.isfinite(last_price) or last_price - low_price > edge:
        return low_step
    return last_step


class LatentAborted(Exception):
    """A latent round ran out of memory at one row a part with every layer checkpointed."""


@dataclass
class _Latent:
    """What a latent round adds to a distillation round: its modules, the epoch cap, the walk of the step law, a fixed
    step count (None: planned from the clock), the callback that hears each plan (peak rate, steps), the train rows
    the round teaches from (None: the prepared rows) and the count of the levels that left their start (percent)."""
    modules: dict[str, LatentLinear]
    max_epochs: int
    walk: float | None
    steps: int | None
    on_plan: Callable[[float, int], None] | None
    train: list | None = None
    moved: Callable[[], float] | None = None


@dataclass
class KdResult:
    summary: measure.Summary
    steps: int
    skipped: int
    price_before: float
    price_after: float
    kept_step: int
    seconds: float
    r_before: float = math.nan          # ratio r of the state before the first step
    r_after: float = math.nan           # ratio r of the kept state
    moved: float = math.nan             # latent rounds: percent of the block-linear levels that left their start
    kl: list[float] = field(default_factory=list)      # the loss of every step
    capped: bool = False                # the epoch cap set the step count and the round ran it to the end


def _name_of(model, module) -> str:
    for name, m in model.named_modules():
        if m is module:
            return name
    raise ValueError("the module is not part of the model")


def _labelled_rows(train) -> list[int]:
    return [i for i, ex in enumerate(train) if any(ex.labels[t] != _IGNORE for t in range(1, len(ex.input_ids)))]


def _top_parts(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The teacher's top-k log-probabilities, their indices and the log of the mass outside them: the definition of
    TopKCache.put, computed on the device."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    top_logp, top_idx = logp.topk(min(constants.TEACHER_TOP_K, logp.shape[-1]), dim=-1)
    rest_mass = (1.0 - top_logp.exp().sum(-1)).clamp(min=_MIN_REST_MASS)
    return top_logp, top_idx, rest_mass.log().clamp(min=_MIN_LOG_REST)


def teacher_top_parts(teacher, ms, ids: torch.Tensor, mask: torch.Tensor, rows: torch.Tensor, cols: torch.Tensor,
                      chunks: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`_top_parts` of the teacher's logits at the positions (rows, cols), made without the logits of the other positions:
    the decoder's hidden states, then the head and the log-softmax a chunk of positions at a time. With `chunks` False
    (the head did not agree with the model's own) the model's full logits are used."""
    with torch.no_grad():
        if not chunks:
            return _top_parts(teacher(input_ids=ids, attention_mask=mask, use_cache=False).logits[rows, cols])
        hidden = chunked.hidden_states(teacher, ms, ids, mask)[rows, cols]
        cap, step = chunked.softcap_of(teacher), chunked.chunk_positions(ms.vocab)
        parts = [_top_parts(chunked.head_logits(teacher, hidden[lo:lo + step], cap)) for lo in range(0, hidden.shape[0], step)]
    return tuple(torch.cat([p[i] for p in parts]) for i in range(3))


def _batch(train, picked: list[int], batch: list[int], device):
    width = max(len(train[picked[i]].input_ids) for i in batch)
    ids = torch.zeros((len(batch), width), dtype=torch.long)  # device: cpu staging, moved by .to(device) below
    mask = torch.zeros((len(batch), width), dtype=torch.long)  # device: cpu staging, moved by .to(device) below
    rows, cols = [], []
    for b, i in enumerate(batch):
        ex = train[picked[i]]
        n = len(ex.input_ids)
        ids[b, :n] = torch.as_tensor(np.asarray(ex.input_ids, dtype=np.int64), device=ids.device)
        mask[b, :n] = 1
        ts = [t for t in range(1, n) if ex.labels[t] != _IGNORE]
        rows.extend([b] * len(ts))
        cols.extend(t - 1 for t in ts)
    return (ids.to(device), mask.to(device), torch.as_tensor(rows, dtype=torch.long, device=device),
            torch.as_tensor(cols, dtype=torch.long, device=device))


def _finite(loss: torch.Tensor, params: list[torch.nn.Parameter]) -> bool:
    ok = [torch.isfinite(loss).all()] + [torch.isfinite(p.grad).all() for p in params if p.grad is not None]
    return bool(torch.stack(ok).all())


def run_kd(state, ms, prepared, tensors: dict[str, Quantised], teacher, regime: str, clock, log, *,
           budget_seconds: float, token_budget: int | None = None,
           on_step: Callable[[int], None] | None = None, governor=None, train_levels: bool = False,
           rows: int | None = None, max_epochs: int | None = None, walk: float | None = None,
           steps: int | None = None, on_plan: Callable[[float, int], None] | None = None,
           train_rows: list | None = None) -> KdResult | None:
    """One round of scale distillation. `governor` plans each step (checkpointed blocks, parts of the batch); without
    one, a Governor is made from the model's shapes and the free GPU memory.

    With `train_levels` it is a round of latent distillation instead: the levels of the block linears in `tensors` are
    trained as latents (`LatentLinear`, started from the residual a `Quantised` carries), every scale stays frozen, and
    the embedding, the head and any other coded tensor keep their quantised levels. It teaches `rows` labelled rows
    (KD_ROWS unless given) of `train_rows` (the prepared rows unless given), plans at most `max_epochs` passes
    (LKD_MAX_EPOCHS unless given) or exactly `steps` steps, peaks at latent_lr(planned steps, walk) on a cosine to zero,
    calls `on_plan(peak rate, steps)` on each plan, keeps the final state unless an earlier snapshot is lower by more
    than LKD_SNAPSHOT_EDGE, and raises LatentAborted when out of memory at the smallest step plan. The modules are put
    back whatever happens. A round of scale distillation always teaches the prepared rows."""
    student, device = state.student, prepared.device
    train = train_rows if train_levels and train_rows is not None else prepared.train
    labelled = _labelled_rows(train)
    if len(labelled) < constants.RECOVERY_MIN_ROWS:
        log(f"qc.e2e: {'lkd' if train_levels else 'kd'} skipped: {len(labelled)} labelled train rows, at least "
            f"{constants.RECOVERY_MIN_ROWS} are needed")
        return None
    picked = [labelled[j] for j in data.subset_indices(len(labelled), constants.KD_ROWS if rows is None else rows)]
    if train_levels:
        latent = _Latent({}, constants.LKD_MAX_EPOCHS if max_epochs is None else max_epochs, walk, steps, on_plan,
                         train)
        return _run_latent(state, ms, prepared, tensors, teacher, regime, clock, log, picked, budget_seconds,
                           token_budget, on_step, governor, latent)
    embedding = student.get_input_embeddings()
    head = student.get_output_embeddings()
    plain_embedding = type(embedding).forward is torch.nn.Embedding.forward
    if not plain_embedding:
        log(f"qc.e2e: kd: the input embedding is a {type(embedding).__name__}, its scales stay as quantised")
    if governor is None:
        governor = _default_governor(ms, train, picked, device)

    started = clock.elapsed()
    scaled: dict[str, _Scaled] = {}
    fixed: dict[str, _Scaled] = {}                 # coded tensors whose scales are not trained: installed as they are
    originals: list[tuple[str, torch.nn.Module]] = []

    def swap(path: str, module: torch.nn.Module) -> None:
        originals.append((path, student.get_submodule(path)))
        set_module(student, path, module)

    try:
        embed = None
        if plain_embedding:
            embed = ScaledEmbedding(tensors[ms.embed_name], embedding.weight.dtype).to(device)
            scaled[ms.embed_name] = embed
            swap(_name_of(student, embedding), embed)
        else:
            fixed[ms.embed_name] = _Scaled(tensors[ms.embed_name]).to(device)
        if ms.tied_head and head is not None:
            if embed is not None:
                tied = ScaledLinear(tensors[ms.embed_name], head.bias).to(device)
                tied.log_row, tied.log_col = embed.log_row, embed.log_col          # one set of scales for both uses
                swap(_name_of(student, head), tied)
        elif ms.head_name is not None and ms.head_name in tensors:
            scaled[ms.head_name] = ScaledLinear(tensors[ms.head_name], head.bias).to(device)
            swap(_name_of(student, head), scaled[ms.head_name])
        for lin in ms.linears:
            if lin.name in tensors:
                path = lin.name.removesuffix(".weight")
                scaled[lin.name] = ScaledLinear(tensors[lin.name], student.get_submodule(path).bias).to(device)
                swap(path, scaled[lin.name])
        params = list({id(p): p for m in scaled.values() for p in (m.log_row, m.log_col)}.values())
        result = _round(state, ms, prepared, scaled, params, teacher, regime, clock, log, picked, started,
                        budget_seconds, token_budget, on_step, governor)
        if result is None:
            return None
        summary = measure.Summary()
        for name, m in {**scaled, **fixed}.items():
            summary.add(name, m.quantised(), "F32")
        if ms.tied_head and ms.head_name is not None:
            summary.alias(ms.head_name, ms.embed_name)
        summary.linear_rows = sum(lin.out_features for lin in ms.linears)
        result.summary = summary
    finally:
        for path, module in reversed(originals):
            set_module(student, path, module)
    every = {**scaled, **fixed}
    for name, m in every.items():                       # one tensor at a time: build the weight, install it, let it go
        weight = m.weight()
        measure.install(student, ms, name, weight)
        del weight
    result.seconds = clock.elapsed() - started
    return result


def _run_latent(state, ms, prepared, tensors: dict[str, Quantised], teacher, regime: str, clock, log, picked: list[int],
                budget_seconds: float, token_budget: int | None, on_step, governor, latent: _Latent) -> KdResult | None:
    """The latent round of run_kd: the block linears become LatentLinear modules for the round and are put back in
    `finally`; the trained levels are installed after that, one tensor at a time. The other coded tensors were installed
    by the caller's quantisation and stay as they are."""
    student, device = state.student, prepared.device
    if governor is None:
        governor = _default_governor(ms, prepared.train if latent.train is None else latent.train, picked, device)
    started = clock.elapsed()
    originals: list[tuple[str, torch.nn.Module]] = []

    def moved_percent() -> float:
        """Percent of the block-linear levels that left their start (the levels `tensors` keeps for the round)."""
        moved = count = 0
        for name, m in latent.modules.items():
            moved += int((m.levels() != tensors[name].levels.to(device=m.latent.device, dtype=torch.float32)).sum())
            count += m.latent.numel()
        return 100.0 * moved / max(count, 1)
    latent.moved = moved_percent
    try:
        for lin in ms.linears:
            if lin.layer is not None and lin.name in tensors:
                path = lin.name.removesuffix(".weight")
                q = tensors[lin.name]
                module = LatentLinear(q, student.get_submodule(path).bias).to(device)
                tensors[lin.name] = Quantised(q.levels, q.row_scale, q.col_scale)    # the residual lives in the latent
                del q
                originals.append((path, student.get_submodule(path)))
                set_module(student, path, module)
                latent.modules[lin.name] = module
        if not latent.modules:
            log("qc.e2e: lkd skipped: no block linear is coded")
            return None
        params = [m.latent for m in latent.modules.values()]
        result = _round(state, ms, prepared, latent.modules, params, teacher, regime, clock, log, picked, started,
                        budget_seconds, token_budget, on_step, governor, latent=latent)
        if result is None:
            return None
        diag(log, "tail begins", lambda: f"qc.e2e: lkd tail: begins ({memory_line()})")
        summary_began = _now()
        summary = measure.Summary()
        for name, q in tensors.items():                 # the default scale dtype, as in a gptq or block-AP candidate
            add_began = _now()
            if name in latent.modules:
                summary.add(name, latent.modules[name].quantised())
            else:
                summary.add(name, Quantised(q.levels.to(torch.int32), q.row_scale, q.col_scale))
            diag(log, "tail slow summary", lambda: _slow_summary(name, add_began))
        if ms.tied_head and ms.head_name is not None:
            summary.alias(ms.head_name, ms.embed_name)
        summary.linear_rows = sum(lin.out_features for lin in ms.linears)
        result.summary = summary
        diag(log, "tail summary", lambda: f"qc.e2e: lkd tail: summary {_now() - summary_began:.1f}s ({memory_line()})")
        moved_began = _now()
        result.moved = moved_percent()
        diag(log, "tail moved", lambda: f"qc.e2e: lkd tail: moved {_now() - moved_began:.1f}s")
    finally:
        latent.moved = None         # the count holds `latent` and `tensors`: no cycle outlives the round
        for path, module in reversed(originals):
            set_module(student, path, module)
    install_began = _now()
    for name, m in latent.modules.items():              # one tensor at a time: build the weight, install it, let it go
        weight = m.weight()
        measure.install(student, ms, name, weight)
        del weight
    diag(log, "tail install", lambda: f"qc.e2e: lkd tail: install {_now() - install_began:.1f}s ({memory_line()})")
    result.seconds = clock.elapsed() - started
    return result


def _slow_summary(name: str, began: float) -> str | None:
    """The tail's line for one tensor whose summary entry took more than 2 s, else None."""
    took = _now() - began
    return f"qc.e2e: lkd tail: slow summary {name} {took:.1f}s" if took > 2.0 else None


def _level_snapshot(modules: dict[str, LatentLinear]) -> list[torch.Tensor]:
    """The current levels of every latent module, compact, on the host."""
    return [compact_levels(m.levels(), copy=True).cpu() for m in modules.values()]


def _restore_levels(modules: dict[str, LatentLinear], snapshot: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for m, levels in zip(modules.values(), snapshot):
            m.latent.copy_(levels.to(device=m.latent.device, dtype=torch.float32))


def _default_governor(ms, train, picked: list[int], device) -> Governor:
    """The memory governor of a round: the analytic activation estimate of the largest block linear, a budget of
    E2E_ACTIVATION_FRACTION of the free memory of the student's GPU (none on the CPU), and what the loss holds per token
    (one chunk of logits and its softmax copies)."""
    widest = max(max(l.out_features, l.in_features) for l in ms.linears if l.layer is not None)

    def budget() -> int | None:
        if device.type != "cuda":
            return None
        free = resources.gpu_free_bytes(device.index or 0)
        return None if free is None else int(constants.E2E_ACTIVATION_FRACTION * free)

    return Governor(ms.n_layers, resources.activation_bytes_per_token_layer(ms.hidden, widest), budget,
                    loss_row_bytes=constants.E2E_LOSS_BYTES_PER_LOGIT * ms.vocab,
                    loss_chunk_positions=chunked.chunk_positions(ms.vocab))


class _Abort(Exception):
    """Out of memory at one row a part with every layer checkpointed: the round gives no candidate."""


def _split(n: int, parts: int) -> list[range]:
    base, extra = divmod(n, parts)
    out, start = [], 0
    for i in range(parts):
        size = base + (1 if i < extra else 0)
        out.append(range(start, start + size))
        start += size
    return out


def round_lr(total_steps: int) -> float:
    """Peak rate of a round of `total_steps` steps: KD_LR for a round as long as KD_REFERENCE_STEPS or longer, larger in
    proportion for a shorter one (the scales travel about the sum of the rates), at most KD_LR_MAX."""
    return min(constants.KD_LR_MAX, constants.KD_LR * max(1.0, constants.KD_REFERENCE_STEPS / max(total_steps, 1)))


def _round(state, ms, prepared, scaled, params, teacher, regime, clock, log, picked, started, budget_seconds,
           token_budget, on_step, governor, latent: _Latent | None = None) -> KdResult | None:
    student, device = state.student, prepared.device
    train = prepared.train if latent is None or latent.train is None else latent.train
    kind = "kd" if latent is None else "lkd"
    budget = token_budget or constants.KD_TOKENS_PER_STEP
    eval_budget = scoring_token_budget(prepared.tokenizer.max_sequence_len(), ms.vocab, resources.gpu_free_bytes(0))
    examples = list(prepared.calibration.examples)
    lengths = [len(train[i].input_ids) for i in picked]
    generator = torch.Generator().manual_seed(0)
    blocks = block_modules(student, ms)
    teacher_device = next(teacher.parameters()).device
    student_cap, step = chunked.softcap_of(student), chunked.chunk_positions(ms.vocab)
    log(f"qc: {kind}: the teacher teaches {len(picked)} labelled train rows")
    ratios: dict[int, float] = {}                     # step -> the ratio r measured there

    def price(at: int) -> float:
        measured = ratio(example_losses(student, examples, device, eval_budget), prepared.cal_losses)
        ratios[at] = measured.r
        return priced(measured, regime)

    eval_began = clock.elapsed()
    best_price = price_before = price(0)
    eval_seconds = clock.elapsed() - eval_began       # what one snapshot costs, to be left out of the step budget
    best_step = 0
    if latent is None:
        best_params = [p.detach().clone() for p in params]
    else:
        prices = [(0, price_before)]                 # every snapshot (step, price); the lowest one's levels are kept
        low_price, low_step, low_levels = price_before, 0, _level_snapshot(latent.modules)
    log(f"qc.e2e: {kind} snapshot at step 0: {price_before:.5f}")

    optimiser = torch.optim.Adam(params, lr=constants.KD_LR)

    def lkd_lines(at: int, moved: bool, adam: bool) -> None:
        """The diagnostic lines of a latent round at step `at`: the levels that left their start and Adam's step."""
        if moved:
            diag(log, "moved", lambda: f"qc.e2e: lkd moved at step {at}: {latent.moved():.4f}% "
                                       f"lr={optimiser.param_groups[0]['lr']:.6g}")
        if adam:
            diag(log, "adam", lambda: _adam_line(optimiser, at))
    pass_batches = len(token_batches(lengths, budget, generator))
    total: int | None = None
    peak_lr = constants.KD_LR                        # the timing steps run at this; the schedule's peak follows `total`
    epoch_cap = constants.KD_MAX_EPOCHS * pass_batches
    if latent is not None:
        epoch_cap = latent.max_epochs * pass_batches
        # the timing steps run at the rate of the longest round the plan can give, the lowest the step law sets
        peak_lr = latent_lr(epoch_cap if latent.steps is None else latent.steps, latent.walk)
        for group in optimiser.param_groups:
            group["lr"] = peak_lr
    snapshots: set[int] = set()
    done, skipped, last_kl = 0, 0, math.nan
    kl: list[float] = []
    for p in params:
        p.requires_grad_(True)

    def batches():
        while True:
            yield from token_batches(lengths, budget, generator)

    last_plan: dict = {}
    heads: dict[str, bool] = {}

    def check_heads(ids, mask, rows, cols) -> None:
        """Once per round: does the chunked head give the model's own logits? If not, that model keeps the full logits
        (with the shrinking governor holding the whole part's logits)."""
        first = cols[rows == 0][:constants.HEAD_CHECK_POSITIONS]
        if first.numel() == 0:
            first = chunked.check_positions(int(mask[0].sum()), device)
        found = {name: chunked.head_agrees(model, ms, devices.to_device(ids[:1], dev), devices.to_device(mask[:1], dev),
                                           devices.to_device(first, dev),
                                           chunked.softcap_of(model), log)
                 for name, model, dev in (("student", student, device), ("teacher", teacher, teacher_device))}
        heads.update(found)
        if not (heads["student"] and heads["teacher"]) and hasattr(governor, "loss_chunk_positions"):
            governor.loss_chunk_positions = 1 << 60          # the loss holds a row's logits for every position now

    def forward_backward(batch: list[int]) -> tuple[float, bool]:
        """(loss of the batch, whether it is finite). Gradients are summed over the parts of the batch, each part
        weighted by its share of the labelled positions, so they equal the gradients of the whole batch. Logits exist
        only at the labelled positions, a chunk of them at a time."""
        ids, mask, rows, cols = _batch(train, picked, batch, device)
        if not heads:
            check_heads(ids, mask, rows, cols)
        plan = governor.plan(int(ids.numel()), len(batch))
        last_plan["plan"], last_plan["rows"] = plan, len(batch)
        total_positions = int(rows.numel())
        measuring = device.type == "cuda"
        if measuring:
            torch.cuda.reset_peak_memory_stats(device)
            base = torch.cuda.memory_allocated(device)
        loss_sum, finite, part_tokens = 0.0, True, 0
        with Checkpointed(blocks) as checkpointed:
            checkpointed.choose(plan.checkpointed)
            for size in _split(len(batch), plan.parts):
                lo, hi = size.start, size.stop
                selected = (rows >= lo) & (rows < hi)
                n_part = int(selected.sum())
                if n_part == 0:
                    continue
                p_ids, p_mask = ids[lo:hi], mask[lo:hi]
                p_rows, p_cols = rows[selected] - lo, cols[selected]
                part_tokens = max(part_tokens, int(p_ids.numel()))
                t_top, t_idx, t_rest = (devices.to_device(x, device) for x in teacher_top_parts(
                    teacher, ms, devices.to_device(p_ids, teacher_device), devices.to_device(p_mask, teacher_device),
                    devices.to_device(p_rows, teacher_device), devices.to_device(p_cols, teacher_device), heads["teacher"]))
                # no key-value cache: a checkpointed block recomputed in backward would get the filled cache back
                if heads["student"]:
                    hidden = chunked.hidden_states(student, ms, p_ids, p_mask)[p_rows, p_cols]

                    def chunk_loss(h, a, b):
                        logits = chunked.head_logits(student, h, student_cap)
                        return kd_loss(logits, t_top[a:b], t_idx[a:b], t_rest[a:b]).sum() / total_positions

                    value = chunked.backward_in_chunks(hidden, chunk_loss, step)
                    del hidden
                    if not math.isfinite(value):
                        finite = False
                        break
                else:
                    logits = student(input_ids=p_ids, attention_mask=p_mask, use_cache=False).logits[p_rows, p_cols]
                    loss = kd_loss(logits, t_top, t_idx, t_rest).mean()
                    if not bool(torch.isfinite(loss)):
                        finite = False
                        break
                    (loss * (n_part / total_positions)).backward()
                    value = (n_part / total_positions) * float(loss.detach())
                    del logits, loss
                loss_sum += value
        if measuring:
            peak = torch.cuda.max_memory_allocated(device) - base
            governor.observe(part_tokens, ms.n_layers - plan.checkpointed, int(peak))
        else:
            governor.observe(part_tokens, ms.n_layers - plan.checkpointed, None)
        return loss_sum, finite

    def guarded(batch: list[int]) -> tuple[float, bool]:
        """forward_backward with out-of-memory handling: after an error the step is repeated with at least twice the
        parts and a larger estimate per layer; only a failure at one row a part with every layer checkpointed ends the
        round."""
        attempt = 0
        while True:
            attempt += 1
            failed = False
            try:
                return forward_backward(batch)
            except torch.OutOfMemoryError:
                failed = True       # only recorded here: the exception still holds the frames of the failed call
            if failed:
                optimiser.zero_grad(set_to_none=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                governor.on_oom()
                log(f"qc.e2e: {kind} out of memory at step {done + 1} (attempt {attempt})")
                plan, rows_now = last_plan["plan"], last_plan["rows"]
                if plan.parts >= rows_now and plan.checkpointed >= ms.n_layers:
                    raise _Abort()
                if plan.parts < rows_now:
                    log(f"qc.e2e: out of memory: {min(2 * plan.parts, rows_now)} parts a step now")

    stream = batches()
    time_before = clock.elapsed()
    keep = float(getattr(state, "kd_keep_seconds", 0.0))      # clock seconds the end of the round needs (set by the rounds)
    min_steps = constants.KD_SNAPSHOTS * 4
    step_seconds: list[float] = []                            # the seconds each step took, its own work only
    replanned = stopped = False
    first_total = 0
    taken: set[int] = set()
    while total is None or done < total:
        if total is not None and step_seconds:
            last = step_seconds[-1]
            # the round's own seconds are spent (one more step and the closing snapshot would not fit), or the clock
            # holds no more than what the quantisation, measurement and publication after the loop need
            if (clock.elapsed() - started + last + eval_seconds > budget_seconds
                    or clock.remaining() - last <= keep):
                log(f"qc.e2e: {kind} stopped at step {done}: the round's time is spent")
                stopped = True
                break
        step_began = clock.elapsed()
        batch = next(stream)
        optimiser.zero_grad(set_to_none=True)
        try:
            loss_value, finite = guarded(batch)
        except _Abort:
            log(f"qc.e2e: {kind} stopped at step {done}: out of memory with one row a part and every layer "
                f"checkpointed")
            if latent is not None:
                raise LatentAborted(f"out of memory at step {done + 1}")
            return None
        done += 1
        if finite and _finite(torch.tensor(loss_value, device=device), params):
            optimiser.step()
            last_kl = loss_value
            if latent is not None:
                for m in latent.modules.values():
                    m.clamp_()
        else:
            skipped += 1
        kl.append(loss_value)
        optimiser.zero_grad(set_to_none=True)
        if on_step is not None:
            on_step(done)
        step_seconds.append(clock.elapsed() - step_began)
        if total is None and done == _TIMING_STEPS:
            per_step = max((clock.elapsed() - time_before) / _TIMING_STEPS, 1e-9)
            # leave the time of the snapshot evaluations (the one at step 0 and the final ones) out of the steps
            affordable = int(max(budget_seconds - (constants.KD_SNAPSHOTS + 1) * eval_seconds, 0.0) / per_step)
            if affordable < constants.KD_SNAPSHOTS * 4:
                log(f"qc.e2e: {kind} skipped: {budget_seconds:.0f}s at {per_step:.2f}s a step allow {affordable} "
                    f"steps, at least {constants.KD_SNAPSHOTS * 4} are needed")
                return None
            if latent is not None and latent.steps is not None:
                total = max(_TIMING_STEPS, latent.steps)
                replanned = True                                             # a fixed count is never re-planned
            else:
                total = max(_TIMING_STEPS, min(affordable, epoch_cap))
            if total < constants.KD_SNAPSHOTS:
                snapshots = set(range(1, total + 1))
            else:
                snapshots = {total * k // constants.KD_SNAPSHOTS for k in range(1, constants.KD_SNAPSHOTS + 1)}
            snapshots = {max(s, _TIMING_STEPS) for s in snapshots}          # steps already taken cannot be revisited
            peak_lr = round_lr(total) if latent is None else latent_lr(total, latent.walk)
            first_total = total
            log(f"qc.e2e: {kind}: {total} steps planned, peak rate {peak_lr:.1e}")
            if latent is not None and latent.on_plan is not None:
                latent.on_plan(peak_lr, total)
        elif (total is not None and not replanned and done == _TIMING_STEPS + constants.E2E_MEMORY_MEASUREMENTS):
            # the governor measured during the first steps (they may checkpoint differently from later ones): the step
            # time of the steps after them gives the count, once
            replanned = True
            later = step_seconds[constants.E2E_MEMORY_MEASUREMENTS:]
            per_step = max(sum(later) / len(later), 1e-9)
            left = budget_seconds - (clock.elapsed() - started) - constants.KD_SNAPSHOTS * eval_seconds
            total = max(done, min(done + int(max(left, 0.0) / per_step), epoch_cap))
            snapshots = {s for s in (total * k // constants.KD_SNAPSHOTS for k in range(1, constants.KD_SNAPSHOTS + 1))
                         if s > done}
            peak_lr = round_lr(total) if latent is None else latent_lr(total, latent.walk)
            log(f"qc.e2e: {kind}: {total} steps re-planned at step {done} from {per_step:.2f}s a step, "
                f"peak rate {peak_lr:.1e}")
            if latent is not None and latent.on_plan is not None:
                latent.on_plan(peak_lr, total)
        if total is not None:
            frac = done / total
            for group in optimiser.param_groups:
                if latent is None:
                    group["lr"] = peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                else:                                # a cosine to zero, the schedule of the step law's 0.375
                    group["lr"] = peak_lr * 0.5 * (1.0 + math.cos(math.pi * frac))
        if done % 200 == 0:
            log(f"qc.e2e: {kind} step {done}/{total}: kl {last_kl:.5f} ({clock.elapsed() - started:.0f}s)")
        elif latent is not None and (done <= 5 or done % 25 == 0):
            diag(log, "kl", lambda: f"qc.e2e: lkd step {done}/{total}: kl {last_kl:.5f} "
                                    f"({clock.elapsed() - started:.0f}s)")
        if latent is not None and done not in snapshots:
            lkd_lines(done, done in _MOVED_STEPS, done in _ADAM_STEPS)
        if done in snapshots:
            current = price(done)
            taken.add(done)
            log(f"qc.e2e: {kind} snapshot at step {done}: {current:.5f}")
            if latent is not None:
                prices.append((done, current))
                if current < low_price:
                    low_price, low_step, low_levels = current, done, _level_snapshot(latent.modules)
                lkd_lines(done, True, True)
            elif current < best_price:
                best_price, best_step = current, done
                best_params = [p.detach().clone() for p in params]
    if (stopped or (total is not None and total < first_total)) and done < min_steps:
        # the clock cut the round to fewer than its minimum steps: no candidate (and so no repeat at the same plan)
        log(f"qc.e2e: {kind}: {done} steps are fewer than the {min_steps} a round needs")
        return None
    if latent is not None:
        if done not in taken:                        # the final state is always read
            current = price(done)
            taken.add(done)
            log(f"qc.e2e: {kind} snapshot at step {done}: {current:.5f}")
            prices.append((done, current))
            lkd_lines(done, True, True)
        best_step = kept_state(prices, constants.LKD_SNAPSHOT_EDGE)
        best_price = dict(prices)[best_step]
        if best_step != done:                        # an earlier snapshot was lower by more than the edge
            if best_step != low_step:                # the only levels held are the lowest snapshot's
                raise RuntimeError(f"lkd: the kept step {best_step} is not the lowest snapshot {low_step}")
            _restore_levels(latent.modules, low_levels)
        del low_levels
        lkd_lines(best_step, True, False)            # the final reading: the kept state
    else:
        if stopped:
            if done not in taken:                        # the steps since the last snapshot are not lost
                current = price(done)
                log(f"qc.e2e: kd snapshot at step {done}: {current:.5f}")
                if current < best_price:
                    best_price, best_step = current, done
                    best_params = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p, saved in zip(params, best_params):
                p.copy_(saved)
    for p in params:
        p.requires_grad_(False)
    log(f"qc.e2e: {kind}: {done} steps of {total} in {clock.elapsed() - started:.0f}s, {skipped} skipped for a "
        f"non-finite loss or gradient; kept step {best_step} ({best_price:.5f}, from {price_before:.5f})")
    capped = (not stopped and total == epoch_cap and (latent is None or latent.steps is None))
    return KdResult(summary=None, steps=done, skipped=skipped, price_before=price_before, price_after=best_price,
                    kept_step=best_step, seconds=clock.elapsed() - started, r_before=ratios[0],
                    r_after=ratios[best_step], kl=kl, capped=capped)
