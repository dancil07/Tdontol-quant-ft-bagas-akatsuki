"""Scale distillation: with the integer levels frozen, the row and column scales are trained against the teacher and
stored in float32.

Every coded matrix becomes a module that holds its levels and trains two log multipliers (one per row, one per
column) on top of the scales it was quantised with. The decoder rebuilds bf16((row x col) x level) in float32 order,
and so does the module, so the student after the round equals the decoder's reconstruction of the stored scales.
Nothing here reads the wall clock for a decision: the step time comes from the Clock that is passed in."""
from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from typing import Callable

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
from src.freeform.sic import Quantised

_IGNORE = -100
_TIMING_STEPS = 3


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


@dataclass
class KdResult:
    summary: measure.Summary
    steps: int
    skipped: int
    price_before: float
    price_after: float
    kept_step: int
    seconds: float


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
           on_step: Callable[[int], None] | None = None, governor=None) -> KdResult | None:
    """One round of scale distillation. `governor` plans each step (checkpointed blocks, parts of the batch); without
    one, a Governor is made from the model's shapes and the free GPU memory."""
    student, device = state.student, prepared.device
    train = prepared.train
    labelled = _labelled_rows(train)
    if len(labelled) < constants.RECOVERY_MIN_ROWS:
        log(f"qc.e2e: kd skipped: {len(labelled)} labelled train rows, at least {constants.RECOVERY_MIN_ROWS} are needed")
        return None
    picked = [labelled[j] for j in data.subset_indices(len(labelled), constants.KD_ROWS)]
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
           token_budget, on_step, governor) -> KdResult | None:
    student, device, train = state.student, prepared.device, prepared.train
    budget = token_budget or constants.KD_TOKENS_PER_STEP
    eval_budget = scoring_token_budget(prepared.tokenizer.max_sequence_len(), ms.vocab, resources.gpu_free_bytes(0))
    examples = list(prepared.calibration.examples)
    lengths = [len(train[i].input_ids) for i in picked]
    generator = torch.Generator().manual_seed(0)
    blocks = block_modules(student, ms)
    teacher_device = next(teacher.parameters()).device
    student_cap, step = chunked.softcap_of(student), chunked.chunk_positions(ms.vocab)
    log(f"qc: kd: the teacher teaches {len(picked)} labelled train rows")

    def price() -> float:
        return priced(ratio(example_losses(student, examples, device, eval_budget), prepared.cal_losses), regime)

    eval_began = clock.elapsed()
    best_price = price_before = price()
    eval_seconds = clock.elapsed() - eval_began       # what one snapshot costs, to be left out of the step budget
    best_step = 0
    best_params = [p.detach().clone() for p in params]
    log(f"qc.e2e: kd snapshot at step 0: {price_before:.5f}")

    optimiser = torch.optim.Adam(params, lr=constants.KD_LR)
    pass_batches = len(token_batches(lengths, budget, generator))
    total: int | None = None
    peak_lr = constants.KD_LR                        # the timing steps run at this; the schedule's peak follows `total`
    snapshots: set[int] = set()
    done, skipped, last_kl = 0, 0, math.nan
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
                log(f"qc.e2e: kd out of memory at step {done + 1} (attempt {attempt})")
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
                log(f"qc.e2e: kd stopped at step {done}: the round's time is spent")
                stopped = True
                break
        step_began = clock.elapsed()
        batch = next(stream)
        optimiser.zero_grad(set_to_none=True)
        try:
            loss_value, finite = guarded(batch)
        except _Abort:
            log(f"qc.e2e: kd stopped at step {done}: out of memory with one row a part and every layer checkpointed")
            return None
        done += 1
        if finite and _finite(torch.tensor(loss_value, device=device), params):
            optimiser.step()
            last_kl = loss_value
        else:
            skipped += 1
        optimiser.zero_grad(set_to_none=True)
        if on_step is not None:
            on_step(done)
        step_seconds.append(clock.elapsed() - step_began)
        if total is None and done == _TIMING_STEPS:
            per_step = max((clock.elapsed() - time_before) / _TIMING_STEPS, 1e-9)
            # leave the time of the snapshot evaluations (the one at step 0 and the final ones) out of the steps
            affordable = int(max(budget_seconds - (constants.KD_SNAPSHOTS + 1) * eval_seconds, 0.0) / per_step)
            if affordable < constants.KD_SNAPSHOTS * 4:
                log(f"qc.e2e: kd skipped: {budget_seconds:.0f}s at {per_step:.2f}s a step allow {affordable} steps, "
                    f"at least {constants.KD_SNAPSHOTS * 4} are needed")
                return None
            total = max(_TIMING_STEPS, min(affordable, constants.KD_MAX_EPOCHS * pass_batches))
            if total < constants.KD_SNAPSHOTS:
                snapshots = set(range(1, total + 1))
            else:
                snapshots = {total * k // constants.KD_SNAPSHOTS for k in range(1, constants.KD_SNAPSHOTS + 1)}
            snapshots = {max(s, _TIMING_STEPS) for s in snapshots}          # steps already taken cannot be revisited
            peak_lr = round_lr(total)
            first_total = total
            log(f"qc.e2e: kd: {total} steps planned, peak rate {peak_lr:.1e}")
        elif (total is not None and not replanned and done == _TIMING_STEPS + constants.E2E_MEMORY_MEASUREMENTS):
            # the governor measured during the first steps (they may checkpoint differently from later ones): the step
            # time of the steps after them gives the count, once
            replanned = True
            later = step_seconds[constants.E2E_MEMORY_MEASUREMENTS:]
            per_step = max(sum(later) / len(later), 1e-9)
            left = budget_seconds - (clock.elapsed() - started) - constants.KD_SNAPSHOTS * eval_seconds
            total = max(done, min(done + int(max(left, 0.0) / per_step), constants.KD_MAX_EPOCHS * pass_batches))
            snapshots = {s for s in (total * k // constants.KD_SNAPSHOTS for k in range(1, constants.KD_SNAPSHOTS + 1))
                         if s > done}
            peak_lr = round_lr(total)
            log(f"qc.e2e: kd: {total} steps re-planned at step {done} from {per_step:.2f}s a step, "
                f"peak rate {peak_lr:.1e}")
        if total is not None:
            frac = done / total
            for group in optimiser.param_groups:
                group["lr"] = peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        if done % 200 == 0:
            log(f"qc.e2e: kd step {done}/{total}: kl {last_kl:.5f} ({clock.elapsed() - started:.0f}s)")
        if done in snapshots:
            current = price()
            taken.add(done)
            log(f"qc.e2e: kd snapshot at step {done}: {current:.5f}")
            if current < best_price:
                best_price, best_step = current, done
                best_params = [p.detach().clone() for p in params]
    if (stopped or (total is not None and total < first_total)) and done < min_steps:
        # the clock cut the round to fewer than its minimum steps: no candidate (and so no repeat at the same plan)
        log(f"qc.e2e: kd: {done} steps are fewer than the {min_steps} a round needs")
        return None
    if stopped:
        if done not in taken:                        # the steps since the last snapshot are not lost
            current = price()
            log(f"qc.e2e: kd snapshot at step {done}: {current:.5f}")
            if current < best_price:
                best_price, best_step = current, done
                best_params = [p.detach().clone() for p in params]
    with torch.no_grad():
        for p, saved in zip(params, best_params):
            p.copy_(saved)
    for p in params:
        p.requires_grad_(False)
    log(f"qc.e2e: kd: {done} steps of {total} in {clock.elapsed() - started:.0f}s, {skipped} skipped for a non-finite "
        f"loss or gradient; kept step {best_step} ({best_price:.5f}, from {price_before:.5f})")
    return KdResult(summary=None, steps=done, skipped=skipped, price_before=price_before, price_after=best_price,
                    kept_step=best_step, seconds=clock.elapsed() - started)
