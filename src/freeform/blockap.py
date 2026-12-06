"""Block-AP rounds of the freeform track: at a grid (c, alloc), each transformer block is quantised by GPTQ, then its
latent weights are trained on the fixed grid (straight-through rounding) so that the block's output on the quantised
path matches the full-precision block on the teacher path. A block is kept only when its held-out mse falls.
No branch on a model name or type."""
from __future__ import annotations

import contextlib
import copy
import math
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

from src.core import ablate, constants, kernels
from src.core import blocks as B
from src.core.activations import activation_budget, activation_capacity
from src.core.blocks import BlockCalls
from src.core.model import block_modules, set_module
from src.core.blocktrain import (advance, advance_student, advance_teacher, block_dtype, cast_floats,
                                 first_hidden_in_chunks, free_bytes, held_mse, held_mse_to_target, make_adamw,
                                 mixed_precision_usable, shuffled, student_forward)
from src.freeform import measure, route, sic
from src.freeform.alloc import Allocation
from src.freeform.gridlinear import GridLinear
from src.freeform.route import FreeformState
from src.freeform.sic import Quantised


@dataclass
class FfBlockResult:
    mse_before: float
    mse_after: float
    steps: int
    seconds: float
    kept: bool
    liger: bool = False                 # the step window was used for this block's steps
    liger_gap: float = float("nan")     # window_gap / mse_before when the gate ran, else nan
    liger_why: str = ""                 # why the window was not offered for this block, when the gate did not decide it


@dataclass
class Round:
    c: float
    summary: measure.Summary
    results: list[FfBlockResult]
    seconds: float
    train_seconds: float = 0.0     # the part of `seconds` that `layer_seconds` bounds: per block, its share of the GPTQ pass, the probe, the training and the held-out mse


@dataclass
class RoundData:
    sequences: torch.Tensor     # int64 [N, T] token ids on the compute device
    train_rows: torch.Tensor    # int64 indices into the N sequences
    held_rows: torch.Tensor     # int64 indices, disjoint from train_rows
    calls: BlockCalls           # the teacher's block calls recorded at T tokens
    amp: bool = False           # the student block trains under bfloat16 autocast (decided once, by a probe on a GPU)


def quantise_block(state: FreeformState, ms, layer: int, c: float, alloc: Allocation,
                   hits: list[int] | None = None) -> dict[str, Quantised]:
    """GPTQ of every linear of one block at (c, alloc), with the rounding residual: linear name -> Quantised."""
    groups = [g for g in state.groups if g.layer == layer]
    return route.quantise_groups(state, ms, groups, c, alloc, hits=hits, keep_residual=True)


class Prequantised:
    """The GPTQ result of every block linear at one (c, alloc), kept compactly on the host: levels as int32 and the
    rounding residual as float16. `take` hands a set of linears back on a device and forgets them."""

    def __init__(self) -> None:
        self._items: dict[str, Quantised] = {}
        self.hits = 0                       # rows held at the step ceiling

    def put(self, name: str, q: Quantised) -> None:
        cpu = torch.device("cpu")           # device: the host holds the results of the blocks not yet trained
        residual = None if q.residual is None else q.residual.detach().to(cpu, torch.float16)
        self._items[name] = Quantised(q.levels.detach().to(cpu, torch.int32, copy=True),
                                      q.row_scale.detach().to(cpu, copy=True), q.col_scale.detach().to(cpu, copy=True),
                                      residual)

    def take(self, names: Sequence[str], device) -> dict[str, Quantised]:
        out: dict[str, Quantised] = {}
        for name in names:
            q = self._items.pop(name)       # KeyError when absent or already taken
            out[name] = Quantised(q.levels.to(device), q.row_scale.to(device), q.col_scale.to(device),
                                  None if q.residual is None else q.residual.to(device, torch.float32))
        return out


def prequantise(state: FreeformState, ms, c: float, alloc: Allocation) -> Prequantised:
    """GPTQ of every block linear at (c, alloc) in one batched pass (the column loop runs once per shape group, not
    once per block), with the rounding residual. The untied head is not part of it."""
    pre = Prequantised()
    groups = [g for g in state.groups if g.layer < ms.n_layers]
    hits: list[int] = []
    route.quantise_groups(state, ms, groups, c, alloc, sink=pre.put, hits=hits, keep_residual=True)
    pre.hits = hits[0] if hits else 0
    return pre


def _plain(q: Quantised) -> Quantised:
    return Quantised(q.levels, q.row_scale, q.col_scale)


def _install(linears: dict[str, torch.nn.Linear], quantised: dict[str, Quantised]) -> None:
    """The reconstructed weights, as the decoder rebuilds them, in plain nn.Linear modules."""
    with torch.no_grad():
        for name, module in linears.items():
            module.weight.copy_(sic.reconstruct(quantised[name]))


def train_block(student_block, teacher_block, quantised: dict[str, Quantised], fp_in: torch.Tensor, q_in: torch.Tensor,
                train_rows: torch.Tensor, held_rows: torch.Tensor, kwargs: dict, steps: int, lr: float,
                generator: torch.Generator, should_stop: Callable[[], bool] = lambda: False,
                step_times: list[float] | None = None,
                held_times: list[float] | None = None, amp: bool = False,
                targets: torch.Tensor | None = None,
                step_window: Callable[[], contextlib.AbstractContextManager] | None = None,
                log: Callable[[str], None] = lambda line: None
                ) -> tuple[dict[str, Quantised], FfBlockResult]:
    """Train the latent weights of one block. `quantised` is keyed by the linear's path inside the block (for example
    `self_attn.q_proj`) and carries the rounding residual. The block comes back with plain nn.Linear modules holding
    the reconstructed weights of the returned levels: the trained ones when the held mse fell, else the GPTQ ones.
    `step_times` receives the seconds of every step, `held_times` the seconds of the held-out evaluation before training.
    With `targets` (the teacher block's output on the teacher path, from `advance_teacher`, one row per sequence) the
    teacher block is not run: `teacher_block` and `fp_in` are not read, a step's target is `targets[rows]` and the held-out
    mse is taken against `targets`. Without it the teacher block runs on `fp_in` every step, as before."""
    start = time.monotonic()
    names = sorted(quantised)
    linears = {n: student_block.get_submodule(n) for n in names}
    _install(linears, quantised)                                       # the GPTQ model, as the decoder gives it
    held_began = time.monotonic()
    mse_before = (held_mse(student_block, teacher_block, fp_in, q_in, held_rows, kwargs) if targets is None else
                  held_mse_to_target(student_block, targets, q_in, held_rows, kwargs))
    if held_times is not None:
        held_times.append(time.monotonic() - held_began)

    gap_ratio, use_window, liger_why = float("nan"), False, ""
    if step_window is not None and kernels.window_allowed():
        if targets is None:                 # the teacher's targets would be computed inside the window, through liger's rope
            liger_why = "teacher targets not precomputed"
        elif mse_before > 0 and math.isfinite(mse_before):
            try:
                gap = kernels.window_gap(student_block, q_in, held_rows[:constants.FF_BLOCKAP_ROWS_PER_STEP], kwargs,
                                         step_window)
            except kernels.LigerResidueError:
                raise
            except Exception as e:          # a kernel that fails to build or run here: the gate shuts, liger is off for the run
                why = f"gate raised {type(e).__name__}: {str(e)[:120]}"
                kernels.disable(why)
                log(f"qc.speed: liger off: {why}")
            else:
                gap_ratio = gap / mse_before
                use_window = math.isfinite(gap_ratio) and gap_ratio <= constants.LIGER_MAX_GAP
    grids = {n: GridLinear(quantised[n], linears[n].bias) for n in names}
    latents = [grids[n].latent for n in names]
    latent_ids = {id(p) for p in latents}
    done = 0
    for n in names:
        set_module(student_block, n, grids[n])
    others = [(p, p.dtype) for p in student_block.parameters() if id(p) not in latent_ids and p.is_floating_point()]
    try:
        for p, _ in others:
            p.data = p.data.float()                                    # trained in float32, restored below
        opt, _ = make_adamw(latents, lr)
        total = max(steps, 1)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda i: 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(i, total) / total)))
        t_dtype = block_dtype(teacher_block, fp_in.dtype) if targets is None else None
        per_step = constants.FF_BLOCKAP_ROWS_PER_STEP
        order = shuffled(len(train_rows), generator, train_rows.device)
        cursor = 0
        with (step_window() if use_window else contextlib.nullcontext()):      # the steps only; the window is closed before `final`
            for _ in range(steps):
                if should_stop():
                    break
                began = time.monotonic()
                if cursor + per_step > len(order):
                    order = shuffled(len(train_rows), generator, train_rows.device)
                    cursor = 0
                rows = train_rows[order[cursor:cursor + per_step]]
                cursor += per_step
                if targets is None:
                    with torch.no_grad():
                        target = B.run_block(teacher_block, fp_in[rows].to(t_dtype), cast_floats(kwargs, t_dtype)).float()
                else:
                    target = targets[rows].float()
                out = student_forward(student_block, q_in[rows], kwargs, amp).float()
                loss = torch.nn.functional.mse_loss(out, target)
                if not bool(torch.isfinite(loss)):
                    break
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                done += 1
                if step_times is not None:
                    step_times.append(time.monotonic() - began)
        final = {n: grids[n].quantised() for n in names}
    finally:
        for p, dtype in others:
            p.data = p.data.to(dtype)
        for n in names:
            set_module(student_block, n, linears[n])
    _install(linears, final)
    mse_after = (held_mse(student_block, teacher_block, fp_in, q_in, held_rows, kwargs) if targets is None else
                 held_mse_to_target(student_block, targets, q_in, held_rows, kwargs))
    kept = math.isfinite(mse_after) and mse_after < mse_before
    if not kept:
        final = {n: _plain(quantised[n]) for n in names}
        _install(linears, final)
        mse_after = mse_before
    return final, FfBlockResult(mse_before, mse_after, done, time.monotonic() - start, kept, use_window, gap_ratio, liger_why)


def once_decision(teacher_block, fp_dtype: torch.dtype) -> tuple[bool, str]:
    """Whether the teacher's output may be computed once per block (C1): the lab switch `teacher_once` is not off and the
    teacher block's own dtype is the dtype `fp_in` stores, so that the stored targets are exactly what a step computed.
    Returns (usable, why not: "ablation" or "teacher dtype <a> is not <b>")."""
    if ablate.off("teacher_once"):
        return False, "ablation"
    t_dtype = block_dtype(teacher_block, fp_dtype)
    if t_dtype != fp_dtype:
        return False, f"teacher dtype {t_dtype} is not {fp_dtype}"
    return True, ""


def _log_speed(dev: torch.device, log: Callable[[str], None], teacher_block=None) -> None:
    """One line per speed switch, once per run: `qc.speed: <name> on|off: <why>`."""
    if teacher_block is None:
        once, why = (not ablate.off("teacher_once")), "ablation"
    else:
        once, why = once_decision(teacher_block, torch.bfloat16)      # first_hidden_in_chunks stores bf16
    log("qc.speed: teacher_once on: teacher output computed once per block, not once per step" if once else
        f"qc.speed: teacher_once off: {why}")
    for name, why_on in (("grid_one_div", "one latent/grid division per weight build"),):
        if ablate.off(name):
            log(f"qc.speed: {name} off: ablation")
        else:
            log(f"qc.speed: {name} on: {why_on}")
    if ablate.off("adamw_fused"):
        log("qc.speed: adamw_fused off: ablation")
    elif dev.type != "cuda":
        log("qc.speed: adamw_fused off: not a CUDA device")
    else:
        try:
            probe = torch.nn.Parameter(torch.zeros(2, device=dev))
            probe.grad = torch.zeros_like(probe)
            torch.optim.AdamW([probe], lr=1e-3, weight_decay=0.0, fused=True).step()
            log("qc.speed: adamw_fused on: fused kernel built and stepped on CUDA")
        except Exception as e:
            log(f"qc.speed: adamw_fused off: fused construction failed: {type(e).__name__}")


def _decide_liger(state: FreeformState, ms, ids: torch.Tensor, calls: BlockCalls, amp: bool,
                  log: Callable[[str], None]) -> None:
    """The run's one decision on liger (C5): a forward and backward of the first and the middle teacher block with and
    without it, on the first sequences. The verdict and its `qc.speed: liger on|off: <why>` line are kept for the run."""
    kernels.reset()
    t_blocks = block_modules(state.teacher, ms)
    hidden = first_hidden_in_chunks(state.teacher, t_blocks, ids[:2], 2)
    items = [(t_blocks[i], hidden, calls.kwargs[i]) for i in sorted({0, len(t_blocks) // 2})]
    kernels.liger_usable(state.teacher, items, amp, log)


def _step_window(state: FreeformState, log: Callable[[str], None]):
    """The factory `train_block` takes: the liger window on the student model, or None when the run's verdict is off."""
    if not kernels.liger_on():
        return None
    return lambda: kernels.liger_window([state.student], True, log)


def prepare_rounds(state: FreeformState, ms, prepared, seq_tokens: int | None = None,
                   log: Callable[[str], None] = lambda line: None) -> RoundData | None:
    """The packed train sequences that fit the activation budget, the held-out rows and the teacher's block calls.
    None when fewer than 2 x FF_BLOCKAP_ROWS_PER_STEP sequences are available."""
    from src.core.data import pack_sequences
    seq = seq_tokens or min(constants.SEQUENCE_TOKENS, prepared.tokenizer.max_sequence_len())
    packed = pack_sequences(prepared.train, seq)
    n = min(len(packed), activation_capacity(activation_budget(free_bytes()), seq, ms.hidden))
    if n < 2 * constants.FF_BLOCKAP_ROWS_PER_STEP:
        return None
    dev = state.device
    ids = torch.from_numpy(packed[:n]).to(dev)
    n_held = max(1, int(constants.FF_BLOCKAP_HELD_FRACTION * n))
    train_rows = torch.arange(0, n - n_held, device=dev)
    held_rows = torch.arange(n - n_held, n, device=dev)
    calls = B.record_calls(state.teacher, block_modules(state.teacher, ms), ids[:1])
    amp = False
    if dev.type == "cuda":                  # one sequence through the first student block, as it is at the start
        s_blocks = block_modules(state.student, ms)
        probe_in = first_hidden_in_chunks(state.student, s_blocks, ids[:1], 1)
        amp = mixed_precision_usable(copy.deepcopy(s_blocks[0]).float(), probe_in, calls.kwargs[0], log)
    _log_speed(dev, log, block_modules(state.teacher, ms)[0])
    _decide_liger(state, ms, ids, calls, amp, log)
    return RoundData(ids, train_rows, held_rows, calls, amp)


def _first_inputs(state: FreeformState, ms, data: RoundData) -> tuple[torch.Tensor, torch.Tensor]:
    """The input of the first block on the teacher path and on the student path (the student's embedding as it is)."""
    rows = 4 * constants.FF_BLOCKAP_ROWS_PER_STEP
    fp_in = first_hidden_in_chunks(state.teacher, block_modules(state.teacher, ms), data.sequences, rows)
    q_in = first_hidden_in_chunks(state.student, block_modules(state.student, ms), data.sequences, rows)
    return fp_in, q_in


def _relative(prefix: str, name: str) -> str:
    path = name.removesuffix(".weight")
    if not path.startswith(prefix):
        raise ValueError(f"{name} is not inside the block {prefix!r}")
    return path[len(prefix):]


def _block_prefixes(student, blocks: list[torch.nn.Module]) -> list[str]:
    names = {id(m): n for n, m in student.named_modules()}
    return [names[id(b)] + "." for b in blocks]


def _to_teacher(state: FreeformState, ms) -> None:
    """Every parameter of every student block back to the teacher's value."""
    with torch.no_grad():
        for sb, tb in zip(block_modules(state.student, ms), block_modules(state.teacher, ms)):
            for (_, p), (_, t) in zip(sb.named_parameters(), tb.named_parameters()):
                p.copy_(t)


def run_round(state: FreeformState, ms, data: RoundData, c: float, alloc: Allocation, steps: int, lr: float, log,
              layer_seconds: float | None = None, should_stop: Callable[[], bool] = lambda: False) -> Round | None:
    """Quantise the embedding, then every block in turn (GPTQ, then latent training), and the untied head, at (c, alloc).
    With `layer_seconds` the steps of a block are the number that fit in that time at the step time measured on that
    block, at most `steps`. When `should_stop` turns true before the last block is done, the student blocks go back
    to the teacher's weights and the result is None."""
    began = time.monotonic()
    summary = measure.Summary()
    sink = route.store(state, ms, summary)
    sink(ms.embed_name, route.quantise_embedding(state, ms, c, alloc))
    s_blocks, t_blocks = block_modules(state.student, ms), block_modules(state.teacher, ms)
    prefixes = _block_prefixes(state.student, s_blocks)
    fp_in, q_in = _first_inputs(state, ms, data)
    generator = torch.Generator().manual_seed(0)
    once, why_not = once_decision(t_blocks[0], fp_in.dtype)
    if not once and why_not != "ablation":
        log(f"qc.speed: teacher_once off: {why_not}")
    window = _step_window(state, log)
    stopped = {"now": False}

    def stop() -> bool:
        if should_stop():
            stopped["now"] = True
        return stopped["now"]

    results: list[FfBlockResult] = []
    pre_began = time.monotonic()
    pre = prequantise(state, ms, c, alloc)
    hits: list[int] = [pre.hits]
    train_seconds = 0.0
    pre_share = (time.monotonic() - pre_began) / max(ms.n_layers, 1)      # a block's share of the one batched GPTQ pass
    for i, (sb, tb) in enumerate(zip(s_blocks, t_blocks)):
        if stop():
            break
        block_began = time.monotonic() - pre_share
        full = pre.take([n for g in state.groups if g.layer == i for n in g.names], state.device)
        quantised = {_relative(prefixes[i], n): q for n, q in full.items()}
        rows_call = 4 * constants.FF_BLOCKAP_ROWS_PER_STEP
        if once:                                    # fp_in becomes the teacher's output of this block: the targets, and the next input
            advance_teacher(tb, fp_in, data.calls.kwargs[i], rows_call)
            args = (sb, None, quantised, None, q_in, data.train_rows, data.held_rows, data.calls.kwargs[i])
            extra = {"targets": fp_in}
        else:
            args = (sb, tb, quantised, fp_in, q_in, data.train_rows, data.held_rows, data.calls.kwargs[i])
            extra = {}
        n_steps = steps
        if layer_seconds is not None:
            times: list[float] = []
            held: list[float] = []
            train_block(*args, steps=constants.FF_BLOCKAP_TIME_PROBE_STEPS, lr=lr, generator=generator, step_times=times,
                        held_times=held, amp=data.amp, step_window=window, log=log, **extra)
            spent = time.monotonic() - block_began          # quantisation and the probe; the training and two held-out mse follow
            room = layer_seconds - spent - 2 * (held[0] if held else 0.0)
            n_steps = min(steps, max(1, int(room / max(statistics.median(times), 1e-9)))) if times else 1
        final, res = train_block(*args, steps=n_steps, lr=lr, generator=generator, should_stop=stop, amp=data.amp,
                                 step_window=window, log=log, **extra)
        train_seconds += time.monotonic() - block_began
        if stopped["now"]:
            break
        results.append(res)
        for name in sorted(full):
            summary.add(name, final[_relative(prefixes[i], name)])
        log(f"ff block-ap layer {i + 1}/{ms.n_layers}: held mse {res.mse_before:.3e} -> {res.mse_after:.3e}, "
            f"{res.steps} steps, {res.seconds:.1f}s")
        if window is not None and not res.liger:
            if res.liger_why:
                log(f"qc.speed: liger layer {i + 1} off: {res.liger_why}")
            elif kernels.window_allowed():
                log(f"qc.speed: liger layer {i + 1} off: gap {res.liger_gap:.4f} of held mse")
        if i + 1 < ms.n_layers:
            if once:
                advance_student(sb, q_in, data.calls.kwargs[i], rows_call)
            else:
                advance(sb, tb, fp_in, q_in, data.calls.kwargs[i], rows_per_call=rows_call)
    if window is not None:
        log(f"qc.speed: liger used on {sum(r.liger for r in results)} of {ms.n_layers} layers")
    del pre                                 # whatever was not taken
    if stopped["now"]:
        _to_teacher(state, ms)
        return None
    head = [g for g in state.groups if g.layer == ms.n_layers]
    if head:
        route.quantise_groups(state, ms, head, c, alloc, sink=sink, hits=hits)
    route.alias_head(ms, summary)
    summary.ceiling_rows = sum(hits)
    summary.linear_rows = sum(int(route._weight(state.teacher, ms, n).shape[0]) for g in state.groups for n in g.names)
    seconds = time.monotonic() - began
    log(f"ff block-ap total {seconds:.1f}s")
    return Round(c, summary, results, seconds, min(train_seconds, seconds))


def find_lr(state: FreeformState, ms, data: RoundData, c: float, alloc: Allocation,
            generator: torch.Generator, log: Callable[[str], None] = lambda line: None) -> tuple[float, float]:
    """On the first block, train each rate of FF_BLOCKAP_LR_GRID for FF_BLOCKAP_LR_PROBE_STEPS steps from the same
    state; the rate with the smallest finite held mse wins (a tie goes to the smaller rate). Returns (rate, median
    seconds per step). The first block and the embedding are left as they were found."""
    embedding = state.student.get_input_embeddings().weight
    saved_embedding = embedding.detach().clone()
    s_block, t_block = block_modules(state.student, ms)[0], block_modules(state.teacher, ms)[0]
    saved_block = {n: p.detach().clone() for n, p in s_block.named_parameters()}
    prefix = _block_prefixes(state.student, [s_block])[0]
    try:
        measure.install(state.student, ms, ms.embed_name, sic.reconstruct(route.quantise_embedding(state, ms, c, alloc)))
        fp_in, q_in = _first_inputs(state, ms, data)
        quantised = {_relative(prefix, n): q for n, q in quantise_block(state, ms, 0, c, alloc).items()}
        gen_state = generator.get_state()
        extra = {}
        once, why_not = once_decision(t_block, fp_in.dtype)
        if not once and why_not != "ablation":
            log(f"qc.speed: teacher_once off: {why_not}")
        window = _step_window(state, log)
        if once:                                      # the teacher's first block once for every rate of the grid
            advance_teacher(t_block, fp_in, data.calls.kwargs[0], 4 * constants.FF_BLOCKAP_ROWS_PER_STEP)
            extra = {"targets": fp_in}
        scored, times = [], []
        grid = constants.FF_BLOCKAP_LR_GRID if not ablate.off("lr_finder") else constants.FF_BLOCKAP_LR_GRID[:1]
        for lr in grid:   # off: the first rate alone, which still times a step
            g = torch.Generator(device=generator.device)
            g.set_state(gen_state)
            _, res = train_block(s_block, None if once else t_block, quantised, None if once else fp_in, q_in,
                                 data.train_rows, data.held_rows, data.calls.kwargs[0],
                                 steps=constants.FF_BLOCKAP_LR_PROBE_STEPS, lr=lr, generator=g,
                                 step_times=times, amp=data.amp, step_window=window, log=log, **extra)
            scored.append((res.mse_after if math.isfinite(res.mse_after) else math.inf, lr))
    finally:
        with torch.no_grad():
            embedding.copy_(saved_embedding)
            for n, p in s_block.named_parameters():
                p.copy_(saved_block[n])
    return min(scored)[1], float(statistics.median(times)) if times else 0.0
