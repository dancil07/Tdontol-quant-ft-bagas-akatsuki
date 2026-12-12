"""Block-wise training of the fixed track ("block-AP"): one transformer block at a time is trained so that its output on
the quantised path matches the full-precision block, then its codes are frozen. No branch on a model name or type."""

import copy
import math
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from src.core import ablate, constants
from src.core.activations import activation_budget, activation_capacity
from src.core.blocktrain import (advance, block_dtype, cast_floats, first_hidden_in_chunks, forward, free_bytes,
                                 held_mse, mixed_precision_usable, release_cached, shuffled, student_forward)
from src.fixed.quantizer import QuantLinear

# the names this module used before the helpers moved to src.core.blocktrain
_block_dtype = block_dtype
_cast_floats = cast_floats
_forward = forward
_free_bytes = free_bytes
_shuffled = shuffled


@dataclass
class BlockPlan:
    steps: int
    rows_per_step: int
    lr_quant: float
    lr_weight: float


@dataclass
class BlockResult:
    mse_before: float
    mse_after: float
    steps: int
    seconds: float
    flips: float
    kept: bool


def block_quant(block: torch.nn.Module) -> list[QuantLinear]:
    """The QuantLinear modules inside one block, ordered by name."""
    return [m for _, m in sorted(((n, m) for n, m in block.named_modules() if isinstance(m, QuantLinear)),
                                 key=lambda item: item[0])]


def _teacher_weights(student_block, teacher_block) -> dict[str, torch.Tensor]:
    out = {}
    for name, m in student_block.named_modules():
        if isinstance(m, QuantLinear):
            out[name] = teacher_block.get_submodule(name).weight
    return out


def _training_copy(student_block, teacher_block) -> torch.nn.Module:
    """A copy of the block as `train_block` runs it (float32 parameters, quantised linears thawed to the teacher's
    weights), for the mixed-precision probe; the block itself is not changed."""
    probe = copy.deepcopy(student_block)
    teacher_w = _teacher_weights(probe, teacher_block)
    for p in probe.parameters():
        if p.is_floating_point():
            p.data = p.data.float()
    for n, m in probe.named_modules():
        if isinstance(m, QuantLinear):
            m.thaw(teacher_w[n].detach().to(torch.float32))
    return probe


def train_block(student_block, teacher_block, fp_in: torch.Tensor, q_in: torch.Tensor, train_rows: torch.Tensor,
                held_rows: torch.Tensor, kwargs: dict, plan: BlockPlan, generator: torch.Generator,
                should_stop: Callable[[], bool] = lambda: False, keep_residual: bool = False,
                amp: bool = False) -> BlockResult:
    start = time.monotonic()
    quant_names = {n: m for n, m in student_block.named_modules() if isinstance(m, QuantLinear)}
    mods = [quant_names[n] for n in sorted(quant_names)]
    teacher_w = _teacher_weights(student_block, teacher_block)

    # what training changes, kept for a rollback: codes, scales, zero points and the other parameters
    quant_ids = {id(p) for m in mods for p in (m.scale,)}
    saved_quant = {n: (m.codes.clone(), m.scale.detach().clone(), m.zero_point.clone()) for n, m in quant_names.items()}
    others = [(n, p) for n, p in student_block.named_parameters() if id(p) not in quant_ids]
    saved_others = {n: p.detach().clone() for n, p in others}
    dtypes = {n: p.dtype for n, p in others}
    flags = {n: p.requires_grad for n, p in student_block.named_parameters()}

    mse_before = held_mse(student_block, teacher_block, fp_in, q_in, held_rows, kwargs)

    def restore() -> None:
        """Back to the state before training: frozen, with the saved codes, scales, zero points and parameters."""
        for n, m in quant_names.items():
            if m.mode == "latent":
                m.freeze(None)
            codes, scale, zero_point = saved_quant[n]
            m.codes = codes.clone()
            m.residual = None  # a residual of rejected training must never seed the code mover
            m.scale.data = scale.clone()
            m.zero_point = zero_point.clone()
        for n, p in others:
            p.data = saved_others[n].clone()
        for n, p in student_block.named_parameters():
            p.requires_grad_(flags.get(n, False))

    try:
        for _, p in others:
            p.data = p.data.float()
        for n, m in quant_names.items():
            m.thaw(teacher_w[n].detach().to(torch.float32))
        params = list(student_block.parameters())
        for p in params:
            p.requires_grad_(True)
        # a symmetric format trains its scales only: its zero point is the fixed 2**(bits-1) (a buffer, see thaw)
        quant_params = [p for m in mods for p in ((m.scale,) if m.symmetric else (m.scale, m.zero_point))]
        quant_param_ids = {id(p) for p in quant_params}
        weight_params = [p for p in params if id(p) not in quant_param_ids]
        opt = torch.optim.AdamW([{"params": quant_params, "lr": plan.lr_quant},
                                 {"params": weight_params, "lr": plan.lr_weight}], weight_decay=0.0)
        total = max(plan.steps, 1)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda i: 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(i, total) / total)))
        t_dtype = _block_dtype(teacher_block, fp_in.dtype)

        done = 0
        order = _shuffled(len(train_rows), generator, train_rows.device)
        cursor = 0
        for _ in range(plan.steps):
            if should_stop():
                break
            if cursor + plan.rows_per_step > len(order):
                order = _shuffled(len(train_rows), generator, train_rows.device)
                cursor = 0
            rows = train_rows[order[cursor:cursor + plan.rows_per_step]]
            cursor += plan.rows_per_step
            with torch.no_grad():
                target = _forward(teacher_block, fp_in[rows], kwargs, t_dtype).float()
            out = student_forward(student_block, q_in[rows], kwargs, amp).float()
            loss = torch.nn.functional.mse_loss(out, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            done += 1
            if not bool(torch.isfinite(loss)):
                break

        total_codes, flipped = 0, 0.0
        for n, m in quant_names.items():
            count = m.out_features * m.in_features
            flipped += m.freeze(reference=teacher_w[n], keep_residual=keep_residual) * count
            total_codes += count
        for n, p in others:
            p.data = p.data.to(dtypes[n])
        for n, p in student_block.named_parameters():
            p.requires_grad_(flags.get(n, False))
        flips = flipped / max(total_codes, 1)

        mse_after = held_mse(student_block, teacher_block, fp_in, q_in, held_rows, kwargs)
    except BaseException:
        restore()
        raise
    kept = math.isfinite(mse_after) and mse_after < mse_before
    if not kept:
        restore()
        mse_after = mse_before
    return BlockResult(mse_before, mse_after, done, time.monotonic() - start, flips, kept)


def plan_steps(seconds: float, n_layers: int, step_seconds: float) -> int:
    """Steps per block that fill BLOCKAP_TIME_SHARE of `seconds` over n_layers blocks: rounded to hundreds, clamped to
    [BLOCKAP_MIN_STEPS, BLOCKAP_MAX_STEPS]; zero when the raw count is below half of the minimum."""
    if n_layers <= 0 or step_seconds <= 0 or seconds <= 0:
        return 0
    raw = constants.BLOCKAP_TIME_SHARE * seconds / n_layers / step_seconds
    if raw < constants.BLOCKAP_MIN_STEPS / 2:
        return 0
    return int(min(constants.BLOCKAP_MAX_STEPS, max(constants.BLOCKAP_MIN_STEPS, round(raw / 100.0) * 100)))


def find_lr(student_block, teacher_block, fp_in, q_in, train_rows, held_rows, kwargs, bits: int,
            generator: torch.Generator, log: Callable[[str], None] | None = None,
            amp: bool = False) -> tuple[float, float, float]:
    """Probe each multiplier of constants.BLOCKAP_LR_GRID on a copy of the block (same state, same seed) and return
    (lr_quant, lr_weight, median seconds per step) of the one with the smallest finite held mse; a tie goes to the
    multiplier closest to 1. The block itself is not changed."""
    base_quant = constants.BLOCKAP_LR_QUANT
    base_weight = constants.BLOCKAP_LR_WEIGHT_2BIT if bits == 2 else constants.BLOCKAP_LR_WEIGHT
    probing = not ablate.off("lr_finder")
    grid = tuple(constants.BLOCKAP_LR_GRID) if probing else (1.0,)   # off: one run at the base rates, which still times a step
    state = generator.get_state()
    mses, per_step = [], []
    for mult in grid:
        probe = copy.deepcopy(student_block)
        g = torch.Generator(device=generator.device)
        g.set_state(state)
        p = BlockPlan(constants.BLOCKAP_LR_PROBE_STEPS, constants.BLOCKAP_ROWS_PER_STEP,
                      base_quant * mult, base_weight * mult)
        res = train_block(probe, teacher_block, fp_in, q_in, train_rows, held_rows, kwargs, p, g, amp=amp)
        mses.append(res.mse_after if math.isfinite(res.mse_after) else math.inf)
        if res.steps > 0:
            per_step.append(res.seconds / res.steps)
        del probe
    best = min(range(len(grid)), key=lambda i: (mses[i], abs(math.log(grid[i]))))
    lr_quant, lr_weight = base_quant * grid[best], base_weight * grid[best]
    if log is not None and not probing:
        log("block-ap: lr probe skipped: ablation")
    elif log is not None:
        log("block-ap: lr probe on layer 1: multipliers " + "/".join(f"{m:g}" for m in grid) + " -> held mse "
            + "/".join(f"{x:.3e}" for x in mses) + f", using x{grid[best]:g} (quant {lr_quant:g}, weights {lr_weight:g})")
    return lr_quant, lr_weight, float(statistics.median(per_step)) if per_step else 0.0


@dataclass
class BlockApReport:
    results: list[BlockResult]
    sequences: int
    steps: int
    lr_quant: float
    lr_weight: float
    seconds: float


def run_blockap(task, ms, state, prepared, clock, log, seq_tokens: int | None = None,
                keep_residual: bool = False) -> BlockApReport | None:
    """Train every block in turn on activations of the teacher path and of the quantised path, until the blocks or the
    time run out. Returns None, with nothing changed, when there is too little data or time."""
    from src.core.blocks import record_calls, replay_error
    from src.core.data import pack_sequences
    from src.core.model import block_modules

    started = clock.elapsed()
    length = seq_tokens or constants.SEQUENCE_TOKENS
    reserve = max(constants.EXPORT_RESERVE_MIN_SECONDS,
                  constants.EXPORT_RESERVE_FACTOR * getattr(state, "export_seconds", 0.0))
    if clock.remaining() <= reserve:
        log(f"block-ap skipped: {clock.remaining():.0f}s left, the export reserve is {reserve:.0f}s")
        return None
    sequences = pack_sequences(prepared.train, length)
    free = _free_bytes()
    budget = activation_budget(free)
    n = min(len(sequences), activation_capacity(budget, length, ms.hidden))
    log(f"block-ap: activation budget {budget / 2**30:.1f} GB ({free / 2**30:.1f} GB free), "
        f"{n} of {len(sequences)} distinct {length}-token sequences")
    minimum = 2 * constants.BLOCKAP_ROWS_PER_STEP
    if n < minimum:
        log(f"block-ap skipped: {n} sequences, at least {minimum} are needed")
        return None

    device = prepared.device
    ids = torch.from_numpy(sequences[:n]).to(device)
    teacher_blocks = block_modules(state.teacher, ms)
    student_blocks = block_modules(state.model, ms)
    calls = record_calls(state.teacher, teacher_blocks, ids[:1])
    error = replay_error(state.teacher, teacher_blocks, calls, ids[:2])
    if not error <= constants.BLOCK_REPLAY_TOLERANCE:
        log(f"block-ap skipped: replaying the blocks differs from the model by {error:.3g} "
            f"(tolerance {constants.BLOCK_REPLAY_TOLERANCE:g}), dropped kwargs {calls.dropped}")
        return None

    while True:  # the setup is retried with half the sequences after an out-of-memory error
        if n < minimum:
            log(f"block-ap skipped: {n} sequences, at least {minimum} are needed")
            return None
        n_held = max(1, int(constants.BLOCKAP_HELD_FRACTION * n))
        train_rows = torch.arange(0, n - n_held, device=device)
        held_rows = torch.arange(n - n_held, n, device=device)
        failed = False
        try:
            fp_in = first_hidden_in_chunks(state.teacher, teacher_blocks, ids[:n], 4 * constants.BLOCKAP_ROWS_PER_STEP)
            q_in = fp_in.clone()
            generator = torch.Generator().manual_seed(0)

            amp = q_in.device.type == "cuda" and mixed_precision_usable(
                _training_copy(student_blocks[0], teacher_blocks[0]), q_in[:1], calls.kwargs[0], log)   # one sequence, no extra pass
            lr_quant, lr_weight, step_s = find_lr(student_blocks[0], teacher_blocks[0], fp_in, q_in, train_rows,
                                                  held_rows, calls.kwargs[0], task.spec.weight_bits, generator,
                                                  log=log, amp=amp)
            break
        except torch.OutOfMemoryError:
            failed = True  # only recorded here: the exception still holds the frames and tensors of the failed setup
        if failed:
            fp_in = q_in = train_rows = held_rows = None
            release_cached(device)
            log(f"block-ap: out of memory in setup with {n} sequences; retrying with {n // 2}")
            n //= 2
    steps = plan_steps(clock.remaining(), len(student_blocks), step_s)
    if steps == 0:
        log(f"block-ap skipped: {clock.remaining():.0f}s left is too little for {len(student_blocks)} layers "
            f"at {step_s * 1000:.1f} ms a step")
        return None
    log(f"block-ap: {steps} steps a layer from {clock.remaining():.0f}s for {len(student_blocks)} layers "
        f"at {step_s * 1000:.1f} ms a step")

    block_plan = BlockPlan(steps, constants.BLOCKAP_ROWS_PER_STEP, lr_quant, lr_weight)
    results: list[BlockResult] = []
    for i, (sb, tb) in enumerate(zip(student_blocks, teacher_blocks)):
        if clock.remaining() <= reserve:
            log(f"block-ap: time is up before layer {i + 1}/{len(student_blocks)}")
            break
        res = train_block(sb, tb, fp_in, q_in, train_rows, held_rows, calls.kwargs[i], block_plan, generator,
                          should_stop=lambda: clock.remaining() <= reserve, keep_residual=keep_residual, amp=amp)
        results.append(res)
        log(f"block-ap layer {i + 1}/{len(student_blocks)}: mse {res.mse_before:.4e} -> {res.mse_after:.4e}, "
            f"{res.steps} steps, {res.seconds:.1f}s, freeze flips {100.0 * res.flips:.2f}% of codes"
            + ("" if res.kept else ", rolled back"))
        if i + 1 < len(student_blocks):
            advance(sb, tb, fp_in, q_in, calls.kwargs[i], rows_per_call=4 * constants.BLOCKAP_ROWS_PER_STEP)
    return BlockApReport(results, n, steps, lr_quant, lr_weight, clock.elapsed() - started)
