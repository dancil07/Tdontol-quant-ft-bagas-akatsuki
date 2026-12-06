"""Helpers of block-wise training that the fixed and the freeform track share: dtype handling, shuffling, the held-out
mse, advancing the activations by one block and the chunked first hidden state. No branch on a model name or type."""

import gc

import torch

from src.core import constants
from src.core.blocks import first_hidden, run_block


def block_dtype(block: torch.nn.Module, fallback: torch.dtype) -> torch.dtype:
    """The dtype of the block's own parameters (the quantiser scales are float32 always and do not count)."""
    for name, p in block.named_parameters():
        if not name.endswith("scale") and p.is_floating_point():
            return p.dtype
    return fallback


def cast_floats(value, dtype: torch.dtype):
    if isinstance(value, torch.Tensor):
        return value.to(dtype) if value.is_floating_point() else value
    if isinstance(value, tuple):
        return tuple(cast_floats(v, dtype) for v in value)
    if isinstance(value, list):
        return [cast_floats(v, dtype) for v in value]
    if isinstance(value, dict):
        return {k: cast_floats(v, dtype) for k, v in value.items()}
    return value


def forward(block: torch.nn.Module, hidden: torch.Tensor, kwargs: dict, dtype: torch.dtype) -> torch.Tensor:
    return run_block(block, hidden.to(dtype), cast_floats(kwargs, dtype))


def student_forward(block: torch.nn.Module, hidden: torch.Tensor, kwargs: dict, amp: bool) -> torch.Tensor:
    """The student block's output in a training step. Without `amp`: the block in float32 on float32 inputs. With it:
    under bfloat16 autocast on the inputs as they are stored (the parameters stay float32); the caller casts the result
    to float32 for the loss."""
    if not amp:
        return run_block(block, hidden.to(torch.float32), cast_floats(kwargs, torch.float32))
    with torch.autocast(device_type=hidden.device.type, dtype=torch.bfloat16):
        return run_block(block, hidden, kwargs)


@torch.no_grad()
def _amp_verdict(block: torch.nn.Module, hidden: torch.Tensor, kwargs: dict) -> tuple[bool, str]:
    """One forward of `block` on `hidden` in float32 and one under autocast; (usable, the log line)."""
    try:
        ref = student_forward(block, hidden, kwargs, False).float()
        out = student_forward(block, hidden, kwargs, True).float()
    except torch.OutOfMemoryError:
        raise
    except Exception as e:
        return False, f"block training: mixed precision off: autocast forward failed with {type(e).__name__}: {e}"
    if not bool(torch.isfinite(out).all()):
        return False, "block training: mixed precision off: autocast output is not finite"
    rel = float((out - ref).pow(2).mean() / ref.pow(2).mean().clamp_min(1e-30))
    if not rel <= constants.BLOCK_AMP_MAX_REL_MSE:
        return False, (f"block training: mixed precision off: forward differs from float32 by {rel:.1e} "
                       f"(limit {constants.BLOCK_AMP_MAX_REL_MSE:g})")
    return True, (f"block training: mixed precision on (bf16 matmuls, float32 masters), forward within {rel:.1e} "
                  f"of float32")


def mixed_precision_usable(block: torch.nn.Module, hidden: torch.Tensor, kwargs: dict, log) -> bool:
    """Whether block training may run under autocast, decided once per stage: never off a CUDA device (nothing is
    logged there); on CUDA by one single-sequence forward each way."""
    if hidden.device.type != "cuda":
        return False
    ok, message = _amp_verdict(block, hidden, kwargs)
    log(message)
    return ok


@torch.no_grad()
def held_mse(student_block, teacher_block, fp_in, q_in, rows: torch.Tensor, kwargs: dict) -> float:
    """Mean squared difference (float32) between the student block on q_in[rows] and the teacher block on fp_in[rows].
    The rows go through the blocks in slices of at most 4 x BLOCKAP_ROWS_PER_STEP, so the peak memory does not grow with
    the held-out set; each slice's squared differences are summed in float64."""
    s_dtype = block_dtype(student_block, q_in.dtype)
    t_dtype = block_dtype(teacher_block, fp_in.dtype)
    step = 4 * constants.BLOCKAP_ROWS_PER_STEP
    total, count = 0.0, 0
    for start in range(0, int(rows.numel()), step):
        part = rows[start:start + step]
        out = forward(student_block, q_in[part], kwargs, s_dtype).float()
        target = forward(teacher_block, fp_in[part], kwargs, t_dtype).float()
        diff = (out - target).pow(2)
        total += float(diff.sum(dtype=torch.float64))
        count += diff.numel()
        del out, target, diff
    return total / count if count else float("nan")      # no rows: nan, as the mean of an empty tensor


def shuffled(n: int, generator: torch.Generator, device) -> torch.Tensor:
    """A random order of n rows, drawn on the generator's device and moved to `device`."""
    order = torch.randperm(n, generator=generator, device=generator.device)
    return order.to(device)


@torch.no_grad()
def advance(student_block, teacher_block, fp_in: torch.Tensor, q_in: torch.Tensor, kwargs: dict,
            rows_per_call: int) -> None:
    """Overwrite fp_in with the teacher block's output and q_in with the frozen student block's output."""
    s_dtype = block_dtype(student_block, q_in.dtype)
    t_dtype = block_dtype(teacher_block, fp_in.dtype)
    for i in range(0, fp_in.shape[0], rows_per_call):
        j = min(i + rows_per_call, fp_in.shape[0])
        fp_in[i:j] = forward(teacher_block, fp_in[i:j], kwargs, t_dtype).to(fp_in.dtype)
        q_in[i:j] = forward(student_block, q_in[i:j], kwargs, s_dtype).to(q_in.dtype)


@torch.no_grad()
def advance_teacher(teacher_block, fp_in: torch.Tensor, kwargs: dict, rows_per_call: int) -> None:
    """Overwrite fp_in, in place and without a second copy, with the teacher block's output: the targets of the block
    that is about to be trained, and at the same time the teacher path's input of the block after it."""
    t_dtype = block_dtype(teacher_block, fp_in.dtype)
    for i in range(0, fp_in.shape[0], rows_per_call):
        j = min(i + rows_per_call, fp_in.shape[0])
        fp_in[i:j] = forward(teacher_block, fp_in[i:j], kwargs, t_dtype).to(fp_in.dtype)


@torch.no_grad()
def advance_student(student_block, q_in: torch.Tensor, kwargs: dict, rows_per_call: int) -> None:
    """Overwrite q_in, in place, with the frozen student block's output."""
    s_dtype = block_dtype(student_block, q_in.dtype)
    for i in range(0, q_in.shape[0], rows_per_call):
        j = min(i + rows_per_call, q_in.shape[0])
        q_in[i:j] = forward(student_block, q_in[i:j], kwargs, s_dtype).to(q_in.dtype)


@torch.no_grad()
def held_mse_to_target(student_block, targets: torch.Tensor, q_in: torch.Tensor, rows: torch.Tensor,
                       kwargs: dict) -> float:
    """held_mse against stored targets (the teacher block's output, from `advance_teacher`) instead of a teacher block
    run: same slices, same float64 sums, and nan on no rows."""
    s_dtype = block_dtype(student_block, q_in.dtype)
    step = 4 * constants.BLOCKAP_ROWS_PER_STEP
    total, count = 0.0, 0
    for start in range(0, int(rows.numel()), step):
        part = rows[start:start + step]
        out = forward(student_block, q_in[part], kwargs, s_dtype).float()
        diff = (out - targets[part].float()).pow(2)
        total += float(diff.sum(dtype=torch.float64))
        count += diff.numel()
        del out, diff
    return total / count if count else float("nan")


def make_adamw(params, lr: float) -> tuple[torch.optim.AdamW, str]:
    """AdamW without weight decay; the fused kernel when the parameters are on CUDA and the lab switch `adamw_fused` is
    not off, else (or when the fused one cannot be built) the plain one. Returns (optimizer, why it is not fused: "" when it is)."""
    from src.core import ablate
    params = list(params)
    if ablate.off("adamw_fused"):
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.0), "ablation"
    if not params or params[0].device.type != "cuda":
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.0), "not a CUDA device"
    try:
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.0, fused=True), ""
    except Exception as e:                                    # a torch build without the kernel: the plain optimizer
        return torch.optim.AdamW(params, lr=lr, weight_decay=0.0), f"fused construction failed: {type(e).__name__}"


def release_cached(device) -> None:
    """On a CUDA device: collect garbage and hand the allocator's cached blocks back; nothing elsewhere."""
    if torch.device(device).type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()


def free_bytes() -> int:
    from src.core import resources
    free = resources.gpu_free_bytes(0)
    if free is None:
        free = resources.ram_limit_bytes() - (resources.ram_used_bytes() or 0)
    return int(free)


@torch.no_grad()
def first_hidden_in_chunks(model, blocks: list[torch.nn.Module], ids: torch.Tensor, rows_per_call: int) -> torch.Tensor:
    """first_hidden on slices of rows_per_call sequences written into one bf16 tensor allocated once, so the peak is
    that tensor plus one slice instead of two full copies."""
    out = None
    for i in range(0, ids.shape[0], rows_per_call):
        part = first_hidden(model, blocks, ids[i:i + rows_per_call])
        if out is None:
            out = torch.empty((ids.shape[0], *part.shape[1:]), dtype=torch.bfloat16, device=part.device)
        out[i:i + part.shape[0]] = part.to(torch.bfloat16)
    if out is None:
        raise ValueError("no sequences")
    return out
