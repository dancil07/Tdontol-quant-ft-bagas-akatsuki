"""Kernel switch of block-wise training that needs an optional package: C5 liger-kernel (a window in which the block
modules run liger's rope, rms norm and swiglu). A lab switch (`liger`), off with a reason when the package is missing,
the device is not CUDA, or a probe fails; no branch on a model name. The window never leaves anything behind: the model is restored from a snapshot taken before the
installer ran, then every module is checked for liger's leftovers and cleaned (a module added inside the window, such as a
deep copy of a patched layer, is not in the snapshot)."""
import contextlib
import copy
import sys
import time
import types
from typing import Callable, Sequence

import torch

from src.core import ablate, constants
from src.core.blocktrain import block_dtype, forward, student_forward

class LigerResidueError(RuntimeError):
    """The model still differs from its snapshot after restore and scrub. Never swallowed: the caller must stop."""


# Instance attributes liger's installer adds to the modules it patches (for a module that has no unpatched twin to compare with).
LIGER_ATTRS = frozenset({"forward", "extra_repr", "_get_name", "offset", "casting_mode", "in_place", "row_mode"})
_SKIP = ("__dict__", "__weakref__")


# ------------------------------------------------------------------ snapshot, restore, scrub

def snapshot(model) -> dict:
    """Everything the installer can touch: the globals of the model's modeling module, the dicts of the classes of its
    modules, and the instance dicts and classes of its modules."""
    mod = sys.modules[type(model).__module__]
    snap = {"mod": (mod, dict(mod.__dict__)), "cls": {}, "inst": []}
    for sub in model.modules():
        c = type(sub)
        if c not in snap["cls"]:
            snap["cls"][c] = dict(vars(c))
        snap["inst"].append((sub, c, dict(sub.__dict__)))
    return snap


def restore(model, snap: dict) -> None:
    """Put back what `snapshot` recorded: the objects, not copies of them."""
    mod, d = snap["mod"]
    for k in list(mod.__dict__):
        if k not in d:
            del mod.__dict__[k]
    for k, v in d.items():
        if mod.__dict__.get(k) is not v:
            mod.__dict__[k] = v
    for c, d in snap["cls"].items():
        for k in list(vars(c)):
            if k not in d and k not in _SKIP:
                try:
                    delattr(c, k)
                except Exception:
                    pass
        for k, v in d.items():
            if k not in _SKIP and vars(c).get(k) is not v:
                setattr(c, k, v)
    for sub, c, d in snap["inst"]:
        sub.__class__ = c
        for k in list(sub.__dict__):
            if k not in d:
                del sub.__dict__[k]
        for k, v in d.items():
            if sub.__dict__.get(k) is not v:
                sub.__dict__[k] = v


def changed(model, snap: dict) -> bool:
    """Whether anything the snapshot recorded is different now."""
    mod, d = snap["mod"]
    if any(mod.__dict__.get(k) is not d.get(k) for k in set(mod.__dict__) | set(d)):
        return True
    for c, dd in snap["cls"].items():
        if any(vars(c).get(k) is not dd.get(k) for k in set(vars(c)) | set(dd) if k not in _SKIP):
            return True
    for sub, c, dd in snap["inst"]:
        if type(sub) is not c:
            return True
        if any(sub.__dict__.get(k) is not dd.get(k) for k in set(sub.__dict__) | set(dd)
               if k not in ("_parameters", "_buffers", "_modules")):
            return True
    return False


def scrub(model, snap: dict) -> int:
    """After `restore`: look at every module of the model for what liger leaves, remove it, and return the number of
    modules that had something. Raises when something remains that cannot be removed (a leftover that would silently
    change the forward of every later measurement)."""
    n = 0
    known = {id(sub) for sub, _, _ in snap["inst"]}
    for sub, c, d in snap["inst"]:                       # restore already did these: a second look, never expected to find any
        if type(sub) is not c or any(sub.__dict__.get(k) is not d.get(k) for k in set(sub.__dict__) | set(d)
                                     if k not in ("_parameters", "_buffers", "_modules")):
            restore(model, snap)
            n += 1
    twins: dict[type, set[str]] = {}
    for sub, c, d in snap["inst"]:
        twins.setdefault(c, set(d))
    for sub in model.modules():                          # modules that were not there when the snapshot was taken
        if id(sub) in known:
            continue
        keys = set(sub.__dict__)
        twin = twins.get(type(sub))
        if twin is not None:
            extra = keys - twin
        else:
            extra = {k for k in keys & LIGER_ATTRS
                     if k != "forward" or isinstance(sub.__dict__[k], types.MethodType)}
        if extra:
            for k in extra:
                del sub.__dict__[k]
            n += 1
    if changed(model, snap):                              # module globals or class attributes still differ
        raise LigerResidueError("liger window: the model still differs from its snapshot after restore and scrub")
    return n


# ------------------------------------------------------------------ the installer

def _installer():
    """liger's own instance patcher, looked up when used; ImportError when the package is not there."""
    from liger_kernel.transformers import monkey_patch
    return monkey_patch._apply_liger_kernel_to_instance


def install(model) -> None:
    """Install the rope, rms-norm and swiglu kernels on this model instance, as `constants.LIGER_*` say."""
    _installer()(model=model, rope=constants.LIGER_ROPE, rms_norm=constants.LIGER_RMS_NORM, swiglu=constants.LIGER_SWIGLU,
                 cross_entropy=False, fused_linear_cross_entropy=False)


@contextlib.contextmanager
def liger_window(models: Sequence[torch.nn.Module], on: bool, log: Callable[[str], None] = lambda s: None):
    """With `on`: install liger on every model, yield True, and in `finally` restore every model and scrub it (the log
    line `qc.speed: liger residue scrubbed: <n> modules` when the scrub found something). Without `on`: yield False and
    touch nothing. An exception inside leaves the models restored."""
    if not on:
        yield False
        return
    models = list(models)
    snaps = [snapshot(m) for m in models]                 # all snapshots before any installer ran: they share the modeling module
    try:
        for m in models:
            install(m)
        yield True
    finally:
        found = 0
        for m, s in zip(models, snaps):
            restore(m, s)
            found += scrub(m, s)
        if found:
            log(f"qc.speed: liger residue scrubbed: {found} modules")


# ------------------------------------------------------------------ the probe, once per run

_verdict: tuple[bool, str] | None = None


def reset() -> None:
    """Forget the probe's verdict (a new run; the tests)."""
    global _verdict
    _verdict = None


def _train_step(block, hidden: torch.Tensor, kwargs: dict, amp: bool):
    """Forward and backward of a float32 copy of the block, as the student is trained: (output, [gradients])."""
    b = copy.deepcopy(block).float()
    for p in b.parameters():
        p.requires_grad_(True)
    out = student_forward(b, hidden, kwargs, amp).float()
    out.pow(2).mean().backward()
    return out.detach(), [p.grad for p in b.parameters()]


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).pow(2).mean() / b.float().pow(2).mean().clamp_min(1e-30))


def probe_liger(model, items: Sequence[tuple[torch.nn.Module, torch.Tensor, dict]], amp: bool) -> tuple[bool, str]:
    """Forward and backward of each (block of `model`, hidden, kwargs) without and with liger: (usable, reason).
    Usable when nothing raises, outputs and gradients are finite, every parameter gets a gradient, the installer changed
    something (a model type liger does not know is left alone by it) and the relative mse of the output stays under
    BLOCK_AMP_MAX_REL_MSE. A missing C compiler (triton) is an exception in the first liger forward, so it ends here."""
    began = time.monotonic()
    snap = snapshot(model)
    devices = sorted({h.device.index or 0 for _, h, _ in items if h.device.type == "cuda"})
    try:
        with torch.random.fork_rng(devices=devices):         # the probe draws nothing, and leaves the global generators as found
            return _probe_body(model, items, amp, snap, began)
    except Exception as e:                                 # no compiler, no triton, a kernel that does not fit: off, not an error
        return False, f"probe raised {type(e).__name__}: {str(e)[:120]}"
    finally:
        restore(model, snap)
        scrub(model, snap)
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def _shapes(hidden: torch.Tensor):
    """The batch shapes the run feeds a block: the probe's own, and FF_BLOCKAP_ROWS_PER_STEP rows (a training step and the
    gate's forward). The row length is fixed for a run, so it is the probe's."""
    yield hidden
    n = constants.FF_BLOCKAP_ROWS_PER_STEP
    if hidden.shape[0] != n:
        reps = -(-n // hidden.shape[0])
        yield hidden.repeat(reps, *([1] * (hidden.dim() - 1)))[:n]


def _probe_body(model, items, amp: bool, snap: dict, began: float) -> tuple[bool, str]:
    base = [_train_step(b, h, kw, amp) for b, h, kw in items]
    install(model)
    if not changed(model, snap):
        return False, f"liger has no kernels for model type {getattr(model.config, 'model_type', '?')}"
    worst = 0.0
    for (b, h, kw), (out0, _) in zip(items, base):
        out1, grads = _train_step(b, h, kw, amp)
        if any(g is None for g in grads):
            return False, "a parameter got no gradient under liger"
        if not (torch.isfinite(out1).all() and all(bool(torch.isfinite(g).all()) for g in grads)):
            return False, "non-finite output or gradient under liger"
        worst = max(worst, _rel(out1, out0))
        for hh in _shapes(h):                                # the regimes used after the probe: the gate's bf16 forward without grad, and a training step at the step's batch
            with torch.no_grad():
                out_g = forward(b, hh, kw, block_dtype(b, hh.dtype))
            if not bool(torch.isfinite(out_g).all()):
                return False, "non-finite output of the bf16 forward under liger"
            if hh is not h:
                out_t, grads_t = _train_step(b, hh, kw, amp)
                if any(g is None for g in grads_t) or not (torch.isfinite(out_t).all() and
                                                           all(bool(torch.isfinite(g).all()) for g in grads_t)):
                    return False, "non-finite output or gradient under liger at the step's batch"
    if worst >= constants.BLOCK_AMP_MAX_REL_MSE:
        return False, f"output differs from the plain forward: relative mse {worst:.2e}"
    return True, f"forward and backward finite on {len(items)} blocks, relative mse {worst:.2e}, probe {time.monotonic() - began:.1f}s"


def liger_on() -> bool:
    """The run's verdict as taken by `liger_usable`; False before it was taken."""
    return _verdict is not None and _verdict[0]


def window_allowed() -> bool:
    """False once the run's verdict is off (the probe said so, or the gate raised): no window is opened then. True before
    any verdict was taken, so a caller that passes its own window factory is not blocked."""
    return _verdict is None or _verdict[0]


def disable(reason: str) -> None:
    """The run's verdict becomes off for the rest of the run, with `reason`."""
    global _verdict
    _verdict = (False, reason)


def liger_usable(model, items: Sequence[tuple[torch.nn.Module, torch.Tensor, dict]], amp: bool,
                 log: Callable[[str], None]) -> bool:
    """The run's decision on liger, taken once (the first call probes and logs `qc.speed: liger on|off: <why>`, later
    calls return the same answer silently)."""
    global _verdict
    if _verdict is not None:
        return _verdict[0]
    if ablate.off("liger"):
        _verdict = (False, "ablation")
    elif not items or items[0][1].device.type != "cuda":
        _verdict = (False, "not a CUDA device")
    else:
        try:
            _installer()
        except Exception as e:                             # not installed (ImportError) or broken on import
            _verdict = (False, f"liger-kernel not usable: {type(e).__name__}")
        else:
            _verdict = probe_liger(model, items, amp)
    log(f"qc.speed: liger {'on' if _verdict[0] else 'off'}: {_verdict[1]}")
    return _verdict[0]


# ------------------------------------------------------------------ the gap gate (RESCOPE-1 5.1b)

def window_gap(student_block, q_in: torch.Tensor, rows: torch.Tensor, kwargs: dict, step_window: Callable) -> float:
    """Mean squared difference of the block's output on `rows` inside the step window vs outside it (the original
    forward), float32 differences summed in float64: the same quantity as D in the liger scan, to be compared with the
    held mse of the same block. Nothing is caught: a failing window is the caller's (`train_block` closes the gate and
    turns liger off for the run on any exception but LigerResidueError)."""
    dtype = block_dtype(student_block, q_in.dtype)
    rows_call = 4 * constants.FF_BLOCKAP_ROWS_PER_STEP
    with torch.no_grad():
        plain = [forward(student_block, q_in[rows[s:s + rows_call]], kwargs, dtype).float()
                 for s in range(0, len(rows), rows_call)]
        total, count = 0.0, 0
        with step_window():
            for s, ref in zip(range(0, len(rows), rows_call), plain):
                out = forward(student_block, q_in[rows[s:s + rows_call]], kwargs, dtype).float()
                diff = (out - ref).pow(2)
                total += float(diff.sum(dtype=torch.float64))
                count += diff.numel()
    return total / count if count else float("nan")
