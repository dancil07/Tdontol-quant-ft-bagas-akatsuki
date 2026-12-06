"""Kernel switches of block-wise training that need an optional package: C5 liger-kernel (a window in which the block
modules run liger's rope, rms norm and swiglu) and C6 bitsandbytes (8-bit AdamW). Both are lab switches (`liger`,
`adamw8bit`), both are off with a reason when the package is missing, the device is not CUDA, or a probe fails; none
branches on a model name. The window never leaves anything behind: the model is restored from a snapshot taken before the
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
from src.core.blocktrain import student_forward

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
        raise RuntimeError("liger window: the model still differs from its snapshot after restore and scrub")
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
    try:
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
        if worst >= constants.BLOCK_AMP_MAX_REL_MSE:
            return False, f"output differs from the plain forward: relative mse {worst:.2e}"
        return True, f"forward and backward finite on {len(items)} blocks, relative mse {worst:.2e}, probe {time.monotonic() - began:.1f}s"
    except Exception as e:                                 # no compiler, no triton, a kernel that does not fit: off, not an error
        return False, f"probe raised {type(e).__name__}: {str(e)[:120]}"
    finally:
        restore(model, snap)
        scrub(model, snap)
        if torch.cuda.is_available():
            torch.cuda.synchronize()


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


# ------------------------------------------------------------------ C6: 8-bit AdamW

def adamw8bit(params, lr: float) -> tuple[torch.optim.Optimizer | None, str]:
    """bitsandbytes AdamW8bit without weight decay on CUDA parameters; (None, why not) when the lab switch is off, the
    parameters are not on CUDA, the package is missing or the construction fails. Parameters under 4096 elements keep
    32-bit state inside bitsandbytes itself."""
    params = list(params)
    if ablate.off("adamw8bit"):
        return None, "ablation"
    if not params or params[0].device.type != "cuda":
        return None, "not a CUDA device"
    try:
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=0.0), ""
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:100]}"


def log_adamw8bit(dev: torch.device, log: Callable[[str], None]) -> bool:
    """`qc.speed: adamw8bit on|off: <why>`, once per run: builds the optimizer on a one-parameter probe and steps it."""
    if dev.type == "cuda" and not ablate.off("adamw8bit"):
        probe = torch.nn.Parameter(torch.zeros(8192, device=dev))
        probe.grad = torch.zeros_like(probe)
        opt, why = adamw8bit([probe], 1e-3)
        if opt is not None:
            try:
                opt.step()
            except Exception as e:
                opt, why = None, f"step raised {type(e).__name__}: {str(e)[:100]}"
        if opt is not None:
            log("qc.speed: adamw8bit on: bitsandbytes AdamW8bit built and stepped on CUDA")
            return True
        log(f"qc.speed: adamw8bit off: {why}")
        return False
    log(f"qc.speed: adamw8bit off: {'ablation' if ablate.off('adamw8bit') else 'not a CUDA device'}")
    return False
