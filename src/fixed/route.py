"""Route of the fixed track: the numpy floor, then the torch stages (so far: measure the floor). The torch imports
stay inside the functions, so the floor is published before torch is loaded."""

import json
import math
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.core import state
from src.core.publish import verify_output
from src.fixed import floor

if TYPE_CHECKING:
    import torch

    from src.core.clock import Clock
    from src.core.contract import TaskSpec
    from src.core.modelspec import ModelSpec
    from src.core.prepare import Prepared
    from src.core.publish import Publisher
    from src.fixed.quantizer import QuantLinear


#: Failures of publish_if_better since the last publication (an export exception or a failed structural/decode
#: check) before the FIXED-EXPORT-BROKEN marker is logged. Only a publication resets the count: a candidate that
#: is not finite or not better neither adds to it nor resets it.
FIXED_EXPORT_BROKEN_STREAK = 3


@dataclass
class FixedState:
    teacher: "torch.nn.Module"  # the bf16 model of Prepared, never changed
    model: "torch.nn.Module"  # second copy whose linears are QuantLinear
    quant: "dict[str, QuantLinear]"
    best_r: float
    best_note: str
    export_seconds: float = 0.0  # longest publication seen so far: export, checks and publish; the stages keep twice of it back for the exit
    check_fail_streak: int = 0  # export or check failures of publish_if_better since the last publication; see FIXED_EXPORT_BROKEN_STREAK


def run_floor(task, ms, publisher, clock) -> None:
    """Publish the floor unless the output already passes the check (a relaunched worker finds the earlier
    publication); record the seconds from the container start to the floor as time_to_floor."""
    reason = verify_output(task.output_dir, task.task_id, task.track, publisher.max_bytes)
    if reason is None:
        print(f"[worker {clock.elapsed():.1f}s] floor skipped: the output already passes the check", flush=True)
        return
    print(f"[worker {clock.elapsed():.1f}s] publishing the fixed floor", flush=True)
    floor.publish_floor(task, ms, publisher)
    state.write(task.scratch_dir, {"time_to_floor": clock.elapsed()})
    print(f"[worker {clock.elapsed():.1f}s] floor published", flush=True)


def publish_if_better(task: "TaskSpec", ms: "ModelSpec", publisher: "Publisher", state_: FixedState, r: float,
                      note: str, log: Callable[[str], None]) -> bool:
    """Export the current model to scratch, check it, and publish it when r is finite and strictly smaller than the
    published score (no published score counts as worse than anything). The scratch file is removed on every path
    that does not publish."""
    from src.fixed import checkpoint, export

    path = task.scratch_dir / "fixed-candidate.safetensors"
    task.scratch_dir.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    published = False
    def failed(problem: str) -> bool:
        state_.check_fail_streak += 1
        log(f"candidate {note} not published: {problem}")
        if state_.check_fail_streak >= FIXED_EXPORT_BROKEN_STREAK:
            log(f"FIXED-EXPORT-BROKEN: {state_.check_fail_streak} export or check failures since the last "
                f"publication, latest: {problem}")
        return False

    try:
        best = publisher.best_score()
        if not math.isfinite(r):
            log(f"candidate {note} not published: score {r} is not finite")
            return False
        if best is not None and not r < best:
            log(f"candidate {note} not published: r {r:.4f} is not better than the published {best:.4f}")
            return False
        began = time.monotonic()
        try:
            checkpoint.export_model(path, state_.model, ms, task.spec, state_.quant)
        except Exception as e:
            return failed(f"export failed: {type(e).__name__}: {e}")
        problem = export.self_check(path, ms, task.spec) or checkpoint.read_back_problem(
            path, state_.model, ms, task.spec, state_.quant)
        if problem:
            state_.export_seconds = max(state_.export_seconds, time.monotonic() - began)
            return failed(f"check failed: {problem}")
        publisher.publish_fixed(path, checkpoint.output_config(ms, task.spec), r, note)
        state_.export_seconds = max(state_.export_seconds, time.monotonic() - began)
        state_.check_fail_streak = 0
        published = True
        state_.best_r, state_.best_note = r, note
        log(f"published {note}: r {r:.4f}")
        return True
    finally:
        if not published:
            path.unlink(missing_ok=True)


def already_published(state_: FixedState, note: str) -> bool:
    """True when the stage itself published its state under `note`: its export and checks need not run again."""
    return state_.best_note == note


def _finite_or_none(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def log_memory(log: Callable[[str], None], where: str) -> None:
    """One `qc.mem: <where>: <line>` log line with the GPU memory; nothing without CUDA."""
    from src.core import resources
    line = resources.gpu_memory_line(0)
    if line is not None:
        log(f"qc.mem: {where}: {line}")


def run_stages(task: "TaskSpec", ms: "ModelSpec", publisher: "Publisher", clock: "Clock", prepared: "Prepared",
               log: Callable[[str], None]) -> FixedState:
    """Quantise a second copy of the model with the floor rule, measure it on the calibration rows and publish it
    when it is better than what is published; then train it block by block (block-AP), measure and publish again;
    then train it end to end, measure and publish again. Ends with one `done:` JSON line. prepared.model stays the
    bf16 teacher."""
    from src.core import ablate, blocktrain, constants
    from src.core import prepare as prepare_mod
    from src.core import resources
    from src.core.loss import example_losses, ratio
    from src.core.model import load_model
    from src.fixed import blockap, checkpoint, codemoves, e2e

    model = load_model(task.model_dir, prepared.device)
    quant = checkpoint.quantise_model(model, ms, task.spec)
    budget = prepare_mod.scoring_token_budget(
        prepared.tokenizer.max_sequence_len(), ms.vocab, resources.gpu_free_bytes(0))
    usable = prepared.cal_losses.double().isfinite()
    ref_cal = float(prepared.cal_losses.double()[usable].mean()) if bool(usable.any()) else math.nan
    means: dict[str, float] = {}

    def measure(label: str) -> float:
        losses = example_losses(model, list(prepared.calibration.examples), prepared.device, budget)
        r = ratio(losses, prepared.cal_losses)
        mean = float(losses[losses.isfinite()].mean()) if losses.isfinite().any() else math.nan
        stu = losses.double()[usable]
        means[label] = float(stu.mean()) if bool(stu.numel()) and bool(stu.isfinite().all()) else math.nan
        log(f"{label}: cal loss {mean:.4f} (r_cal {r.r:.4f}) at {clock.elapsed():.1f}s")
        return r.r

    r = measure("floor")
    fixed = FixedState(prepared.model, model, quant, r, "floor-measured")
    publish_if_better(task, ms, publisher, fixed, r, "floor-measured", log)

    total_codes = sum(q.codes.numel() for q in quant.values())
    largest = max(q.codes.numel() for q in quant.values())
    keep_residual = codemoves.wanted(total_codes, largest, resources.gpu_free_bytes(0))

    seq_tokens = min(constants.SEQUENCE_TOKENS, prepared.tokenizer.max_sequence_len())
    changed = True  # False only when block-AP was skipped and so left the model as measured
    began = clock.elapsed()
    log_memory(log, "before block-ap")
    try:
        if ablate.off("blockap"):
            changed = False
            log("block-ap skipped: ablation")
        else:
            changed = blockap.run_blockap(task, ms, fixed, prepared, clock, log, seq_tokens=seq_tokens,
                                          keep_residual=keep_residual) is not None
    except Exception:  # the model may be partly trained: it is measured as it is
        log(f"block-ap failed:\n{traceback.format_exc()}")
        blocktrain.release_cached(prepared.device)  # what the failed stage left must not shrink the next one
    finally:
        for q in quant.values():  # a failure must leave a model that can still be exported
            if q.mode != "frozen":
                q.freeze(None)
    blockap_s = clock.elapsed() - began
    log_memory(log, "after block-ap")
    if changed:
        r = measure("after block-ap")
        publish_if_better(task, ms, publisher, fixed, r, "blockap", log)

    report = None
    began = clock.elapsed()
    try:
        report = e2e.run_e2e(task, ms, fixed, prepared, clock, publisher, log)
    except Exception:  # run_e2e restores a plain model in its own finally
        log(f"e2e failed:\n{traceback.format_exc()}")
        blocktrain.release_cached(prepared.device)
    e2e_s = clock.elapsed() - began
    log_memory(log, "after e2e")
    if report is not None:
        r = measure("after e2e")
        note = {"best": "e2e", "average": "e2e-average"}.get(report.picked)
        if note is not None and not already_published(fixed, note):
            publish_if_better(task, ms, publisher, fixed, r, note, log)

    ran_e2e = report is not None and report.picked != "start"
    published = ((state.read(task.scratch_dir) or {}).get("published") or {}).get("note")
    summary = {
        "ref_cal": ref_cal,
        "floor_cal": means.get("floor"),
        "blockap_cal": means.get("after block-ap") if changed else None,
        "e2e_cal": means.get("after e2e") if ran_e2e else None,
        "rho": prepared.regime.rho_cal,
        "label_stage": report.label_stage if report is not None else None,
        "label_given_up": report.label_given_up if report is not None else None,
        "blockap_s": blockap_s,
        "e2e_s": e2e_s if report is not None else None,
        "e2e_steps": report.steps if report is not None else None,
        "e2e_tokens": report.tokens if report is not None else None,
        "codes_moved": report.moved_codes if report is not None else None,
        "published": published,
        "seconds": clock.elapsed(),
    }
    summary = {k: _finite_or_none(v) if isinstance(v, float) else v for k, v in summary.items()}
    log("done: " + json.dumps(summary))
    return fixed
