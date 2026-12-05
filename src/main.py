"""Container entrypoint: a small supervisor. It runs the real work in a child process (the worker), survives the
worker's death, and exits 0 exactly when the output directory passes the validator's check. The trainer uploads
only after exit code 0. No torch."""

import argparse
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Callable, Mapping

from src.core import constants, state
from src.core.clock import Clock
from src.core.contract import TaskSpec, parse_task
from src.core.cpu import thread_env, usable_cpus
from src.core.modelspec import ModelSpec, read_modelspec
from src.core.publish import Publisher, publication_lock, verify_output

_REPO_ROOT = Path(__file__).resolve().parents[1]
_POLL_SECONDS = 0.05


def max_output_bytes(ms: ModelSpec) -> int:
    return int(ms.bf16_bytes * constants.ARTIFACT_MAX_BYTES_MULTIPLIER)


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse must not call sys.exit
        raise ValueError(message)


def _roots(argv: list[str], cache_root: Path, checkpoints_root: Path) -> tuple[Path, Path]:
    p = _Parser(add_help=False, allow_abbrev=False)
    p.add_argument("--cache-root")
    p.add_argument("--checkpoints-root")
    args, _ = p.parse_known_args(argv)
    return (Path(args.cache_root) if args.cache_root else cache_root,
            Path(args.checkpoints_root) if args.checkpoints_root else checkpoints_root)


def fallback(task: TaskSpec) -> None:
    """Publish the floor of the task's track from the model files alone (no worker, no torch)."""
    ms = read_modelspec(task.model_dir)
    publisher = Publisher(task.output_dir, task.scratch_dir, task.task_id, task.track, max_output_bytes(ms))
    if task.track == "fixed":
        from src.fixed import floor
    else:
        from src.freeform import floor
    floor.publish_floor(task, ms, publisher)


def _fallback_main(argv: list[str], env: Mapping[str, str]) -> int:
    try:
        cache_root, checkpoints_root = _roots(argv, Path("/cache"), Path("/app/checkpoints"))
        fallback(parse_task(argv, env, cache_root, checkpoints_root))
        return 0
    except Exception:
        traceback.print_exc()
        return 1


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL the worker's whole process group, then reap the worker."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.kill()
    except OSError:
        pass
    proc.wait()


def run(argv: list[str], env: Mapping[str, str], cache_root: Path = Path("/cache"),
        checkpoints_root: Path = Path("/app/checkpoints"), worker_cmd: list[str] | None = None,
        now: Callable[[], float] = time.time) -> int:
    started = now()

    def log(msg: str) -> None:
        try:
            print(f"[sup {now() - started:.1f}s] {msg}", flush=True)
        except BaseException:  # a broken stdout must never change the verdict
            pass

    stop = {"flag": False}

    def on_signal(signum, _frame):
        stop["flag"] = True

    old_handlers = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            old_handlers[sig] = signal.signal(sig, on_signal)
        except ValueError:  # not the main thread
            pass
    task = None
    try:
        try:
            cache_root, checkpoints_root = _roots(argv, cache_root, checkpoints_root)
            task = parse_task(argv, env, cache_root, checkpoints_root)
        except Exception as e:
            log(f"cannot parse the task: {e}")
            return 1
        return _supervise(task, argv, env, cache_root, checkpoints_root, worker_cmd, now, started, log, stop)
    except Exception:  # last resort: never let an exception escape, and still end with the final check
        log("unexpected error in the supervisor:\n" + traceback.format_exc())
        return _final_verdict(task, log)
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)


def _final_verdict(task, log) -> int:
    """0 when the output passes the validator's check, else 1. Never raises."""
    if task is None:
        return 1
    try:
        try:
            max_bytes = max_output_bytes(read_modelspec(task.model_dir))
        except Exception:
            max_bytes = None
        problem = verify_output(task.output_dir, task.task_id, task.track, max_bytes)
    except Exception as e:
        problem = f"final check failed: {e}"
    log("final verdict: valid output, exit 0" if problem is None
        else f"final verdict: no valid output ({problem}), exit 1")
    return 0 if problem is None else 1


def _supervise(task, argv, env, cache_root, checkpoints_root, worker_cmd, now, started, log, stop) -> int:
    log(f"task {task.task_id} track {task.track} model {task.model_dir.name} hours {task.hours}")
    clock = Clock(task.hours, started_at=started, now=now)
    try:
        max_bytes = max_output_bytes(read_modelspec(task.model_dir))
    except Exception as e:
        log(f"cannot read the model spec, no byte cap in the final check: {e}")
        max_bytes = None

    roots = ["--cache-root", str(cache_root), "--checkpoints-root", str(checkpoints_root)]
    child_env = {**os.environ, **env}
    child_env.update(thread_env(child_env, usable_cpus()))
    if "PYTORCH_CUDA_ALLOC_CONF" in child_env:  # the worker reads it when it imports torch, so it is set here
        log(f"cuda allocator: (kept from the environment: {child_env['PYTORCH_CUDA_ALLOC_CONF']})")
    else:
        child_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        log("cuda allocator: expandable_segments:True (set by us)")
    proc = None

    def output_problem() -> str | None:
        return verify_output(task.output_dir, task.task_id, task.track, max_bytes)

    def run_fallback() -> None:
        log("fallback start (floor from the model files, in a child process)")
        try:
            code = subprocess.run([sys.executable, "-m", "src.main", "--fallback", *argv, *roots],
                                  env=child_env, cwd=_REPO_ROOT).returncode
        except Exception:
            log("fallback could not start:\n" + traceback.format_exc())
            return
        log(f"fallback finished with exit code {code}")

    try:
        attempt = 0
        while True:
            attempt += 1
            cmd = (worker_cmd or [sys.executable, "-m", "src.worker"]) + [
                *argv, "--started-at", repr(started), "--attempt", str(attempt), *roots]
            log(f"worker start, attempt {attempt}")
            try:
                proc = subprocess.Popen(cmd, env=child_env, cwd=_REPO_ROOT, start_new_session=True)
            except OSError:
                log("worker could not start:\n" + traceback.format_exc())
                if output_problem() is not None:
                    run_fallback()
                break

            while proc.poll() is None and not stop["flag"] and not clock.expired():
                time.sleep(_POLL_SECONDS)

            if proc.poll() is None:  # exit time (or a stop signal) with the worker still alive
                why = "stop signal" if stop["flag"] else "exit time"
                log(f"{why} reached with the worker alive, waiting for the publication lock "
                    f"(at most {constants.LOCK_WAIT_SECONDS:.0f}s)")
                killed = False
                try:
                    with publication_lock(task.scratch_dir, timeout=constants.LOCK_WAIT_SECONDS):
                        log("lock held, killing the worker")
                        _kill_group(proc)
                        killed = True
                except Exception as e:
                    log(f"no lock ({type(e).__name__}: {e}), killing the worker anyway")
                if not killed:
                    _kill_group(proc)
                if not stop["flag"] and output_problem() is not None:
                    # the trainer uploads a valid manifest even after the deadline kill, so trying costs nothing
                    run_fallback()
                break

            code = proc.returncode
            how = 'signal %d' % -code if code < 0 else 'code %d' % code
            log(f"worker exit {how}")
            try:
                os.killpg(proc.pid, signal.SIGKILL)     # the dead worker's children must not outlive it
                log(f"worker group cleared after exit ({how})")
            except (ProcessLookupError, PermissionError):
                pass
            if code == 0:
                problem = output_problem()
                if problem is None:
                    break
                log(f"worker exited 0 but the output is not valid ({problem}), running the fallback")
                run_fallback()
                break

            ttf = (state.read(task.scratch_dir) or {}).get("time_to_floor")
            remaining = clock.remaining()
            needed = constants.RELAUNCH_FLOOR_MULTIPLE * ttf if isinstance(ttf, (int, float)) else 0.0
            relaunch = (attempt <= constants.MAX_RELAUNCHES and remaining > needed and not stop["flag"])
            log(f"relaunch decision: {'yes' if relaunch else 'no'} (attempt {attempt}, "
                f"max relaunches {constants.MAX_RELAUNCHES}, remaining {remaining:.0f}s, "
                f"needed more than {needed:.0f}s, time_to_floor {ttf})")
            if relaunch:
                continue
            if output_problem() is not None:
                run_fallback()
            break
    except Exception:
        log("unexpected error while supervising:\n" + traceback.format_exc())
    finally:
        if proc is not None and proc.poll() is None:
            _kill_group(proc)

    try:
        problem = output_problem()
    except Exception as e:  # verify_output never raises, but the verdict must not depend on that
        problem = f"final check failed: {e}"
    if problem is None:
        log("final verdict: valid output, exit 0")
        return 0
    log(f"final verdict: no valid output ({problem}), exit 1")
    return 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fallback"]:
        sys.exit(_fallback_main(sys.argv[2:], os.environ))
    sys.exit(run(sys.argv[1:], os.environ))
