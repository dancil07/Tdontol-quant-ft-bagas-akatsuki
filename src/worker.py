"""The real work, run by the supervisor in a child process: publish the floor, then prepare (data, loss, probes)."""

import argparse
import dataclasses
import os
import sys
import time
import traceback
from pathlib import Path

from src.core import ablate, cpu, resources, state
from src.core.clock import Clock
from src.core.contract import parse_task
from src.core.modelspec import read_modelspec
from src.core.publish import Publisher
from src.main import max_output_bytes


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse must not call sys.exit
        raise ValueError(message)


def _parser() -> argparse.ArgumentParser:
    p = _Parser(add_help=False, allow_abbrev=False)
    p.add_argument("--started-at", type=float)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--cache-root", default="/cache")
    p.add_argument("--checkpoints-root", default="/app/checkpoints")
    return p


def _raise_oom_score() -> None:
    """Make this process the kernel's first OOM victim, so the supervisor (process 1) survives."""
    try:
        with open("/proc/self/oom_score_adj", "w") as f:
            f.write("1000")
    except Exception:
        pass


def _logger(clock):
    def log(line: str) -> None:
        print(f"[worker {clock.elapsed():.1f}s] {line}", flush=True)
    return log


def _prepare(task, ms, clock):
    """The preparation stage. It runs after the floor, so any failure here is logged and the worker still succeeds.
    Returns the Prepared object, or None on failure."""
    log = _logger(clock)
    try:
        from src.core import prepare  # heavy imports (torch, transformers) only after the floor is published
        prepared = prepare.prepare(task, ms, clock, log)
        state.write(task.scratch_dir, {"traits": dataclasses.asdict(prepared.traits)})
        return prepared
    except Exception:
        log(f"prepare failed:\n{traceback.format_exc()}")
        return None


def _resources_line() -> str:
    """What the worker sees of the container: usable CPUs, the CPU quota, the RAM limit and use, the GPUs."""
    quota = cpu.cgroup_cpu_quota()
    used = resources.ram_used_bytes()
    try:
        gpus = resources.gpu_count()
    except Exception:
        gpus = 0
    return (f"resources: {cpu.usable_cpus()} CPUs ({cpu._mask_cpus()} in the mask, "
            f"quota {'none' if quota is None else f'{quota:.2f}'}), RAM limit {resources.ram_limit_bytes() / 1e9:.1f} GB, "
            f"{'unknown' if used is None else f'{used / 1e9:.1f} GB'} in use, {gpus} GPU(s)")


def main(argv: list[str]) -> int:
    begin = time.time()
    clock = None
    try:
        args, _ = _parser().parse_known_args(argv)
        task = parse_task(argv, os.environ, Path(args.cache_root), Path(args.checkpoints_root))
        clock = Clock(task.hours, started_at=args.started_at)
        _raise_oom_score()
        state.write(task.scratch_dir, {"worker_pid": os.getpid(), "attempt": args.attempt})
        print(f"[worker {clock.elapsed():.1f}s] attempt {args.attempt}, task {task.task_id}, track {task.track}",
              flush=True)
        print(f"[worker {clock.elapsed():.1f}s] {_resources_line()}", flush=True)
        for line in ablate.describe():
            print(f"[worker {clock.elapsed():.1f}s] {line}", flush=True)
        ms = read_modelspec(task.model_dir)
        publisher = Publisher(task.output_dir, task.scratch_dir, task.task_id, task.track, max_output_bytes(ms))
        if task.track == "fixed":
            from src.fixed import route
        else:
            from src.freeform import route
        route.run_floor(task, ms, publisher, clock)
        prepared = _prepare(task, ms, clock)
        log = _logger(clock)
        if task.track == "fixed" and prepared is None:
            log("fixed stages skipped: no preparation")
        else:
            try:
                route.run_stages(task, ms, publisher, clock, prepared, log)
            except Exception:
                log(f"stage failed:\n{traceback.format_exc()}")
        print(f"[worker {clock.elapsed():.1f}s] done", flush=True)
        return 0
    except Exception:
        elapsed = clock.elapsed() if clock else time.time() - begin
        print(f"[worker {elapsed:.1f}s] failed:\n{traceback.format_exc()}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
