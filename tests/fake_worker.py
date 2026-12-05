"""Stand-in worker for the supervisor tests: python -m tests.fake_worker --mode MODE [worker arguments]."""

import argparse
import os
import sys
import time
from pathlib import Path

from src.core import state
from src.core.contract import parse_task
from src.core.publish import Publisher


def publish_small(task, publisher) -> None:
    task.scratch_dir.mkdir(parents=True, exist_ok=True)
    src = task.scratch_dir / f"fake-{os.getpid()}.tmp-src"
    src.write_bytes(os.urandom(256))
    publisher.publish_freeform({publisher.next_freeform_name(): src}, 1.0, "fake")


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--mode", required=True,
                   choices=["publish-then-sleep", "crash-before-publish", "crash-first-attempt", "hold-lock", "sleep-forever"])
    p.add_argument("--hold", type=float, default=0.0)
    p.add_argument("--started-at", type=float)
    p.add_argument("--attempt", type=int, default=1)
    p.add_argument("--cache-root", default="/cache")
    p.add_argument("--checkpoints-root", default="/app/checkpoints")
    args, _ = p.parse_known_args(argv)
    task = parse_task(argv, os.environ, Path(args.cache_root), Path(args.checkpoints_root))
    state.write(task.scratch_dir, {"worker_pid": os.getpid(), "attempt": args.attempt})
    publisher = Publisher(task.output_dir, task.scratch_dir, task.task_id, task.track, None)

    if args.mode == "sleep-forever":
        time.sleep(60)
        return 0
    if args.mode == "crash-before-publish":
        return 3
    if args.mode == "crash-first-attempt":
        if args.attempt == 1:
            return 3
        publish_small(task, publisher)
        return 0
    if args.mode == "publish-then-sleep":
        if args.attempt > 1:
            return 0
        publish_small(task, publisher)
        time.sleep(60)
        return 0
    if args.mode == "hold-lock":
        # The publisher takes the lock itself; hold it from inside a real publication.
        publisher._step = lambda step: time.sleep(args.hold) if step == "payload-renamed" else None
        publish_small(task, publisher)
        time.sleep(60)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
