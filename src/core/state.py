"""Small JSON state file in the scratch directory, shared by the worker and the publisher."""

import fcntl
import json
import os
from pathlib import Path

STATE_NAME = "state.json"
_STATE_LOCK_NAME = "state.lock"


def read(scratch_dir: Path) -> dict | None:
    """The stored state, or None when there is no state file or it cannot be parsed."""
    try:
        data = json.loads((Path(scratch_dir) / STATE_NAME).read_bytes())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def write(scratch_dir: Path, data: dict) -> None:
    """Merge `data` into the stored state by top-level key and replace the file atomically."""
    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    with open(scratch_dir / _STATE_LOCK_NAME, "a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # serialise read-modify-write between writers
        merged = dict(read(scratch_dir) or {})
        merged.update(data)
        tmp = scratch_dir / f"{STATE_NAME}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            f.write(json.dumps(merged, sort_keys=True).encode())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, scratch_dir / STATE_NAME)
