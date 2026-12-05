"""Run one task from <out>/<name>/task.json in the trainer image, the way the validator's trainer would:
no network, cache read-only at /cache, checkpoints at /app/checkpoints, a CPU quota and a memory cap.
Exit status is the container's exit status (0 is the contract).

Usage: python3 ops/ci/run_task.py <image> <task_dir>
"""
import json
import subprocess
import sys
from pathlib import Path

image, base = sys.argv[1], Path(sys.argv[2]).resolve()
t = json.loads((base / "task.json").read_text())
cmd = ["docker", "run", "--rm", "--network", "none", "--cpus", "2", "--memory", "6g",
       "-v", f"{base}/cache:/cache:ro", "-v", f"{base}/ckpt:/app/checkpoints"]
for k, v in t["env"].items():
    cmd += ["-e", f"{k}={v}"]
cmd += [image, *t["argv"]]
print("running", base.name, flush=True)
sys.exit(subprocess.run(cmd).returncode)
