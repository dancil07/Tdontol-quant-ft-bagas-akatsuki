"""Run one task from <out>/<name>/task.json in the trainer image, the way the validator's trainer would:
no network, cache read-only at /cache, checkpoints at /app/checkpoints, a CPU quota and a memory cap.
Exit status is the container's exit status (0 is the contract).

Usage: python3 ops/ci/run_task.py [--fixed-fit] <image> <task_dir>
  --fixed-fit  the image's supervisor with ops/ci/fixed_fit_worker.py as its worker (aim exponent fixed at 2.2):
               ops/ci mounted read-only at /ci-harness, entrypoint python /ci-harness/fixed_fit_main.py. CI only.
"""
import json
import subprocess
import sys
from pathlib import Path

args = sys.argv[1:]
fixed_fit = "--fixed-fit" in args
if fixed_fit:
    args.remove("--fixed-fit")
image, base = args[0], Path(args[1]).resolve()
t = json.loads((base / "task.json").read_text())
cmd = ["docker", "run", "--rm", "--network", "none", "--cpus", "2", "--memory", "6g",
       "-v", f"{base}/cache:/cache:ro", "-v", f"{base}/ckpt:/app/checkpoints"]
if fixed_fit:
    cmd += ["-v", f"{Path(__file__).resolve().parent}:/ci-harness:ro", "--entrypoint", "python"]
for k, v in t["env"].items():
    cmd += ["-e", f"{k}={v}"]
cmd += [image, *(["/ci-harness/fixed_fit_main.py"] if fixed_fit else []), *t["argv"]]
print("running", base.name, *(["with the fixed fit"] if fixed_fit else []), flush=True)
sys.exit(subprocess.run(cmd).returncode)
