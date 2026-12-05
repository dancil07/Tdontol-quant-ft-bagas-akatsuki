"""Build two tiny tasks (one freeform, one fixed W2A16_ASYM_G64) with the repository's own test helpers, laid out the
way the validator's trainer mounts a job: <out>/<name>/cache (read-only at /cache) and <out>/<name>/ckpt
(read-write at /app/checkpoints). Writes <out>/<name>/task.json with the in-container argv and environment.

Run from the repository root:  PYTHONPATH=. uv run python ops/ci/make_tasks.py <out_dir>
"""
import json
import os
import sys
from pathlib import Path

from tests.test_contract import SPEC_W2, TARGET_FX
from tests.test_data import INSTRUCT
from tests.test_fixed_route import fixed_task
from tests.test_prepare import instruct_rows, make_task

HOURS = "0.05"
DROP = {"--cache-root", "--checkpoints-root"}
KEEP_ENV = ("QUANT_TARGET", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def container_form(argv, env):
    out, skip = [], False
    for a in argv:
        if skip:
            skip = False
        elif a in DROP:
            skip = True
        else:
            out.append(a)
    out[out.index("--hours-to-complete") + 1] = HOURS
    cal = os.path.basename(env["QUANT_CALIBRATION_PATH"])
    cenv = {k: env[k] for k in KEEP_ENV if k in env}
    cenv["QUANT_CALIBRATION_PATH"] = f"/cache/{cal}"
    return out, cenv


def build(base: Path, maker):
    base.mkdir(parents=True, exist_ok=True)
    argv, env, _ckpt = maker(base)
    (base / "ckpt").mkdir(exist_ok=True)
    os.chmod(base / "ckpt", 0o777)
    cargv, cenv = container_form(argv, env)
    (base / "task.json").write_text(json.dumps({"argv": cargv, "env": cenv, "model_dir": str(base / "cache" / "models" / "abc123")}))


def main():
    out = Path(sys.argv[1]).resolve()
    build(out / "ff", lambda p: make_task(p, INSTRUCT, instruct_rows))
    build(out / "fx", lambda p: fixed_task(p, SPEC_W2))
    print("tasks written under", out)


main()
