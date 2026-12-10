"""Check each task's output directory with the submission's own verify_output.
Every <out_dir>/<name>/task.json that make_tasks.py wrote is checked, with the track it names.
Run from the repository root:  PYTHONPATH=. uv run python ops/ci/verify_outputs.py <out_dir>
"""
import json
import sys
from pathlib import Path

from src.core.publish import verify_output

bad = checked = 0
for task_file in sorted(Path(sys.argv[1]).glob("*/task.json")):
    name, track = task_file.parent.name, json.loads(task_file.read_text())["track"]
    out = task_file.parent / "ckpt" / "t1" / "repo-5FakeKey"
    problem = verify_output(out, "t1", track, None)
    print(name, track, sorted(p.name for p in out.glob("*")), "->", "OK" if problem is None else f"PROBLEM: {problem}")
    bad += problem is not None
    checked += 1
print(f"{checked} task outputs checked, {bad} with a problem")
sys.exit(1 if bad or not checked else 0)
