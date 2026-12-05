"""Check each task's output directory with the submission's own verify_output.
Run from the repository root:  PYTHONPATH=. uv run python ops/ci/verify_outputs.py <out_dir>
"""
import sys
from pathlib import Path

from src.core.publish import verify_output

bad = 0
for name, track in (("ff", "freeform"), ("fx", "fixed")):
    out = Path(sys.argv[1]) / name / "ckpt" / "t1" / "repo-5FakeKey"
    problem = verify_output(out, "t1", track, None)
    print(name, track, sorted(p.name for p in out.glob("*")), "->", "OK" if problem is None else f"PROBLEM: {problem}")
    bad += problem is not None
sys.exit(1 if bad else 0)
