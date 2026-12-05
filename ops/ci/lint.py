"""The validator's registration lint on a checkout. Prints every violation; exit 1 when the report does not pass.
Usage: python ops/ci/lint.py <repo_dir>
"""
import sys
from pathlib import Path

from validator.tournament.registration_lint import lint_repo

report = lint_repo(Path(sys.argv[1]))
print("passed:", report.passed)
for v in report.violations:
    print("VIOLATION", v)
for f in report.large_files:
    print("LARGE FILE", f)
sys.exit(0 if report.passed else 1)
