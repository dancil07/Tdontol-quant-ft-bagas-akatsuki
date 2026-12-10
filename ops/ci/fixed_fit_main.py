"""The supervisor of src/main.py with ops/ci/fixed_fit_worker.py as its worker (CI and the CPU gates only, never a
pod). The image runs it as `python /ci-harness/fixed_fit_main.py <argv>` from /app (ops/ci/run_task.py --fixed-fit).
"""
import os
import sys

sys.path.insert(0, os.getcwd())

import src.main  # noqa: E402

WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixed_fit_worker.py")

if __name__ == "__main__":
    sys.exit(src.main.run(sys.argv[1:], os.environ, worker_cmd=[sys.executable, WORKER]))
