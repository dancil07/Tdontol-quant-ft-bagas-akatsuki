"""The supervisor clears a dead worker's process group before the next attempt (S12-R4)."""

import os
import sys
import time

from src import main as supervisor
from src.core.publish import verify_output
from tests.test_supervisor import cap, setup

CLEARED = "worker group cleared after exit"

CHILD_THEN_KILL = """
import os, signal, subprocess, sys
argv = sys.argv
attempt = int(argv[argv.index("--attempt") + 1])
if attempt == 1:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    open(os.environ["CHILD_PID_FILE"], "w").write(str(child.pid))
    os.kill(os.getpid(), signal.SIGKILL)
sys.exit(3)
"""

EXIT_THREE = "import sys; sys.exit(3)"


def _gone(pid: int, timeout: float = 5.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_orphaned_child_is_killed_after_the_worker_dies(tmp_path, capfd):
    argv, env, cache, ckpt, out = setup(tmp_path, "freeform")
    pid_file = tmp_path / "child.pid"
    env = {**env, "CHILD_PID_FILE": str(pid_file)}
    supervisor.run(argv, env, cache, ckpt, worker_cmd=[sys.executable, "-c", CHILD_THEN_KILL])
    log = capfd.readouterr().out
    pid = int(pid_file.read_text())
    try:
        assert _gone(pid), "the child of the dead worker is still alive"
    finally:
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass
    assert CLEARED in log


def test_exit_without_a_child_logs_no_cleared_line(tmp_path, capfd):
    argv, env, cache, ckpt, out = setup(tmp_path, "fixed")
    code = supervisor.run(argv, env, cache, ckpt, worker_cmd=[sys.executable, "-c", EXIT_THREE])
    log = capfd.readouterr().out
    assert code in (0, 1)
    assert CLEARED not in log
