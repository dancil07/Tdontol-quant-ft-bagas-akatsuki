import re
from tests.test_data import INSTRUCT
from tests.test_prepare import instruct_rows, make_task, run_worker


def test_the_worker_logs_the_resources_it_sees(tmp_path):
    argv, env, ckpt = make_task(tmp_path, INSTRUCT, instruct_rows)
    r = run_worker(argv, env); assert r.returncode == 0, r.stdout + r.stderr
    lines = [l for l in r.stdout.splitlines() if "resources:" in l]
    assert len(lines) == 1, r.stdout
    assert re.search(r"resources: \d+ CPUs \(\d+ in the mask, quota (none|\d+\.\d+)\), RAM limit \d+\.\d GB, "
                     r"(unknown|\d+\.\d GB) in use, \d+ GPU\(s\)$", lines[0]), lines[0]
    assert not any(w in lines[0] for w in ("skipped", "failed", "error"))
