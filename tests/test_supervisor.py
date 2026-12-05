import json, os, signal, subprocess, sys, threading, time
from pathlib import Path
import pytest
from src import main as supervisor
from src.core import state
from src.core.publish import Publisher, verify_output
from src.core.modelspec import read_modelspec
from tests.synth import make_model_dir
from tests.test_contract import INSTRUCT, SPEC_W2, TARGET_FF, TARGET_FX

def setup(tmp_path, track):
    cache, ckpt = tmp_path / "cache", tmp_path / "ckpt"
    make_model_dir(cache / "models" / "abc123", tied=False, store_head=True)
    (cache / "datasets").mkdir(parents=True); (cache / "datasets" / "t1_train_data.json").write_text("[]")
    cal = cache / "quant_calibration_t1_5FakeKey.json"; cal.write_text(json.dumps({"examples": []}))
    task_type = "QuantFreeformTask" if track == "freeform" else "QuantFixedTask"
    argv = ["--task-id", "t1", "--model", "abc123", "--dataset", "u", "--dataset-type", json.dumps(INSTRUCT),
            "--task-type", task_type, "--file-format", "s3", "--expected-repo-name", "repo-5FakeKey",
            "--hours-to-complete", "0.5"]
    env = {"QUANT_TARGET": json.dumps(TARGET_FF if track == "freeform" else TARGET_FX),
           "QUANT_CALIBRATION_PATH": str(cal)}
    if track == "fixed": argv += ["--quant-spec", json.dumps(SPEC_W2)]
    return argv, env, cache, ckpt, ckpt / "t1" / "repo-5FakeKey"

def cap(cache):
    return supervisor.max_output_bytes(read_modelspec(cache / "models" / "abc123"))

@pytest.mark.parametrize("track", ["freeform", "fixed"])
def test_real_worker_publishes_floor_and_exits_zero(tmp_path, track):
    argv, env, cache, ckpt, out = setup(tmp_path, track)
    assert supervisor.run(argv, env, cache, ckpt) == 0
    assert verify_output(out, "t1", track, cap(cache)) is None

def fake(mode, *extra):
    return [sys.executable, "-m", "tests.fake_worker", "--mode", mode, *extra]

def test_worker_sigkill_after_publish_exits_zero(tmp_path):
    argv, env, cache, ckpt, out = setup(tmp_path, "freeform")
    def killer():
        for _ in range(200):
            s = state.read(ckpt / "_scratch" / "t1")
            if s and s.get("published") and s.get("worker_pid"):
                os.kill(s["worker_pid"], signal.SIGKILL); return
            time.sleep(0.05)
    threading.Thread(target=killer, daemon=True).start()
    code = supervisor.run(argv, env, cache, ckpt, worker_cmd=fake("publish-then-sleep"))
    assert code == 0 and verify_output(out, "t1", "freeform", cap(cache)) is None

def test_crash_before_any_publish_runs_fallback(tmp_path):
    argv, env, cache, ckpt, out = setup(tmp_path, "fixed")
    assert supervisor.run(argv, env, cache, ckpt, worker_cmd=fake("crash-before-publish")) == 0
    assert verify_output(out, "t1", "fixed", cap(cache)) is None

def test_relaunch_when_time_allows(tmp_path):
    argv, env, cache, ckpt, out = setup(tmp_path, "freeform")
    assert supervisor.run(argv, env, cache, ckpt, worker_cmd=fake("crash-first-attempt")) == 0
    assert state.read(ckpt / "_scratch" / "t1")["attempt"] == 2

def test_exit_one_when_nothing_can_be_published(tmp_path):
    argv, env, cache, ckpt, out = setup(tmp_path, "freeform")
    for f in (cache / "models" / "abc123").iterdir(): f.unlink()
    assert supervisor.run(argv, env, cache, ckpt) == 1

def test_no_kill_during_publication(tmp_path):
    argv, env, cache, ckpt, out = setup(tmp_path, "freeform")
    # 0.0172 jam = 61,9 detik; dikurangi cadangan 60 detik, waktu keluar tiba 1,9 detik setelah mulai
    argv[argv.index("--hours-to-complete") + 1] = "0.0172"
    t0 = time.time()
    code = supervisor.run(argv, env, cache, ckpt, worker_cmd=fake("hold-lock", "--hold", "4.0"))
    waited = time.time() - t0
    assert code == 0 and verify_output(out, "t1", "freeform", cap(cache)) is None
    assert 4.0 <= waited < 15.0, waited      # pengawas menunggu kunci, tidak membunuh di tengah publikasi

def test_light_modules_do_not_import_torch():
    code = ("import sys; sys.modules['torch'] = None; sys.modules['transformers'] = None; "
            "import src.main, src.core.contract, src.core.clock, src.core.publish, src.core.state, "
            "src.core.stio, src.core.modelspec, src.fixed.export, src.fixed.floor, "
            "src.freeform.codec.lossless, src.freeform.codec.container, src.freeform.floor")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# ---- tests added beyond the plan's brief

_BLOCKED_FALLBACK = (
    "import sys, json; "
    "sys.modules['torch'] = sys.modules['transformers'] = sys.modules['safetensors'] = None; "
    "from pathlib import Path; from src import main; from src.core.contract import parse_task; "
    "from src.core.publish import verify_output; from src.core.modelspec import read_modelspec; "
    "argv, env, cache, ckpt = json.loads(sys.argv[1]), json.loads(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]); "
    "task = parse_task(argv, env, cache, ckpt); main.fallback(task); "
    "cap = main.max_output_bytes(read_modelspec(task.model_dir)); "
    "sys.exit(0 if verify_output(task.output_dir, task.task_id, task.track, cap) is None else 1)")

@pytest.mark.parametrize("track", ["freeform", "fixed"])
def test_fallback_works_with_torch_blocked(tmp_path, track):
    argv, env, cache, ckpt, out = setup(tmp_path, track)
    r = subprocess.run([sys.executable, "-c", _BLOCKED_FALLBACK, json.dumps(argv), json.dumps(env),
                        str(cache), str(ckpt)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert verify_output(out, "t1", track, cap(cache)) is None

def test_run_never_raises_when_the_worker_cannot_start(tmp_path):
    argv, env, cache, ckpt, out = setup(tmp_path, "freeform")
    pub = Publisher(out, ckpt / "_scratch" / "t1", "t1", "freeform", None)
    src = tmp_path / "p.bin"; src.write_bytes(b"x" * 100)
    pub.publish_freeform({"w-0001.bin": src}, 1.0, "pre")
    bad = ["/nonexistent/worker-binary"]
    assert supervisor.run(argv, env, cache, ckpt, worker_cmd=bad) == 0      # valid output exists
    argv2, env2, cache2, ckpt2, out2 = setup(tmp_path / "b", "freeform")
    for f in (cache2 / "models" / "abc123").iterdir(): f.unlink()
    assert supervisor.run(argv2, env2, cache2, ckpt2, worker_cmd=bad) == 1  # nothing can be published

def test_relaunched_real_worker_does_not_publish_a_second_floor(tmp_path):
    argv, env, cache, ckpt, out = setup(tmp_path, "freeform")
    def worker(attempt):
        return subprocess.run([sys.executable, "-m", "src.worker", *argv, "--started-at", str(time.time()),
                               "--attempt", str(attempt), "--cache-root", str(cache),
                               "--checkpoints-root", str(ckpt)],
                              env={**os.environ, **env}, capture_output=True, text=True)
    first = worker(1); assert first.returncode == 0, first.stdout + first.stderr
    names = sorted(p.name for p in out.iterdir())
    manifest = (out / "quant_manifest.json").read_bytes()
    second = worker(2); assert second.returncode == 0, second.stdout + second.stderr
    assert sorted(p.name for p in out.iterdir()) == names
    assert (out / "quant_manifest.json").read_bytes() == manifest
    assert "skipped" in second.stdout and "skipped" not in first.stdout
    assert state.read(ckpt / "_scratch" / "t1")["attempt"] == 2


# ---- fix round 1

def test_fallback_runs_after_the_kill_at_exit_time(tmp_path, capfd):
    argv, env, cache, ckpt, out = setup(tmp_path, "fixed")
    argv[argv.index("--hours-to-complete") + 1] = "0.0172"      # exit time 1.9 s after the start
    code = supervisor.run(argv, env, cache, ckpt, worker_cmd=fake("sleep-forever"))
    log = capfd.readouterr().out
    assert code == 0 and verify_output(out, "t1", "fixed", cap(cache)) is None
    assert "killing the worker" in log and "fallback start" in log
    assert log.index("killing the worker") < log.index("fallback start")

class _BrokenStdout:
    def write(self, *_): raise BrokenPipeError("broken pipe")
    def flush(self): raise BrokenPipeError("broken pipe")

def test_broken_stdout_does_not_change_the_verdict(tmp_path):
    argv, env, cache, ckpt, out = setup(tmp_path, "freeform")
    real = sys.stdout
    sys.stdout = _BrokenStdout()
    try:
        code = supervisor.run(argv, env, cache, ckpt, worker_cmd=fake("crash-first-attempt"))
    finally:
        sys.stdout = real
    assert code == 0 and verify_output(out, "t1", "freeform", cap(cache)) is None

def test_internal_error_still_ends_with_the_final_check(tmp_path, monkeypatch):
    argv, env, cache, ckpt, out = setup(tmp_path, "freeform")
    pub = Publisher(out, ckpt / "_scratch" / "t1", "t1", "freeform", None)
    src = tmp_path / "p.bin"; src.write_bytes(b"x" * 100)
    pub.publish_freeform({"w-0001.bin": src}, 1.0, "pre")
    def boom(*a, **k): raise RuntimeError("clock broke")
    monkeypatch.setattr(supervisor, "Clock", boom)
    assert supervisor.run(argv, env, cache, ckpt) == 0

def test_flag_without_value_returns_one_and_does_not_exit(tmp_path):
    argv, env, cache, ckpt, out = setup(tmp_path, "freeform")
    assert supervisor.run([*argv, "--cache-root"], env, cache, ckpt) == 1
