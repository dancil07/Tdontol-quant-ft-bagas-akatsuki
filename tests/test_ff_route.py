# tests/test_ff_route.py
import subprocess, sys
from src.core import state
from src.core.publish import verify_output
from tests.test_data import INSTRUCT
from tests.test_prepare import instruct_rows, make_task, run_worker

def test_worker_publishes_a_coded_artifact(tmp_path):
    argv, env, ckpt = make_task(tmp_path, INSTRUCT, instruct_rows)
    r = run_worker(argv, env); assert r.returncode == 0, r.stdout + r.stderr
    out = ckpt / "t1" / "repo-5FakeKey"; text = r.stdout
    for needle in ("qc.sequential: layer 1/2 quantised", "qc.sequential: layer 2/2 quantised", "qc.freeform: hessians collected in",
                   "qc.sequential: true Fisher (sampled labels, per token) over", "qc.freeform: column steps: (diag H / mean)^-COL_POWER",
                   "qc.freeform: gptq c=", "linear rows at the ceiling (kmax 3)", "side info", "qc: published coded artifact:",
                   "qc: final: c="):
        assert needle in text, (needle, text)
    assert text.index("floor published") < text.index("qc.sequential: layer 1/2 quantised")
    assert verify_output(out, "t1", "freeform", None) is None
    st = state.read(ckpt / "_scratch" / "t1")
    assert st["published"]["note"].startswith("gptq") and st["gptq"]["bytes"] > 0
    payloads = list(out.glob("*.bin")); assert len(payloads) == 1
    source = sum(f.stat().st_size for f in (tmp_path / "cache" / "models" / "abc123").glob("*.safetensors"))
    assert payloads[0].stat().st_size < 0.6 * source and payloads[0].stat().st_size == st["gptq"]["bytes"]
    assert subprocess.run([sys.executable, "decoder/decode.py", str(out), str(tmp_path / "dec")]).returncode == 0
    assert not list((ckpt / "_scratch" / "t1").glob("ff-*"))

def test_too_little_data_keeps_the_floor(tmp_path):
    argv, env, ckpt = make_task(tmp_path, INSTRUCT, lambda n, offset=0: instruct_rows(min(n, 3), offset))
    r = run_worker(argv, env); assert r.returncode == 0, r.stdout + r.stderr
    assert "qc.freeform: stage not run" in r.stdout and "qc: published coded artifact" not in r.stdout
    out = ckpt / "t1" / "repo-5FakeKey"
    assert verify_output(out, "t1", "freeform", None) is None
    assert state.read(ckpt / "_scratch" / "t1")["published"]["note"] == "floor"

def test_a_failing_stage_keeps_the_floor(tmp_path, monkeypatch, capsys):
    from src import worker
    from src.freeform import route
    argv, env, ckpt = make_task(tmp_path, INSTRUCT, instruct_rows)
    for k, v in env.items(): monkeypatch.setenv(k, v)
    def boom(*a, **k): raise RuntimeError("boom in the stage")
    monkeypatch.setattr(route, "run_stages", boom)
    assert worker.main(argv + ["--attempt", "1"]) == 0
    text = capsys.readouterr().out
    assert "stage failed" in text and "boom in the stage" in text
    assert verify_output(ckpt / "t1" / "repo-5FakeKey", "t1", "freeform", None) is None

def test_worker_skips_the_rounds_outside_the_memorised_regime(tmp_path):
    argv, env, ckpt = make_task(tmp_path, INSTRUCT, instruct_rows)
    r = run_worker(argv, env); assert r.returncode == 0, r.stdout + r.stderr
    assert "qc.freeform: block-ap skipped" in r.stdout and "qc.freeform: block-ap round" not in r.stdout
    assert state.read(ckpt / "_scratch" / "t1")["published"]["note"].startswith("gptq")

def test_worker_runs_blockap_rounds_in_the_memorised_regime(tmp_path, monkeypatch, capsys):
    from src import worker
    from src.core import constants, probes
    def rows(n, offset=0): return instruct_rows(n * 8 if n == 300 else n, offset)       # 2400 train rows: enough sequences for a round
    argv, env, ckpt = make_task(tmp_path, INSTRUCT, rows)
    argv[argv.index("--hours-to-complete") + 1] = "0.05"
    for k, v in env.items(): monkeypatch.setenv(k, v)
    monkeypatch.setattr(probes, "regime", lambda *a, **k: probes.Regime(0.5, 0.5, True))                          # memorised
    monkeypatch.setattr(probes, "template_probe", lambda *a, **k: probes.TemplateProbe(0.0, 0.0, 1.0, 0.0, False))  # not a template
    monkeypatch.setattr(constants, "FF_BLOCKAP_MAX_STEPS", 40); monkeypatch.setattr(constants, "FF_BLOCKAP_LR_PROBE_STEPS", 8)
    monkeypatch.setattr(constants, "FF_ROUND_MAX", 2)
    assert worker.main(argv + ["--attempt", "1"]) == 0
    text = capsys.readouterr().out
    for needle in ("qc.freeform: gptq c=", "qc.freeform: block-ap lr", "qc.freeform: block-ap round 1 at c=",
                   "ff block-ap layer 1/2: held mse", "qc: final: c="):
        assert needle in text, (needle, text)
    assert "stage failed" not in text
    st = state.read(ckpt / "_scratch" / "t1")
    assert st["published"]["note"].startswith(("gptq", "blockap"))
    assert verify_output(ckpt / "t1" / "repo-5FakeKey", "t1", "freeform", None) is None

def test_worker_on_chat_rows_skips_template_fit_and_distillation_when_rows_are_few(tmp_path):
    from tests.test_data import CHAT
    from tests.test_prepare import chat_rows
    argv, env, ckpt = make_task(tmp_path, CHAT, chat_rows)
    r = run_worker(argv, env); assert r.returncode == 0, r.stdout + r.stderr
    assert "template probe" in r.stdout and "kd skipped" in r.stdout, r.stdout
    assert state.read(ckpt / "_scratch" / "t1")["published"]["note"].startswith("gptq")
    assert verify_output(ckpt / "t1" / "repo-5FakeKey", "t1", "freeform", None) is None

def test_worker_runs_scale_distillation_on_enough_chat_rows(tmp_path, monkeypatch, capsys):
    from src import worker
    from tests.test_data import CHAT
    from tests.test_prepare import chat_rows
    def rows(n, offset=0): return chat_rows(n * 8 if n == 300 else n, offset)             # 2400 train rows
    argv, env, ckpt = make_task(tmp_path, CHAT, rows)
    argv[argv.index("--hours-to-complete") + 1] = "0.04"
    for k, v in env.items(): monkeypatch.setenv(k, v)
    assert worker.main(argv + ["--attempt", "1"]) == 0
    text = capsys.readouterr().out
    assert "qc: kd:" in text and "kd snapshot at step 0:" in text, text
    assert state.read(ckpt / "_scratch" / "t1")["published"]["note"].startswith(("gptq", "kd"))
    assert verify_output(ckpt / "t1" / "repo-5FakeKey", "t1", "freeform", None) is None
