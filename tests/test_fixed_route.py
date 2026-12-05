# tests/test_fixed_route.py
import json
from src.core import state, stio
from src.core.contract import QuantSpec
from src.core.modelspec import read_modelspec
from src.core.publish import verify_output
from src.fixed import export
from tests.test_contract import SPEC_W2, TARGET_FX
from tests.test_data import INSTRUCT
from tests.test_prepare import instruct_rows, make_task, run_worker

def fixed_task(tmp_path, spec, dataset=INSTRUCT, rows=instruct_rows):
    argv, env, ckpt = make_task(tmp_path, dataset, rows)
    argv[argv.index("--task-type") + 1] = "QuantFixedTask"
    argv += ["--quant-spec", json.dumps(spec)]
    argv[argv.index("--hours-to-complete") + 1] = "0.03"        # 108 s: block-AP takes a share of the budget, keep a worker run short
    env["QUANT_TARGET"] = json.dumps(TARGET_FX)
    return argv, env, ckpt

def test_worker_measures_and_publishes_the_floor(tmp_path):
    argv, env, ckpt = fixed_task(tmp_path, SPEC_W2)
    r = run_worker(argv, env); assert r.returncode == 0, r.stdout + r.stderr
    out = ckpt / "t1" / "repo-5FakeKey"
    assert "floor: cal loss" in r.stdout and "(r_cal " in r.stdout
    assert verify_output(out, "t1", "fixed", None) is None
    st = state.read(ckpt / "_scratch" / "t1")
    assert st["published"]["note"] in ("floor-measured", "blockap") and 0.5 < st["published"]["score"] < 2.0
    ms = read_modelspec(tmp_path / "cache" / "models" / "abc123")
    header = stio.read_header(out / "model.safetensors")
    spec = QuantSpec(2, 64, False, "bf16", "bfloat16", "bfloat16", False)
    assert {k: (v["dtype"], tuple(v["shape"])) for k, v in header.items()} == export.expected_fixed_tensors(ms, spec)

def test_second_run_does_not_republish_a_worse_or_equal_result(tmp_path):
    argv, env, ckpt = fixed_task(tmp_path, SPEC_W2)
    assert run_worker(argv, env).returncode == 0
    first = state.read(ckpt / "_scratch" / "t1")["published"]
    r = run_worker(argv, env)
    assert r.returncode == 0 and state.read(ckpt / "_scratch" / "t1")["published"]["score"] <= first["score"] and "not published" in r.stdout

def test_worker_runs_blockap_when_the_train_split_is_large_enough(tmp_path):
    def rows(n, offset=0): return instruct_rows(n * 8 if n == 300 else n, offset)       # 2400 train rows, calibration unchanged
    argv, env, ckpt = fixed_task(tmp_path, SPEC_W2, rows=rows)
    argv[argv.index("--hours-to-complete") + 1] = "0.04"                                # 144 s: room for a short block-AP
    r = run_worker(argv, env); assert r.returncode == 0, r.stdout + r.stderr
    text = r.stdout
    for needle in ("block-ap: activation budget", "block-ap: lr probe on layer 1", "block-ap layer 1/2: mse", "after block-ap: cal loss"):
        assert needle in text, (needle, text)
    assert "block-ap skipped" not in text
    st = state.read(ckpt / "_scratch" / "t1")
    assert st["published"]["note"] in ("floor-measured", "blockap")
    assert verify_output(ckpt / "t1" / "repo-5FakeKey", "t1", "fixed", None) is None

def test_worker_runs_the_whole_fixed_route(tmp_path, monkeypatch, capsys):
    import json as _json
    from src import worker
    from src.core import constants
    def rows(n, offset=0): return instruct_rows(n * 8 if n == 300 else n, offset)       # 2400 train rows
    argv, env, ckpt = fixed_task(tmp_path, SPEC_W2, rows=rows)
    argv[argv.index("--hours-to-complete") + 1] = "0.04"                                # 144 s, 84 before the reserve is reached
    for k, v in env.items(): monkeypatch.setenv(k, v)
    monkeypatch.setattr(constants, "BLOCKAP_MAX_STEPS", 100); monkeypatch.setattr(constants, "BLOCKAP_LR_PROBE_STEPS", 10)
    monkeypatch.setattr(constants, "E2E_EVAL_SECONDS", 5.0)                               # a short budget still holds several evaluations
    assert worker.main(argv + ["--attempt", "1"]) == 0
    text = capsys.readouterr().out
    for needle in ("floor: cal loss", "block-ap layer 1/2: mse", "after block-ap: cal loss", "e2e start: val loss",
                   "e2e end: step", "after e2e: cal loss", "done: {"):
        assert needle in text, (needle, text)
    assert "failed" not in text
    summary = _json.loads("{" + text.split("done: {", 1)[1].splitlines()[0])   # "e2e cycle 0 done: best" is an earlier "done: "
    assert set(summary) >= {"ref_cal", "floor_cal", "blockap_cal", "e2e_cal", "rho", "label_stage", "e2e_steps", "published", "seconds"}
    st = state.read(ckpt / "_scratch" / "t1")
    assert st["published"]["note"] == summary["published"] and summary["published"] in ("floor-measured", "blockap", "e2e", "e2e-average")
    assert st["published"]["score"] <= summary["floor_cal"] / summary["ref_cal"] + 1e-9
    assert verify_output(ckpt / "t1" / "repo-5FakeKey", "t1", "fixed", None) is None
    assert summary["seconds"] < 144.0

def test_a_failing_stage_is_logged_and_the_route_goes_on(tmp_path, monkeypatch, capsys):
    from src import worker
    from src.fixed import blockap
    argv, env, ckpt = fixed_task(tmp_path, SPEC_W2)
    for k, v in env.items(): monkeypatch.setenv(k, v)
    def boom(*a, **k): raise RuntimeError("boom in block-ap")
    monkeypatch.setattr(blockap, "run_blockap", boom)
    assert worker.main(argv + ["--attempt", "1"]) == 0
    text = capsys.readouterr().out
    assert "block-ap failed:" in text and "boom in block-ap" in text and "Traceback" in text and "done: {" in text
    assert verify_output(ckpt / "t1" / "repo-5FakeKey", "t1", "fixed", None) is None

def test_fixed_route_on_chat_rows_runs_the_label_stage(tmp_path, monkeypatch, capsys):
    from src import worker
    from src.core import constants
    from tests.test_data import CHAT
    from tests.test_prepare import chat_rows
    spec_w3 = {**SPEC_W2, "weight_bits": 3, "group_size": 128}                              # W3A16 asymmetric, group 128
    def rows(n, offset=0): return chat_rows(n * 8 if n == 300 else n, offset)             # 2400 train rows
    argv, env, ckpt = fixed_task(tmp_path, spec_w3, dataset=CHAT, rows=rows)
    argv[argv.index("--hours-to-complete") + 1] = "0.04"
    for k, v in env.items(): monkeypatch.setenv(k, v)
    monkeypatch.setattr(constants, "BLOCKAP_MAX_STEPS", 100); monkeypatch.setattr(constants, "BLOCKAP_LR_PROBE_STEPS", 10)
    monkeypatch.setattr(constants, "E2E_EVAL_SECONDS", 5.0)
    assert worker.main(argv + ["--attempt", "1"]) == 0
    text = capsys.readouterr().out
    assert "regime probe:" in text and "e2e start: val loss" in text and "done: {" in text and "failed" not in text
    labels_allowed = "labels allowed" in text.split("regime probe:")[1].splitlines()[0]
    assert ("e2e label stage: 1.00 label CE + 0.00 KD" in text) == labels_allowed
    assert verify_output(ckpt / "t1" / "repo-5FakeKey", "t1", "fixed", None) is None
