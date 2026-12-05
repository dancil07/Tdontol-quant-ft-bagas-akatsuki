# tests/test_prepare.py
import json, subprocess, sys
import torch
from src.core import state
from src.core.data import TokenizeStats, tokenize_rows
from src.core.loss import example_losses
from src.core.model import load_model
from src.core.publish import verify_output
from src.core.tokenizer import TaskTokenizer
from tests.synth import make_model_dir
from tests.synth_hf import make_hf_model_dir
from tests.test_contract import TARGET_FF
from tests.test_data import CHAT, INSTRUCT

WORDS = "hello world good day say be brief one two three four five six seven eight nine ten yes no".split()

def instruct_rows(n, offset=0):
    return [{"instruct": " ".join(WORDS[(i + offset + j) % len(WORDS)] for j in range(4)),
             "output": " ".join(WORDS[(3 * i + offset + j) % len(WORDS)] for j in range(5))} for i in range(n)]

def chat_rows(n, offset=0):
    return [{"conversations": [{"from": "human", "value": r["instruct"]}, {"from": "gpt", "value": r["output"]}]} for r in instruct_rows(n, offset)]

def make_task(tmp_path, dataset_type, rows_fn, model_dir=None):
    cache, ckpt = tmp_path / "cache", tmp_path / "ckpt"
    model = model_dir or make_hf_model_dir(cache / "models" / "abc123", hidden=128)
    (cache / "datasets").mkdir(parents=True, exist_ok=True)
    (cache / "datasets" / "t1_train_data.json").write_text(json.dumps(rows_fn(300)))
    cal_file = cache / "quant_calibration_t1_5FakeKey.json"
    if model_dir is None:
        tok = TaskTokenizer(model); exs = list(tokenize_rows(rows_fn(120, offset=7), dataset_type, tok, tok.max_sequence_len()))
        losses = example_losses(load_model(model, "cpu"), exs, "cpu", 2048)
        cal_file.write_text(json.dumps({"task_id": "t1", "eval_set_fingerprint": "f", "reference_model": "org/m",
            "reference_loss": float(losses.mean()), "reference_sku": "cpu",
            "examples": [{"input_ids": list(e.input_ids), "labels": list(e.labels), "reference_loss": float(l)} for e, l in zip(exs, losses)]}))
    else:
        cal_file.write_text(json.dumps({"examples": []}))
    argv = ["--task-id", "t1", "--model", "abc123", "--dataset", "u", "--dataset-type", json.dumps(dataset_type),
            "--task-type", "QuantFreeformTask", "--file-format", "s3", "--expected-repo-name", "repo-5FakeKey",
            "--hours-to-complete", "0.5", "--cache-root", str(cache), "--checkpoints-root", str(ckpt)]
    env = {"QUANT_TARGET": json.dumps(TARGET_FF), "QUANT_CALIBRATION_PATH": str(cal_file), "PATH": "/usr/bin:/bin",
           "HOME": str(tmp_path), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    return argv, env, ckpt

def run_worker(argv, env):
    return subprocess.run([sys.executable, "-m", "src.worker", *argv, "--attempt", "1"], env=env, capture_output=True, text=True)

def test_worker_prints_the_probe_lines_and_stores_traits(tmp_path):
    for kind, dataset_type, rows_fn in (("instruct", INSTRUCT, instruct_rows), ("chat", CHAT, chat_rows)):
        argv, env, ckpt = make_task(tmp_path / kind, dataset_type, rows_fn)
        r = run_worker(argv, env); assert r.returncode == 0, r.stdout + r.stderr
        for needle in ("data: calibration: 120 usable rows", f"rows tokenised ({kind}) from 300", "data: format check:",
                       "reference loss: ours", "regime probe: bf16 loss on", "vocabulary ", "template probe:"):
            assert needle in r.stdout, (needle, r.stdout)
        apart = float(r.stdout.split("evaluator's")[1].split("(")[1].split("%")[0])
        assert apart < 0.5
        traits = state.read(ckpt / "_scratch" / "t1")["traits"]
        assert traits["data_kind"] == kind and traits["track"] == "freeform" and traits["tied_head"] is True
        assert verify_output(ckpt / "t1" / "repo-5FakeKey", "t1", "freeform", None) is None

def test_probe_failure_keeps_the_floor(tmp_path):
    plain = make_model_dir(tmp_path / "cache" / "models" / "abc123", tied=False, store_head=True)      # no tokenizer
    argv, env, ckpt = make_task(tmp_path, INSTRUCT, instruct_rows, model_dir=plain)
    r = run_worker(argv, env)
    assert r.returncode == 0 and "prepare failed" in r.stdout
    assert verify_output(ckpt / "t1" / "repo-5FakeKey", "t1", "freeform", None) is None

def test_floor_is_published_before_torch_is_imported(tmp_path):
    argv, env, _ = make_task(tmp_path, INSTRUCT, instruct_rows)
    out = run_worker(argv, env).stdout
    assert out.index("floor published") < out.index("data: calibration")

def test_probe_rows_are_spread_over_the_train_rows():
    from src.core import prepare
    got = prepare.probe_sample(list(range(6000)), 512)
    assert len(got) == 512 and got[0] == 0 and got[-1] >= 5980 and got == sorted(set(got))
    assert prepare.probe_sample(list(range(10)), 512) == list(range(10)) and prepare.probe_sample([], 512) == []


def test_regime_probe_divides_by_the_targets_reference_loss(tmp_path):
    import pytest
    from src.core import prepare as P
    from src.core.clock import Clock
    from src.core.contract import parse_task
    from src.core.modelspec import read_modelspec
    argv, env, ckpt = make_task(tmp_path, INSTRUCT, instruct_rows)
    target = dict(TARGET_FF); target["reference_loss"] = 7.5; env["QUANT_TARGET"] = json.dumps(target)
    task = parse_task(argv, env, tmp_path / "cache", ckpt); ms = read_modelspec(task.model_dir); lines = []
    prepared = P.prepare(task, ms, Clock(task.hours), lines.append)
    line = next(l for l in lines if l.startswith("regime probe:"))
    train = float(line.split("train rows ")[1].split(" = ")[0])
    assert prepared.regime.rho_test == pytest.approx(train / 7.5, rel=1e-3)
    assert abs(prepared.regime.rho_cal - 1.0) < 0.2 and prepared.regime.rho_test < 0.72 < prepared.regime.rho_cal
    assert f"{prepared.regime.rho_test:.3f} x the test reference" in line
