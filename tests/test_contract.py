# tests/test_contract.py
import json
from pathlib import Path
import pytest
from src.core.contract import parse_task, ContractError

INSTRUCT = {"system_prompt": "", "system_format": "{system}", "field_system": None,
            "field_instruction": "instruct", "field_input": "input", "field_output": "output",
            "format": None, "no_input_format": None, "field": None}
CHAT = {"chat_template": "chatml", "chat_column": "conversations", "chat_role_field": "from",
        "chat_content_field": "value", "chat_user_reference": "user", "chat_assistant_reference": "assistant"}
SPEC_W2 = {"weight_bits": 2, "activation": "bf16", "group_size": 64, "symmetric": False,
           "scale_dtype": "bfloat16", "kv_cache_dtype": "bfloat16", "act_order": False}
TARGET_FF = {"reference_model": "org/m", "reference_loss": 0.9278116624030623, "reference_sku": "A100 SXM",
             "bar_cap": 0.04, "bar": 0.9649, "knee": 1.04, "knee_loss": 0.9649,
             "penalty_curvature": 2500.0, "cap": 1.08, "cap_loss": 1.0020}
TARGET_FX = {"reference_model": "org/m", "reference_loss": 1.79, "reference_sku": "A100 PCIe",
             "bar_cap": None, "bar": None, "knee": None, "knee_loss": None,
             "penalty_curvature": None, "cap": None, "cap_loss": None}

def argv(task_type, model="0b352e1125fc07e3", dataset_type=INSTRUCT, extra=()):
    return ["--task-id", "t1", "--model", model, "--dataset", "https://signed.example/x",
            "--dataset-type", json.dumps(dataset_type), "--task-type", task_type,
            "--file-format", "s3", "--expected-repo-name", "tournament-tourn_x-t1-5FakeKey",
            "--hours-to-complete", "0.75", *extra]

def env(target):
    return {"QUANT_TARGET": json.dumps(target),
            "QUANT_CALIBRATION_PATH": "/cache/quant_calibration_t1_5FakeKey.json"}

def test_freeform_paths_and_target():
    t = parse_task(argv("QuantFreeformTask"), env(TARGET_FF))
    assert t.track == "freeform" and t.spec is None and t.data_kind == "instruct"
    assert t.model_dir == Path("/cache/models/0b352e1125fc07e3")
    assert t.train_path == Path("/cache/datasets/t1_train_data.json")
    assert t.calibration_path == Path("/cache/quant_calibration_t1_5FakeKey.json")
    assert t.output_dir == Path("/app/checkpoints/t1/tournament-tourn_x-t1-5FakeKey")
    assert t.scratch_dir == Path("/app/checkpoints/_scratch/t1")
    assert t.hours == 0.75
    assert (t.target.knee, t.target.cap, t.target.penalty_curvature) == (1.04, 1.08, 2500.0)
    assert t.target.reference_loss == 0.9278116624030623

def test_fixed_spec_from_flag_then_env():
    a = argv("QuantFixedTask", extra=("--quant-spec", json.dumps(SPEC_W2)))
    t = parse_task(a, env(TARGET_FX))
    assert t.track == "fixed" and (t.spec.weight_bits, t.spec.group_size, t.spec.symmetric) == (2, 64, False)
    e = {**env(TARGET_FX), "QUANT_SPEC": json.dumps(SPEC_W2)}
    assert parse_task(argv("QuantFixedTask"), e).spec.group_size == 64

def test_model_id_with_slash_and_roots():
    t = parse_task(argv("QuantFreeformTask", model="org/name"), env(TARGET_FF),
                   cache_root=Path("/c"), checkpoints_root=Path("/o"))
    assert t.model_dir == Path("/c/models/org--name") and t.output_dir.parts[:2] == ("/", "o")

def test_unknown_flags_ignored_and_chat_detected():
    t = parse_task(argv("QuantFreeformTask", dataset_type=CHAT, extra=("--future-flag", "1")), env(TARGET_FF))
    assert t.data_kind == "chat"

def test_knee_falls_back_to_bar_cap():
    target = {**TARGET_FF, "knee": None}
    assert parse_task(argv("QuantFreeformTask"), env(target)).target.knee == pytest.approx(1.04)

@pytest.mark.parametrize("broken", ["no_target", "fixed_without_spec", "bad_task_type", "freeform_without_cap"])
def test_contract_errors(broken):
    a, e = argv("QuantFreeformTask"), env(TARGET_FF)
    if broken == "no_target": e.pop("QUANT_TARGET")
    if broken == "fixed_without_spec": a, e = argv("QuantFixedTask"), env(TARGET_FX)
    if broken == "bad_task_type": a = argv("InstructTextTask")
    if broken == "freeform_without_cap": e = env({**TARGET_FF, "cap": None})
    with pytest.raises(ContractError):
        parse_task(a, e)

def test_baseline_stats_loaded(tmp_path):
    p = tmp_path / "bs.json"; p.write_text(json.dumps({"device": {"train_tokens_per_sec": 4498.0}}))
    t = parse_task(argv("QuantFreeformTask"), {**env(TARGET_FF), "BASELINE_STATS_PATH": str(p)})
    assert t.baseline_stats["device"]["train_tokens_per_sec"] == 4498.0
    assert parse_task(argv("QuantFreeformTask"), env(TARGET_FF)).baseline_stats is None
