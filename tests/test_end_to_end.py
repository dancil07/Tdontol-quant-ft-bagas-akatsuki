# tests/test_end_to_end.py
import json, shutil, subprocess, sys
from pathlib import Path
import numpy as np, pytest, torch
from safetensors.torch import load_file
from src.core import stio
from src.core.modelspec import read_modelspec
from src.core.publish import verify_output
from src.fixed import export
from src.core.contract import QuantSpec
from tests.test_supervisor import setup, cap

def run_cli(argv, env, cache, ckpt):
    return subprocess.run([sys.executable, "-m", "src.main", *argv, "--cache-root", str(cache),
                           "--checkpoints-root", str(ckpt)], env={**env, "PATH": "/usr/bin:/bin"},
                          capture_output=True, text=True)

def test_cli_freeform_decodes_back_to_the_input(tmp_path):
    argv, env, cache, ckpt, out = setup(tmp_path, "freeform")
    r = run_cli(argv, env, cache, ckpt); assert r.returncode == 0, r.stderr
    assert verify_output(out, "t1", "freeform", cap(cache)) is None
    dec = tmp_path / "dec"; dec.mkdir()
    assert subprocess.run([sys.executable, "decoder/decode.py", str(out), str(dec)]).returncode == 0
    ms = read_modelspec(cache / "models" / "abc123"); original = load_file(str(ms.shards[0]))
    got = {}
    for f in dec.iterdir(): got.update(load_file(str(f)))
    assert set(got) == set(original) and all(torch.equal(got[k], original[k]) for k in original)

@pytest.mark.parametrize("bits,group", [(2, 64), (3, 128)])
def test_cli_fixed_writes_the_exact_tensor_set(tmp_path, bits, group):
    argv, env, cache, ckpt, out = setup(tmp_path, "fixed")
    spec = {"weight_bits": bits, "activation": "bf16", "group_size": group, "symmetric": False,
            "scale_dtype": "bfloat16", "kv_cache_dtype": "bfloat16", "act_order": False}
    argv[argv.index("--quant-spec") + 1] = json.dumps(spec)
    r = run_cli(argv, env, cache, ckpt); assert r.returncode == 0, r.stderr
    ms = read_modelspec(cache / "models" / "abc123")
    qs = QuantSpec(bits, group, False, "bf16", "bfloat16", "bfloat16", False)
    header = stio.read_header(out / "model.safetensors")
    assert {k: (v["dtype"], tuple(v["shape"])) for k, v in header.items()} == export.expected_fixed_tensors(ms, qs)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["quantization_config"]["config_groups"]["group_0"]["weights"]["num_bits"] == bits
    assert sorted(p.name for p in out.iterdir()) == ["config.json", "model.safetensors", "quant_manifest.json"]

def test_cli_exits_nonzero_without_a_model(tmp_path):
    argv, env, cache, ckpt, out = setup(tmp_path, "freeform")
    shutil.rmtree(cache / "models" / "abc123")
    assert run_cli(argv, env, cache, ckpt).returncode == 1

def test_no_tracked_file_over_one_megabyte():
    files = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    assert [f for f in files if Path(f).stat().st_size > 1_000_000] == []

@pytest.mark.skipif(shutil.which("xz") is None, reason="xz tidak ada")
def test_decoder_snapshot_is_under_the_size_limit():
    tar = subprocess.run(["git", "archive", "--format=tar", "HEAD", "decoder/"], capture_output=True, check=True,
                         env={"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1", "PATH": "/usr/bin:/bin:/opt/homebrew/bin"})
    xz = subprocess.run(["xz", "-9", "-T1", "--format=xz", "--check=crc64", "-c"], input=tar.stdout,
                        capture_output=True, check=True)
    print("decoder xz bytes:", len(xz.stdout))
    assert len(xz.stdout) <= 1_048_576
