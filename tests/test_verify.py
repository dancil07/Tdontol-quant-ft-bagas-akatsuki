import numpy as np, pytest
from src.core import stio
from src.core.modelspec import read_modelspec, tensor_files
from src.freeform.codec import container, sideinfo
from tests.synth import make_model_dir
from tests.test_container_v2 import quantised, write

def test_verify_accepts_a_good_artifact_and_cleans_up(tmp_path):
    ms, files, coded, expected = quantised(tmp_path, tied=False, store_head=True)
    art = tmp_path / "art"; art.mkdir(); write(ms, files, coded, art / "w.bin", lanes=64)
    scratch = tmp_path / "scratch"
    assert container.verify_artifact(ms, art, scratch, 2, lambda t: expected[t.name]) is None
    assert not any(scratch.iterdir())

def test_verify_reports_a_wrong_expectation_and_non_finite_values(tmp_path):
    ms, files, coded, expected = quantised(tmp_path, tied=True, store_head=False)
    art = tmp_path / "art"; art.mkdir(); write(ms, files, coded, art / "w.bin", lanes=64)
    name = next(iter(coded)); wrong = expected[name].copy(); wrong.flat[7] ^= 1
    reason = container.verify_artifact(ms, art, tmp_path / "s", 1, lambda t: wrong if t.name == name else None)
    assert reason is not None and name in reason
    k, rs, cs = coded[name]; huge = dict(coded); huge[name] = (k, sideinfo.round_bf16(np.full_like(rs, 3.0e38)), cs)
    art2 = tmp_path / "art2"; art2.mkdir(); write(ms, files, huge, art2 / "w.bin", lanes=64)
    reason = container.verify_artifact(ms, art2, tmp_path / "s", 1, lambda t: None)
    assert reason is not None and "finite" in reason

@pytest.mark.parametrize("damage", ["extra-file", "missing-tensor", "wrong-dtype", "duplicate"])
def test_check_decoded_mirrors_the_validator(tmp_path, damage):
    ms = read_modelspec(make_model_dir(tmp_path / "m", tied=True, store_head=False)); files = tensor_files(ms)
    bits = {t.name: stio.to_bf16_bits(np.asarray(stio.open_tensor(files[t.name], t.name)), t.dtype) for t in ms.tensors}
    out = tmp_path / "out"; out.mkdir(); entries = [(t.name, "BF16", t.shape, bits[t.name]) for t in ms.tensors]
    if damage == "missing-tensor": entries = entries[1:]
    if damage == "wrong-dtype": n, _, s, b = entries[0]; entries[0] = (n, "F16", s, b)
    stio.write_safetensors(out / "model-00000.safetensors", entries)
    if damage == "extra-file": (out / "notes.txt").write_text("x")
    if damage == "duplicate": stio.write_safetensors(out / "model-00001.safetensors", entries[:1])
    assert container.check_decoded(out, ms, lambda t: None) is not None

def test_check_decoded_accepts_a_faithful_copy(tmp_path):
    ms = read_modelspec(make_model_dir(tmp_path / "m", tied=False, store_head=True)); files = tensor_files(ms)
    bits = {t.name: stio.to_bf16_bits(np.asarray(stio.open_tensor(files[t.name], t.name)), t.dtype) for t in ms.tensors}
    out = tmp_path / "out"; out.mkdir()
    stio.write_safetensors(out / "model-00000.safetensors", [(t.name, "BF16", t.shape, bits[t.name]) for t in ms.tensors])
    assert container.check_decoded(out, ms, lambda t: bits[t.name]) is None

@pytest.mark.parametrize("bad", ["truncated", "timeout"])
def test_corrupt_artifacts_are_reported(tmp_path, bad, monkeypatch):
    ms, files, coded, _ = quantised(tmp_path, tied=True, store_head=False)
    art = tmp_path / "art"; art.mkdir(); write(ms, files, coded, art / "w.bin", lanes=64)
    if bad == "truncated":
        raw = (art / "w.bin").read_bytes(); (art / "w.bin").write_bytes(raw[: len(raw) // 2])
        with pytest.raises(container.DecodeError):
            container.decode_to(art, tmp_path / "o", 1, 60.0)
    else:
        monkeypatch.setattr(container.constants, "DECODE_SELF_LIMIT_SECONDS", 0.0)
    assert container.verify_artifact(ms, art, tmp_path / "s", 1, lambda t: None) is not None
    assert container.verify_bit_exact(ms, art, tmp_path / "s", 1) is not None
