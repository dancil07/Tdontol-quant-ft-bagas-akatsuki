# tests/test_freeform_floor.py
import ast, subprocess, sys
from pathlib import Path
import numpy as np, torch, pytest
from safetensors.torch import load_file
from src.core import stio
from src.core.modelspec import read_modelspec
from src.freeform.codec import container
from tests.synth import make_model_dir

def decoded(out_dir):
    tensors = {}
    for f in sorted(out_dir.iterdir()):
        assert f.suffix == ".safetensors" and f.is_file(), f"unexpected file {f.name}"
        tensors.update(load_file(str(f)))
    return tensors

@pytest.mark.parametrize("kw", [dict(tied=False, store_head=True), dict(tied=True, store_head=True),
                                dict(tied=True, store_head=False, bias=True, qk_norm=True)])
def test_lossless_roundtrip_bit_exact(tmp_path, kw):
    model = make_model_dir(tmp_path / "m", **kw); ms = read_modelspec(model)
    art = tmp_path / "art"; art.mkdir()
    n = container.write_lossless_artifact(ms, art / "w-0001.bin", workers=2)
    assert n == (art / "w-0001.bin").stat().st_size and n < ms.bf16_bytes
    assert (art / "w-0001.bin").read_bytes()[:4] == b"QTF1"
    out = tmp_path / "out"; out.mkdir()
    r = subprocess.run([sys.executable, "decoder/decode.py", str(art), str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    got = decoded(out)
    assert set(got) == {t.name for t in ms.tensors}
    for t in ms.tensors:
        assert got[t.name].dtype == torch.bfloat16 and tuple(got[t.name].shape) == t.shape
        src = stio.open_tensor(next(s for s in ms.shards if t.name in stio.read_header(s)), t.name)
        assert np.array_equal(got[t.name].view(torch.int16).numpy().view(np.uint16).ravel(), np.asarray(src).ravel())
    assert container.verify_bit_exact(ms, art, tmp_path / "scratch", workers=2) is None

def test_non_bf16_input_is_cast_like_torch(tmp_path):
    model = make_model_dir(tmp_path / "m", tied=False, store_head=True, dtype="F32"); ms = read_modelspec(model)
    art = tmp_path / "art"; art.mkdir(); container.write_lossless_artifact(ms, art / "w-0001.bin", workers=1)
    out = tmp_path / "out"; out.mkdir()
    import importlib.util
    spec = importlib.util.spec_from_file_location("qt_decode", "decoder/decode.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.decode(art, out, workers=1)
    got = decoded(out); original = load_file(str(ms.shards[0]))
    for name, value in original.items():
        assert torch.equal(got[name], value.to(torch.bfloat16))

def test_verify_bit_exact_reports_corruption(tmp_path):
    model = make_model_dir(tmp_path / "m", tied=False, store_head=True); ms = read_modelspec(model)
    art = tmp_path / "art"; art.mkdir(); container.write_lossless_artifact(ms, art / "w-0001.bin", workers=1)
    raw = bytearray((art / "w-0001.bin").read_bytes()); raw[-10] ^= 0xFF; (art / "w-0001.bin").write_bytes(raw)
    assert container.verify_bit_exact(ms, art, tmp_path / "scratch", workers=1) is not None

def test_decoder_is_standalone():
    tree = ast.parse(Path("decoder/decode.py").read_text())
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import): roots |= {a.name.split(".")[0] for a in node.names}
        if isinstance(node, ast.ImportFrom): roots.add((node.module or "").split(".")[0])
    stdlib = set(sys.stdlib_module_names)
    assert roots - stdlib <= {"numpy", "zstandard"}, roots - stdlib

def test_shards_respect_size_limit(tmp_path):
    model = make_model_dir(tmp_path / "m", tied=False, store_head=True); ms = read_modelspec(model)
    art = tmp_path / "art"; art.mkdir(); container.write_lossless_artifact(ms, art / "w-0001.bin", workers=1, segment_bytes=200_000)
    out = tmp_path / "out"; out.mkdir()
    r = subprocess.run([sys.executable, "decoder/decode.py", str(art), str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    files = sorted(out.iterdir()); assert len(files) > 1
    assert set(decoded(out)) == {t.name for t in ms.tensors}


# --- tests for the decisions beyond the brief ---

def _decode_dir(art, out, *extra):
    return subprocess.run([sys.executable, "decoder/decode.py", str(art), str(out), *extra],
                          capture_output=True, text=True)

def test_header_is_at_the_end_and_chunks_are_absolute(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("qt_decode", "decoder/decode.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    ms = read_modelspec(make_model_dir(tmp_path / "m", tied=False, store_head=True))
    path = tmp_path / "w.bin"; size = container.write_lossless_artifact(ms, path, workers=2)
    raw = path.read_bytes(); assert len(raw) == size and not (tmp_path / "w.bin.tmp").exists()
    header = mod.read_header(path)
    tensors = [t for seg in header["seg"] for t in seg["t"]]
    assert header["v"] == 2 and header["ts"] == [] and [t["n"] for t in tensors] == sorted(t.name for t in ms.tensors)
    first = tensors[0]["c"][0]
    assert first[0] == 4  # right after the magic
    assert all(t["k"] == "ll" for t in tensors)
    assert all(seg["st"] is None and seg["w"] is None for seg in header["seg"])

def test_output_is_identical_for_any_worker_count(tmp_path):
    ms = read_modelspec(make_model_dir(tmp_path / "m", tied=False, store_head=True))
    a1 = tmp_path / "a1"; a1.mkdir(); a4 = tmp_path / "a4"; a4.mkdir()
    container.write_lossless_artifact(ms, a1 / "w.bin", workers=1, segment_bytes=100_000)
    container.write_lossless_artifact(ms, a4 / "w.bin", workers=4, segment_bytes=100_000)
    assert (a1 / "w.bin").read_bytes() == (a4 / "w.bin").read_bytes()
    o1 = tmp_path / "o1"; o4 = tmp_path / "o4"
    assert _decode_dir(a1, o1, "--workers", "1").returncode == 0
    assert _decode_dir(a1, o4, "--workers", "4").returncode == 0
    assert len(list(o1.iterdir())) > 1
    assert sorted(p.name for p in o1.iterdir()) == sorted(p.name for p in o4.iterdir())
    assert all((o1 / p.name).read_bytes() == p.read_bytes() for p in o4.iterdir())

def test_decoder_ignores_other_files_and_rejects_duplicate_names(tmp_path):
    ms = read_modelspec(make_model_dir(tmp_path / "m", tied=False, store_head=True))
    art = tmp_path / "art"; art.mkdir()
    container.write_lossless_artifact(ms, art / "w-0001.bin", workers=1)
    (art / "quant_manifest.json").write_text("{}"); (art / "other.bin").write_bytes(b"not a container")
    out = tmp_path / "out"
    r = _decode_dir(art, out); assert r.returncode == 0, r.stderr
    assert all(p.name.startswith("model-") and p.suffix == ".safetensors" for p in out.iterdir())
    (art / "w-0002.bin").write_bytes((art / "w-0001.bin").read_bytes())
    r = _decode_dir(art, tmp_path / "out2")
    assert r.returncode == 1 and "twice" in r.stderr and len(r.stderr.strip().splitlines()) == 1

def test_decoder_fails_cleanly_on_bad_arguments_and_empty_dir(tmp_path):
    (tmp_path / "empty").mkdir()
    assert _decode_dir(tmp_path / "empty", tmp_path / "o").returncode == 1
    assert subprocess.run([sys.executable, "decoder/decode.py"], capture_output=True, text=True).returncode == 1

def test_multi_chunk_tensors_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(container, "_CHUNK_ELEMENTS", 1000)
    ms = read_modelspec(make_model_dir(tmp_path / "m", tied=False, store_head=True))
    art = tmp_path / "art"; art.mkdir()
    container.write_lossless_artifact(ms, art / "w.bin", workers=3)
    assert container.verify_bit_exact(ms, art, tmp_path / "scratch", workers=3) is None
    assert list((tmp_path / "scratch").iterdir()) == []  # decoded files are removed

def test_lossless_writer_parallelises_segments_and_bounds_inflight(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from src.core import constants
    ms = read_modelspec(make_model_dir(tmp_path / "m", tied=False, store_head=True))
    a1 = tmp_path / "a1"; a1.mkdir()
    a4 = tmp_path / "a4"; a4.mkdir()
    container.write_lossless_artifact(ms, a1 / "w.bin", workers=1, segment_bytes=10_000)

    seen_pools, inflight, peak = [], 0, 0
    real_tpe = container.ThreadPoolExecutor

    class TrackingPool(ThreadPoolExecutor):
        def __init__(self, max_workers=None, **kw):
            seen_pools.append(max_workers)
            super().__init__(max_workers=max_workers, **kw)

        def submit(self, fn, *args, **kwargs):
            nonlocal inflight, peak
            inflight += 1
            peak = max(peak, inflight)
            fut = super().submit(fn, *args, **kwargs)
            real_result = fut.result

            def tracked_result(*a, **k):
                nonlocal inflight
                try:
                    return real_result(*a, **k)
                finally:
                    inflight -= 1

            fut.result = tracked_result
            return fut

    monkeypatch.setattr(container, "ThreadPoolExecutor", TrackingPool)
    monkeypatch.setattr(constants, "SEGMENT_TARGET_COUNT", 3)
    try:
        container.write_lossless_artifact(ms, a4 / "w.bin", workers=6, segment_bytes=10_000)
    finally:
        monkeypatch.setattr(container, "ThreadPoolExecutor", real_tpe)
    assert seen_pools == [3]
    assert 1 <= peak <= 3
    assert (a1 / "w.bin").read_bytes() == (a4 / "w.bin").read_bytes()
    assert container.verify_bit_exact(ms, a4, tmp_path / "scratch", workers=4) is None
