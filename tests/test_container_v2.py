import hashlib, importlib.util, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np, pytest, torch
from safetensors.torch import load_file
from src.core import stio
from src.core.modelspec import read_modelspec, tensor_files
from src.freeform.codec import container, sideinfo, tables as T
from tests.synth import laplace_levels, make_model_dir

def decoder():
    spec = importlib.util.spec_from_file_location("qt_decode", "decoder/decode.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def quantised(tmp_path, with_cols=True, **kw):
    ms = read_modelspec(make_model_dir(tmp_path / "m", **kw)); files = tensor_files(ms)
    rng = np.random.default_rng(0); coded, expected = {}, {}
    for t in ms.tensors:
        if len(t.shape) == 2:
            R, C = t.shape
            k = laplace_levels(rng, R, C, zero_rows=2 if R > 64 else 0, outliers=3)
            rs = sideinfo.round_bf16(np.exp(rng.normal(-5, 0.5, R)).astype(np.float32))
            cs = sideinfo.round_bf16(np.exp(rng.normal(0, 0.2, C)).astype(np.float32)) if with_cols else None
            coded[t.name] = (k, rs, cs); expected[t.name] = container.reconstruct_bits(k, rs, cs)
        else:
            expected[t.name] = stio.to_bf16_bits(np.asarray(stio.open_tensor(files[t.name], t.name)), t.dtype)
    return ms, files, coded, expected

def write(ms, files, coded, path, scale_dtype="BF16", **kw):
    w = container.ArtifactWriter(path, **kw); groups = {}
    for name, (k, rs, cs) in coded.items(): groups.setdefault(k.shape, []).append(name)
    for names in groups.values():
        cls = {n: sideinfo.classes_from_levels(coded[n][0]) for n in names}
        ts = T.build_tables([(coded[n][0], *cls[n]) for n in names])
        for n in names:
            k, rs, cs = coded[n]; w.add_coded(n, k, rs, cs, scale_dtype, ts, *cls[n])
    for t in ms.tensors:
        if t.name not in coded:
            w.add_lossless(t.name, t.shape, stio.to_bf16_bits(np.asarray(stio.open_tensor(files[t.name], t.name)), t.dtype))
    return w.close()

def run_decoder(art, out, *extra):
    return subprocess.run([sys.executable, "decoder/decode.py", str(art), str(out), *extra], capture_output=True, text=True)

def decoded(out):
    got = {}
    for f in sorted(out.iterdir()):
        assert f.suffix == ".safetensors" and f.is_file(), f.name
        got.update(load_file(str(f)))
    return got

def digests(out):
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.iterdir())}

@pytest.mark.parametrize("kw", [dict(tied=False, store_head=True), dict(tied=True, store_head=True),
                                dict(tied=True, store_head=False, bias=True, qk_norm=True)])
def test_roundtrip_matches_the_reference_reconstruction(tmp_path, kw):
    ms, files, coded, expected = quantised(tmp_path, **kw)
    art = tmp_path / "art"; art.mkdir(); n = write(ms, files, coded, art / "w-0001.bin", lanes=64)
    assert n == (art / "w-0001.bin").stat().st_size and (art / "w-0001.bin").read_bytes()[:4] == b"QTF1"
    out = tmp_path / "out"; r = run_decoder(art, out); assert r.returncode == 0, r.stderr
    got = decoded(out); assert set(got) == {t.name for t in ms.tensors}
    for t in ms.tensors:
        assert got[t.name].dtype == torch.bfloat16 and tuple(got[t.name].shape) == t.shape
        assert np.array_equal(got[t.name].view(torch.int16).numpy().view(np.uint16), expected[t.name].reshape(t.shape)), t.name

def test_output_is_identical_for_any_worker_count(tmp_path):
    ms, files, coded, _ = quantised(tmp_path, tied=False, store_head=True)
    art = tmp_path / "art"; art.mkdir(); write(ms, files, coded, art / "w-0001.bin", lanes=64, segment_bytes=120_000)
    outs = []
    for i, workers in enumerate(("1", "3", "8")):
        out = tmp_path / f"o{i}"; r = run_decoder(art, out, "--workers", workers); assert r.returncode == 0, r.stderr
        outs.append(digests(out))
    assert len(outs[0]) > 3 and outs[0] == outs[1] == outs[2]

def test_pool_and_lane_count_do_not_change_the_decoded_model(tmp_path):
    ms, files, coded, expected = quantised(tmp_path, tied=False, store_head=True)
    a = tmp_path / "a"; a.mkdir(); write(ms, files, coded, a / "w.bin", lanes=64, segment_bytes=120_000)
    b = tmp_path / "b"; b.mkdir()
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        write(ms, files, coded, b / "w.bin", lanes=64, segment_bytes=120_000, pool=pool)
    assert (a / "w.bin").read_bytes() == (b / "w.bin").read_bytes()
    c = tmp_path / "c"; c.mkdir(); write(ms, files, coded, c / "w.bin", lanes=1024)
    out = tmp_path / "out"; assert run_decoder(c, out).returncode == 0
    got = decoded(out)
    assert all(np.array_equal(got[n].view(torch.int16).numpy().view(np.uint16).ravel(), e.ravel()) for n, e in expected.items())

def test_scale_storage(tmp_path):
    ms, files, coded, _ = quantised(tmp_path, with_cols=False, tied=True, store_head=False)
    rng = np.random.default_rng(9)
    rough = {n: (k, (rs * rng.uniform(0.9, 1.1, rs.shape)).astype(np.float32), None) for n, (k, rs, _) in coded.items()}
    art = tmp_path / "art"; art.mkdir()
    with pytest.raises(ValueError):
        write(ms, files, rough, art / "w.bin", scale_dtype="BF16")
    write(ms, files, rough, art / "w.bin", scale_dtype="F32", lanes=64)
    out = tmp_path / "out"; assert run_decoder(art, out).returncode == 0
    got = decoded(out)
    for n, (k, rs, _) in rough.items():
        assert np.array_equal(got[n].view(torch.int16).numpy().view(np.uint16), container.reconstruct_bits(k, rs, None))

def test_reference_reconstruction_matches_torch():
    rng = np.random.default_rng(3); k = laplace_levels(rng, 64, 96)
    rs = np.exp(rng.normal(-5, 1, 64)).astype(np.float32); cs = np.exp(rng.normal(0, 0.3, 96)).astype(np.float32)
    want = ((torch.from_numpy(rs)[:, None] * torch.from_numpy(cs)[None, :]) * torch.from_numpy(k).float()).to(torch.bfloat16)
    assert np.array_equal(container.reconstruct_bits(k, rs, cs), want.view(torch.int16).numpy().view(np.uint16))

def test_identical_side_info_is_stored_once(tmp_path):
    rng = np.random.default_rng(4); k = laplace_levels(rng, 128, 256); rc, cc = sideinfo.classes_from_levels(k)
    ts = T.build_tables([(k, rc, cc)]); rs = sideinfo.round_bf16(np.full(128, 0.01, np.float32)); cs = sideinfo.round_bf16(np.ones(256, np.float32))
    w = container.ArtifactWriter(tmp_path / "w.bin", lanes=64)
    w.add_coded("a.weight", k, rs, cs, "BF16", ts, rc, cc); w.add_coded("b.weight", k, rs, cs, "BF16", ts, rc, cc); w.close()
    a, b = decoder().read_header(tmp_path / "w.bin")["seg"][0]["t"]
    assert a["cs"] == b["cs"] and a["rs"] == b["rs"] and a["rc"] == b["rc"] and a["ts"] == b["ts"] == 0

def test_levels_from_a_file_and_coded_size(tmp_path):
    rng = np.random.default_rng(5); k = laplace_levels(rng, 2048, 4096); rc, cc = sideinfo.classes_from_levels(k)
    ts = T.build_tables([(k, rc, cc)]); np.save(tmp_path / "k.npy", k.astype(np.int16))
    rs = sideinfo.round_bf16(np.full(2048, 0.01, np.float32))
    w = container.ArtifactWriter(tmp_path / "w.bin"); w.add_coded("x.weight", tmp_path / "k.npy", rs, None, "BF16", ts, rc, cc)
    n = w.close(); h = T.conditional_entropy_bits(k, rc, cc) / 8
    print(f"artifact bytes over conditional entropy: {n / h:.5f}")
    assert n <= 1.02 * h

@pytest.mark.parametrize("bad", ["version", "truncated", "garbage"])
def test_decoder_fails_cleanly(tmp_path, bad):
    ms, files, coded, _ = quantised(tmp_path, tied=True, store_head=False)
    art = tmp_path / "art"; art.mkdir(); write(ms, files, coded, art / "w.bin", lanes=64)
    raw = (art / "w.bin").read_bytes()
    if bad == "truncated": (art / "w.bin").write_bytes(raw[: len(raw) // 2])
    if bad == "garbage": (art / "w.bin").write_bytes(raw[:4] + bytes(len(raw) - 4))
    if bad == "version":
        import json, struct, zstandard
        frame = zstandard.ZstdCompressor().compress(json.dumps({"v": 1, "tensors": []}).encode())
        (art / "w.bin").write_bytes(b"QTF1" + frame + struct.pack("<I", len(frame)))
    r = run_decoder(art, tmp_path / "out")
    assert r.returncode == 1 and r.stderr.strip().count("\n") == 0 and "decode failed" in r.stderr
