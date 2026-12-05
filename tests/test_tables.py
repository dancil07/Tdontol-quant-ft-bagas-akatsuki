# tests/test_tables.py
import importlib.util
import numpy as np, pytest
from src.freeform.codec import rans, sideinfo, tables as T
from tests.synth import laplace_levels

def decoder():
    spec = importlib.util.spec_from_file_location("qt_decode", "decoder/decode.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def test_classes():
    k = laplace_levels(np.random.default_rng(0), 512, 1024, zero_rows=5)
    rc, cc = sideinfo.classes_from_levels(k)
    assert rc.dtype == np.uint8 and rc.shape == (512,) and cc.dtype == np.uint8 and cc.shape == (1024,)
    zero = np.abs(k).sum(axis=1) == 0
    assert zero[:5].all() and (rc[zero] == 0).all() and rc[~zero].min() >= 1 and rc.max() <= 31 and 1 <= cc.min() and cc.max() <= 15
    a = np.abs(k).mean(axis=1); order = np.argsort(a, kind="stable")
    assert (np.diff(rc[order].astype(int)) >= 0).all()
    k[:, :3] = 0
    assert (sideinfo.classes_from_levels(k)[1][:3] == 0).all()

def test_tables_are_valid_and_reconstruct_levels():
    k = laplace_levels(np.random.default_rng(1), 512, 1024, zero_rows=3, outliers=20)
    rc, cc = sideinfo.classes_from_levels(k)
    ts = T.build_tables([(k, rc, cc)])
    assert ts.pair_ctx.dtype == np.uint16 and ts.pair_ctx.shape == (32, 16)
    for v, f in zip(ts.values, ts.freqs):
        assert f.sum() == 65536 and f.min() >= 1 and len(v) == len(f) and (np.diff(v.astype(int)) > 0).all()
    zero_ctx = int(ts.pair_ctx[0, 5])
    assert ts.values[zero_ctx].tolist() == [0] and (ts.pair_ctx[0] == zero_ctx).all() and (ts.pair_ctx[:, 0] == zero_ctx).all()
    g, pos, val = T.symbol_indices(k, rc, cc, ts)
    assert g.dtype == np.int32 and g.shape == k.shape and pos.dtype == np.int64 and val.dtype == np.int32
    rebuilt = T.global_values(ts)[g]; rebuilt.ravel()[pos] = val
    assert np.array_equal(rebuilt, k) and len(pos) >= 20 and (np.diff(pos) > 0).all()

def test_model_cost_is_close_to_the_conditional_entropy():
    mats = [laplace_levels(np.random.default_rng(s), 1024, 2048) for s in range(8)]
    cls = [sideinfo.classes_from_levels(k) for k in mats]
    ts = T.build_tables([(k, rc, cc) for k, (rc, cc) in zip(mats, cls)])
    h = bits = patch_bytes = 0.0
    for k, (rc, cc) in zip(mats, cls):
        g, pos, val = T.symbol_indices(k, rc, cc, ts)
        h += T.conditional_entropy_bits(k, rc, cc); bits += T.stream_bits(g, ts)
        pb, _, vb = sideinfo.pack_patches(pos, val); patch_bytes += len(pb) + len(vb)
    total = bits + 8 * (len(T.pack_tables(ts)) + patch_bytes)
    print(f"model cost over conditional entropy: {total / h:.5f}")
    assert bits >= 0.999 * h and total <= 1.008 * h

def test_histogram_route_gives_the_same_tables():
    k = laplace_levels(np.random.default_rng(4), 300, 700); rc, cc = sideinfo.classes_from_levels(k)
    a, b = T.build_tables([(k, rc, cc)]), T.build_tables_from_counts(T.pair_histogram(k, rc, cc))
    assert np.array_equal(a.pair_ctx, b.pair_ctx) and all(np.array_equal(x, y) for x, y in zip(a.freqs, b.freqs))

def test_decoder_reads_packed_tables_and_arrays():
    k = laplace_levels(np.random.default_rng(5), 256, 512); rc, cc = sideinfo.classes_from_levels(k)
    ts = T.build_tables([(k, rc, cc)]); gt = rans.global_tables(ts.freqs); d = decoder()
    pc, values, freq, cabs = d.unpack_tables(T.pack_tables(ts), len(ts.freqs), int(sum(len(f) for f in ts.freqs)))
    assert np.array_equal(pc, ts.pair_ctx) and np.array_equal(freq, gt.freq) and np.array_equal(cabs, gt.cabs)
    assert np.array_equal(values[:-1], T.global_values(ts)) and values[-1] == 0
    rng = np.random.default_rng(6)
    for arr, name in [(rng.integers(0, 2**16, 1000).astype(np.uint16), "BF16"), (rng.standard_normal(1000).astype(np.float32), "F32"),
                      (rc, "U8"), (rng.integers(-9, 9, 77).astype(np.int32), "I32"), (rng.integers(0, 2**40, 33).astype(np.uint64), "U64")]:
        assert np.array_equal(d.unpack_array(sideinfo.pack_array(arr), name, arr.size), arr)

def test_bf16_scale_helpers():
    x = np.exp(np.random.default_rng(7).normal(-5, 1, 1000)).astype(np.float32)
    r = sideinfo.round_bf16(x)
    assert r.dtype == np.float32 and sideinfo.is_bf16_exact(r) and not sideinfo.is_bf16_exact(x)
    assert np.allclose(r, x, rtol=2 ** -8)

def test_patch_positions_use_u64_only_when_needed():
    pos = np.array([5, 9, 2**33], dtype=np.int64); val = np.array([1, -2, 3], dtype=np.int32)
    assert sideinfo.pack_patches(pos, val)[1] == "U64" and sideinfo.pack_patches(pos[:2], val[:2])[1] == "U32"
