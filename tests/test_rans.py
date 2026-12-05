# tests/test_rans.py
import importlib.util
import numpy as np, pytest
from src.freeform.codec import rans

def decoder():
    spec = importlib.util.spec_from_file_location("qt_decode", "decoder/decode.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def make_freq(rng, n):
    w = rng.random(n) ** 3 + 1e-9
    f = np.maximum(1, np.floor(w / w.sum() * 65536)).astype(np.int64)
    f[int(np.argmax(f))] += 65536 - int(f.sum())
    assert f.min() >= 1 and f.sum() == 65536
    return f

def tables(rng, sizes):
    return rans.global_tables([make_freq(rng, int(s)) for s in sizes])

def draw(rng, gt, ctx):
    u = rng.integers(0, 65536, size=len(ctx))
    return (np.searchsorted(gt.cabs, (ctx.astype(np.int64) << 16) + u, side="right") - 1).astype(np.int32)

def test_global_tables_layout():
    gt = rans.global_tables([np.array([65535, 1]), np.array([65536])])
    assert gt.n_ctx == 2 and gt.freq.tolist() == [65535, 1, 65536, 65536]
    assert gt.crel.tolist() == [0, 65535, 0, 0] and gt.base.tolist() == [0, 2, 3]
    assert gt.cabs.tolist() == [0, 65535, 65536, 131072]
    with pytest.raises(ValueError):
        rans.global_tables([np.array([1, 2, 3])])           # tidak berjumlah 65536
    with pytest.raises(ValueError):
        rans.global_tables([np.array([65536, 0])])          # entri nol

@pytest.mark.parametrize("lanes", [1, 7, 64, 1024])
def test_roundtrip_two_tensors_share_the_lane_states(lanes):
    rng = np.random.default_rng(lanes)
    gt_a, gt_b = tables(rng, rng.integers(1, 41, 12)), tables(rng, [1, 2, 300, 40, 7])
    ctx_a = rng.integers(0, 12, size=100_003).astype(np.uint16); g_a = draw(rng, gt_a, ctx_a)
    ctx_b = rng.integers(0, 5, size=4_097).astype(np.uint16); g_b = draw(rng, gt_b, ctx_b)
    enc = rans.StreamEncoder(lanes)
    enc.push(g_b, gt_b); enc.push(g_a, gt_a)                 # terbalik dari urutan decode
    states, words = enc.finish()
    assert states.dtype == np.int64 and states.shape == (lanes,) and words.dtype == np.uint32
    assert (states >= 1 << 31).all()
    d = decoder(); sd = d.StreamDecoder(states, words)
    assert np.array_equal(sd.decode(ctx_a, gt_a.freq, gt_a.cabs, d.slot_table(gt_a.freq)), g_a)
    assert np.array_equal(sd.decode(ctx_b, gt_b.freq, gt_b.cabs, d.slot_table(gt_b.freq)), g_b)
    assert sd.finished()

@pytest.mark.parametrize("n", [0, 1, 63, 64, 65])
def test_short_chunks(n):
    rng = np.random.default_rng(n); gt = tables(rng, [5, 9])
    ctx = rng.integers(0, 2, size=n).astype(np.uint16); g = draw(rng, gt, ctx)
    enc = rans.StreamEncoder(64); enc.push(g, gt); states, words = enc.finish()
    d = decoder(); sd = d.StreamDecoder(states, words)
    assert np.array_equal(sd.decode(ctx, gt.freq, gt.cabs, d.slot_table(gt.freq)), g) and sd.finished()

def test_coded_size_is_within_a_thousandth_of_the_ideal():
    rng = np.random.default_rng(1); gt = tables(rng, [30] * 8); n, lanes = 1_000_000, 64
    ctx = rng.integers(0, 8, size=n).astype(np.uint16); g = draw(rng, gt, ctx)
    ideal = float(np.sum(16.0 - np.log2(gt.freq[g])))
    enc = rans.StreamEncoder(lanes); enc.push(g, gt); states, words = enc.finish()
    coded = 32 * len(words) + 64 * lanes
    assert 0.999 * ideal <= coded <= 1.001 * ideal + 64 * lanes

def test_single_symbol_contexts_cost_nothing():
    gt = rans.global_tables([np.array([65536])])
    enc = rans.StreamEncoder(16); enc.push(np.zeros(10_000, dtype=np.int32), gt); states, words = enc.finish()
    assert len(words) == 0 and (states == 1 << 31).all()

def test_decoder_rejects_a_truncated_stream():
    rng = np.random.default_rng(3); gt = tables(rng, [20]); ctx = np.zeros(50_000, dtype=np.uint16); g = draw(rng, gt, ctx)
    enc = rans.StreamEncoder(64); enc.push(g, gt); states, words = enc.finish()
    d = decoder(); sd = d.StreamDecoder(states, words[: len(words) // 2])
    with pytest.raises(ValueError):
        sd.decode(ctx, gt.freq, gt.cabs, d.slot_table(gt.freq))
