import importlib.util, math
from types import SimpleNamespace
import numpy as np, pytest, torch
from src.core.contract import QuantTarget
from src.core.data import Example
from src.core.loss import effective_bytes, example_losses
from src.core.model import linear_modules, load_model
from src.core.modelspec import read_modelspec
from src.core.publish import Publisher, verify_output
from src.freeform import measure, sic
from src.freeform.alloc import DEFAULT
from src.freeform.codec import container, sideinfo, tables as T
from tests.synth import laplace_levels
from tests.synth_hf import make_hf_model_dir

def decoder():
    spec = importlib.util.spec_from_file_location("qt_decode_measure", "decoder/decode.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

def test_classes_and_histogram_follow_the_codec_rules():
    k = laplace_levels(np.random.default_rng(0), 96, 200, zero_rows=3, outliers=4); kt = torch.from_numpy(k)
    rc, cc = measure.classes(kt); rc_np, cc_np = sideinfo.classes_from_levels(k)
    assert rc.dtype == torch.uint8 and cc.dtype == torch.uint8
    assert np.array_equal(rc.numpy(), rc_np) and (cc.numpy() != cc_np).mean() <= 0.01
    h = measure.histogram(kt, rc, cc)
    assert h.dtype == torch.int64 and np.array_equal(h.numpy(), T.pair_histogram(k, rc.numpy(), cc.numpy()))

def test_cost_from_counts_equals_the_coded_stream():
    k = np.clip(laplace_levels(np.random.default_rng(1), 128, 512), -255, 255); rc, cc = sideinfo.classes_from_levels(k)
    counts = T.pair_histogram(k, rc, cc); ts = T.build_tables_from_counts(counts)
    g, pos, val = T.symbol_indices(k, rc, cc, ts)
    bits, patches = T.cost_from_counts(counts, ts)
    assert bits == pytest.approx(T.stream_bits(g, ts), rel=1e-9) and patches == len(pos)

def quantise(shape, seed, step=0.004):
    g = torch.Generator().manual_seed(seed); w = torch.randn(shape, generator=g) * 0.02
    return sic.round_only(w, torch.full((shape[0],), step), torch.ones(shape[1]))

def test_summary_estimate_matches_the_packed_artifact(tmp_path):
    s = measure.Summary()
    for i, shape in enumerate([(256, 512), (256, 512), (128, 256)]): s.add(f"t{i}.weight", quantise(shape, i))
    s.alias("t9.weight", "t0.weight")
    assert set(s.coded) == {"t0.weight", "t1.weight", "t2.weight", "t9.weight"} and s.coded["t9.weight"] is s.coded["t0.weight"]
    assert s.coded["t0.weight"].levels.dtype == np.int16 and set(s.tables()) == {(256, 512), (128, 256)}
    est, parts = s.estimate(lossless_bytes=0)
    assert set(parts) == {"stream", "tables", "row classes", "steps", "column classes", "column factors", "patches"}
    assert est == sum(parts.values()) and s.estimate(1000)[0] == est + 1000
    path = tmp_path / "w.bin"; w = container.ArtifactWriter(path, lanes=64); tables = s.tables()
    for name, c in s.coded.items():
        w.add_coded(name, c.levels, c.row_scale, c.col_scale, "BF16", tables[c.levels.shape], c.row_cls, c.col_cls)
    real = w.close(); header = decoder().read_header(path)
    lane_states = sum(seg["st"][1] for seg in header["seg"] if seg["st"] is not None)
    assert abs(est - (real - lane_states)) <= 0.02 * real

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = make_hf_model_dir(tmp_path_factory.mktemp("m"), hidden=128); return d, read_modelspec(d)

def coded_model(d, ms, step=0.004):
    teacher, student, s = load_model(d, "cpu"), load_model(d, "cpu"), measure.Summary()
    for name, lin in linear_modules(teacher, ms).items():
        w = lin.weight.detach().float(); q = sic.round_only(w, torch.full((w.shape[0],), step), torch.ones(w.shape[1]))
        measure.install(student, ms, name, sic.reconstruct(q)); s.add(name, q)
    return teacher, student, s

def task_for(tmp_path, d):
    target = QuantTarget("org/m", 1.0, "cpu", 1.04, 1.08, 2500.0, None, None)
    return SimpleNamespace(scratch_dir=tmp_path / "scratch", output_dir=tmp_path / "out", task_id="t1", track="freeform",
                           target=target, model_dir=d)

def candidate(summary, ms, tmp_path, priced=1.01):
    est, _ = summary.estimate(measure.lossless_bytes(ms, set(summary.coded), tmp_path / "ll"))
    return measure.Candidate(c=1e-5, alloc=DEFAULT, summary=summary, ratio=None, priced=priced, bytes=est,
                             score=est * math.exp(2500.0 * max(0.0, priced - 1.04) ** 2), note="gptq c=1e-05")

def test_install_and_student_bits(tiny):
    d, ms = tiny; teacher, student, s = coded_model(d, ms)
    for name, c in s.coded.items():
        assert np.array_equal(measure.student_bits(student, ms, name), container.reconstruct_bits(c.levels, c.row_scale, c.col_scale))
    assert torch.equal(student.get_input_embeddings().weight, teacher.get_input_embeddings().weight)
    with pytest.raises(ValueError):
        measure.install(student, ms, "no.such.weight", torch.zeros(1, 1))

def test_evaluate_prices_the_installed_student(tiny, tmp_path):
    d, ms = tiny; teacher, student, s = coded_model(d, ms); rng = np.random.default_rng(0); exs = []
    for _ in range(12):
        ids = [int(v) for v in rng.integers(5, 30, 20)]; exs.append(Example(tuple(ids), tuple([-100] * 5 + ids[5:])))
    ref = example_losses(teacher, exs, "cpu", 2048); target = task_for(tmp_path, d).target
    cand = measure.evaluate(student, exs, ref, "cpu", s, 1e-5, DEFAULT, target, "normal", 1000, 2048)
    assert cand.ratio.n == 12 and math.isfinite(cand.ratio.r) and cand.priced >= cand.ratio.r + 0.003 - 1e-12
    assert cand.bytes == s.estimate(1000)[0] and cand.score == pytest.approx(effective_bytes(cand.bytes, cand.priced, target))
    assert cand.c == 1e-5 and cand.alloc == DEFAULT and not cand.published

def test_publish_verifies_against_the_student_and_refuses_a_mismatch(tiny, tmp_path):
    d, ms = tiny; teacher, student, s = coded_model(d, ms); task = task_for(tmp_path, d)
    pub = Publisher(task.output_dir, task.scratch_dir, "t1", "freeform", None); lines = []
    cand = candidate(s, ms, tmp_path)
    lin = next(iter(linear_modules(student, ms).values())); saved = lin.weight.detach().clone()
    lin.weight.data[0, 0] = lin.weight.data[0, 0] + 1.0                   # the student is no longer the content of the artifact
    assert measure.publish(task, ms, pub, cand, student, lines.append, 1) is False
    assert verify_output(task.output_dir, "t1", "freeform", None) is not None and any("not published" in l for l in lines)
    assert not cand.published and not list(task.scratch_dir.glob("ff-*"))
    lin.weight.data.copy_(saved)
    assert measure.publish(task, ms, pub, cand, student, lines.append, 1) is True
    assert verify_output(task.output_dir, "t1", "freeform", None) is None and cand.published
    assert any("published coded artifact" in l for l in lines) and pub.best_score() == cand.score
    assert cand.bytes == next(task.output_dir.glob("*.bin")).stat().st_size and not list(task.scratch_dir.glob("ff-*"))
    out = tmp_path / "dec"; container.decode_to(task.output_dir, out, 1, 60.0)
    assert container.check_decoded(out, ms, lambda t: measure.student_bits(student, ms, t.name) if t.name in s.coded else None) is None

def test_publish_refuses_a_candidate_that_is_not_better(tiny, tmp_path):
    d, ms = tiny; teacher, student, s = coded_model(d, ms); task = task_for(tmp_path, d)
    pub = Publisher(task.output_dir, task.scratch_dir, "t1", "freeform", None); lines = []
    assert measure.publish(task, ms, pub, candidate(s, ms, tmp_path), student, lines.append, 1) is True
    worse = candidate(s, ms, tmp_path, priced=1.05)                       # same bytes, price above the knee: higher score
    assert measure.publish(task, ms, pub, worse, student, lines.append, 1) is False and not worse.published
    beyond = candidate(s, ms, tmp_path); beyond.score = math.inf
    assert measure.publish(task, ms, pub, beyond, student, lines.append, 1) is False
    assert len(list(task.output_dir.glob("*.bin"))) == 1
