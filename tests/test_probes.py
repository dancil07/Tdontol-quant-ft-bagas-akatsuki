import numpy as np, pytest, torch
from src.core import probes
from src.core.data import Calibration, Example

def test_reference_check_and_regime():
    cal = Calibration((), (), 0.92731)
    rc = probes.reference_check(torch.tensor([0.9, float("nan"), 0.95378]).double(), cal)
    assert rc.ours == pytest.approx(0.92689) and rc.gap == pytest.approx(0.00045, abs=2e-5)
    train = torch.full((512,), 1.21034).double(); calib = torch.full((250,), 1.21034 / 0.705).double()
    r = probes.regime(train, calib, 1.21034 / 0.676)
    assert r.rho_cal == pytest.approx(0.705) and r.rho_test == pytest.approx(0.676) and r.memorised
    assert not probes.regime(train, train / 0.95, 5.0).memorised and not probes.regime(train, train * 5, 1.21034 / 0.75).memorised

def test_vocabulary():
    exs = [Example((1, 2, 2, 3), (-100,) * 4)] * 5 + [Example((1, 9), (-100,) * 2)]
    v = probes.vocabulary(exs, 12)
    assert (v.n_types, v.n_tokens, v.n_rare) == (4, 22, 1) and v.new_type_rate == pytest.approx(1 / 22) and not v.closed
    assert v.seen.dtype == bool and v.seen.tolist() == [False, True, True, True] + [False] * 5 + [True, False, False]
    assert probes.vocabulary([], 4).closed

def chat_like(content, prefix=(40, 41), suffix=(50, 51)):
    ids = (1, 30, 31) + prefix + tuple(content) + suffix
    return Example(ids, (-100,) * 3 + ids[3:])

def test_template_masks_find_constant_prefix_and_suffix():
    rng = np.random.default_rng(0)
    exs = [chat_like(rng.integers(100, 200, int(rng.integers(3, 12))).tolist()) for _ in range(60)]
    masks = probes.template_masks(exs)
    for ex, m in zip(exs, masks):
        n = len(ex.input_ids) - 3
        assert m.dtype == bool and m.tolist() == [True, True] + [False] * (n - 4) + [True, True]
    plain = [Example((1,) + tuple(rng.integers(100, 200, 9).tolist()), (-100,) * 4 + (0,) * 6) for _ in range(60)]
    plain = [Example(e.input_ids, e.labels[:4] + e.input_ids[4:]) for e in plain]
    assert not any(m.any() for m in probes.template_masks(plain))
    two_turns = Example(exs[0].input_ids + exs[1].input_ids[1:], exs[0].labels + exs[1].labels[1:])
    assert int(probes.template_masks(exs + [two_turns])[-1].sum()) == 8

def test_template_probe_fires_only_when_template_positions_dominate():
    rng = np.random.default_rng(1); masks = [np.array([True, True] + [False] * 8 + [True, True])] * 200
    heavy = [np.where(m, 14.0, 1.0) + rng.normal(0, 0.05, 12) for m in masks]
    p = probes.template_probe(heavy, masks)
    assert p.template and p.positions_per_row == 4 and p.nats_per_row == pytest.approx(56.0, rel=0.02) and p.r_without == pytest.approx(8 / 64, rel=0.05)
    light = [np.where(m, 0.01, 1.0) + rng.normal(0, 0.05, 12) for m in masks]
    assert not probes.template_probe(light, masks).template
    assert not probes.template_probe([np.array([])], [np.array([], dtype=bool)]).template

def test_traits_are_plain_data():
    t = probes.TaskTraits("fixed", "chat", 3, 128, 8_190_735_360, False, 151936, 2.25, 2, 85 * 2**30, 180 * 2**30, False, True, False)
    assert t.track == "fixed" and t.template and not t.memorised
