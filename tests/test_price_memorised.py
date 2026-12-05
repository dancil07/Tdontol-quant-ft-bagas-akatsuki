# tests/test_price_memorised.py
import pytest
from src.core import constants
from src.core.loss import Ratio, priced
from src.freeform import rounds
from tests.test_data import INSTRUCT
from tests.test_prepare import instruct_rows, make_task


def test_price_z_of_the_three_regimes_and_an_unknown_one():
    from src.core.loss import price_z
    assert price_z("normal") == 1.0 and price_z("template") == 2.0 and price_z("memorised") == constants.PRICE_Z_MEMORISED == 1.0
    with pytest.raises(ValueError):
        price_z("memorized")


def test_priced_of_a_memorised_ratio_adds_the_larger_of_the_floor_and_one_se():
    assert priced(Ratio(1.030, 0.004, 100), "memorised") == pytest.approx(1.030 + 0.004)
    assert priced(Ratio(1.030, 0.001, 100), "memorised") == pytest.approx(1.030 + 0.003)
    assert priced(Ratio(1.030, 0.004, 100), "template") == pytest.approx(1.030 + 0.008)
    assert priced(Ratio(1.030, 0.004, 100), "normal") == pytest.approx(1.030 + 0.004)


def test_round_target_with_z_two_is_lower_by_about_se():
    se = 0.005
    one = rounds.round_target(1.04, 2500.0, se, 1.0)
    two = rounds.round_target(1.04, 2500.0, se, 2.0)
    assert one - two == pytest.approx(se)
    assert rounds.round_target(1.04, 2500.0, se) == pytest.approx(one)             # z defaults to 1, as before
    assert rounds.round_target(1.04, 2500.0, 0.001, 2.0) == pytest.approx(rounds.round_target(1.04, 2500.0, None, 2.0))   # 2 x 0.001 is under the floor


def run_memorised_route(tmp_path, monkeypatch, capsys, memorised=True):
    from src import worker
    from src.core import probes
    from src.freeform import measure
    seen = []
    real = measure.priced
    def spy(r, regime):
        out = real(r, regime)
        seen.append((r.r, r.se, regime, out))
        return out
    monkeypatch.setattr(measure, "priced", spy)
    def rows(n, offset=0): return instruct_rows(n * 8 if n == 300 else n, offset)
    argv, env, ckpt = make_task(tmp_path, INSTRUCT, rows)
    argv[argv.index("--hours-to-complete") + 1] = "0.05"
    for k, v in env.items(): monkeypatch.setenv(k, v)
    monkeypatch.setattr(probes, "regime", lambda *a, **k: probes.Regime(0.5, 0.5, memorised))
    monkeypatch.setattr(probes, "template_probe", lambda *a, **k: probes.TemplateProbe(0.0, 0.0, 1.0, 0.0, False))
    monkeypatch.setattr(constants, "FF_BLOCKAP_MAX_STEPS", 40); monkeypatch.setattr(constants, "FF_BLOCKAP_LR_PROBE_STEPS", 8)
    monkeypatch.setattr(constants, "FF_ROUND_MAX", 2)
    assert worker.main(argv + ["--attempt", "1"]) == 0
    text = capsys.readouterr().out
    assert "stage failed" not in text and "qc: final: c=" in text
    return text, seen


def test_the_freeform_route_on_a_memorised_task_prices_with_z_one(tmp_path, monkeypatch, capsys):
    text, seen = run_memorised_route(tmp_path, monkeypatch, capsys)
    assert seen and {s[2] for s in seen} == {"memorised"}
    for r, se, regime, out in seen:
        assert out == pytest.approx(r + max(0.003, 1.0 * se))
    final = float(text.split("qc: final: c=", 1)[1].split(" priced at ", 1)[1].split()[0])
    assert any(abs(out - final) < 6e-6 for *_, out in seen)


def test_the_freeform_route_outside_the_memorised_regime_still_prices_normally(tmp_path, monkeypatch, capsys):
    text, seen = run_memorised_route(tmp_path, monkeypatch, capsys, memorised=False)
    assert seen and {s[2] for s in seen} == {"normal"}
    for r, se, regime, out in seen:
        assert out == pytest.approx(r + max(0.003, se))
