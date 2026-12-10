# tests/test_ablate.py
import pytest
from src.core import ablate, state
from src.core.publish import verify_output
from tests.test_contract import SPEC_W2
from tests.test_data import INSTRUCT
from tests.test_fixed_route import fixed_task
from tests.test_prepare import instruct_rows, make_task


@pytest.fixture(autouse=True)
def fresh_reading():
    ablate.reset()
    yield
    ablate.reset()


def set_ablate(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("QT_ABLATE", raising=False)
    else:
        monkeypatch.setenv("QT_ABLATE", value)
    ablate.reset()


# ---- parsing

def test_the_list_ignores_spaces_and_empty_items(monkeypatch):
    set_ablate(monkeypatch, " cycles , ,blockap,, ")
    assert ablate.off("cycles") and ablate.off("blockap")
    assert not ablate.off("average")
    assert ablate.describe() == ["ablation: off blockap cycles"]


def test_an_unknown_name_gets_its_log_line_and_is_ignored(monkeypatch):
    set_ablate(monkeypatch, "average,nonsense")
    assert ablate.off("average")
    assert ablate.describe() == ["ablation: off average", "ablation: unknown name nonsense ignored"]


def test_off_of_a_name_that_is_not_known_is_a_programming_error(monkeypatch):
    set_ablate(monkeypatch, "average")
    with pytest.raises(ValueError):
        ablate.off("nonsense")


def test_the_reading_is_cached_until_reset(monkeypatch):
    set_ablate(monkeypatch, "average")
    assert ablate.off("average")
    monkeypatch.setenv("QT_ABLATE", "cycles")
    assert ablate.off("average") and not ablate.off("cycles")
    ablate.reset()
    assert ablate.off("cycles") and not ablate.off("average")


def test_the_names_are_the_mechanisms_aim_recovery_and_the_speed_switches():
    assert ablate.NAMES == frozenset({"lr_finder", "average", "cycles", "blockap", "foreign_cap", "format_check", "aim_recovery",
                                      "teacher_once", "adamw_fused", "liger", "latent_kd"})


# ---- unset variable

@pytest.mark.parametrize("value", [None, "", " , "])
def test_unset_or_empty_turns_nothing_off(monkeypatch, value):
    set_ablate(monkeypatch, value)
    assert ablate.describe() == []
    assert not any(ablate.off(n) for n in ablate.NAMES)


def run_freeform(tmp_path, monkeypatch, capsys, value, memorised=False, hours=None):
    from src import worker
    from src.core import constants, probes
    def rows(n, offset=0): return instruct_rows(n * 8 if n == 300 else n, offset)
    argv, env, ckpt = make_task(tmp_path, INSTRUCT, rows if memorised else instruct_rows)
    for k, v in env.items(): monkeypatch.setenv(k, v)
    if memorised:
        argv[argv.index("--hours-to-complete") + 1] = "0.05"
        monkeypatch.setattr(probes, "regime", lambda *a, **k: probes.Regime(0.5, 0.5, True))
        monkeypatch.setattr(probes, "template_probe", lambda *a, **k: probes.TemplateProbe(0.0, 0.0, 1.0, 0.0, False))
        monkeypatch.setattr(constants, "FF_BLOCKAP_MAX_STEPS", 40); monkeypatch.setattr(constants, "FF_BLOCKAP_LR_PROBE_STEPS", 8)
        monkeypatch.setattr(constants, "FF_ROUND_MAX", 2)
        monkeypatch.setattr(constants, "FF_BLOCKAP_LR_GRID", (3e-5, 1e-4))
    set_ablate(monkeypatch, value)
    assert worker.main(argv + ["--attempt", "1"]) == 0
    text = capsys.readouterr().out
    assert "stage failed" not in text
    assert verify_output(ckpt / "t1" / "repo-5FakeKey", "t1", "freeform", None) is None
    return text


def test_a_route_without_the_variable_has_no_ablation_line(tmp_path, monkeypatch, capsys):
    text = run_freeform(tmp_path, monkeypatch, capsys, None)
    assert "ablation:" not in text
    assert "data: format check:" in text


def test_the_worker_prints_the_ablation_lines_beside_the_resources_line(tmp_path, monkeypatch, capsys):
    text = run_freeform(tmp_path, monkeypatch, capsys, "format_check,nonsense")
    lines = text.splitlines()
    i = next(n for n, l in enumerate(lines) if "resources:" in l)
    assert "ablation: off format_check" in lines[i + 1] and "ablation: unknown name nonsense ignored" in lines[i + 2]
    assert sum("ablation:" in l for l in lines) == 2


# ---- one name at a time: freeform

def test_format_check_off_does_not_call_the_conform(tmp_path, monkeypatch, capsys):
    from src.core import data
    calls = []
    real = data.conform_to_calibration
    monkeypatch.setattr(data, "conform_to_calibration", lambda *a, **k: calls.append(1) or real(*a, **k))
    text = run_freeform(tmp_path, monkeypatch, capsys, "format_check")
    assert "data: format check" not in text and not calls and "ablation: off format_check" in text


def test_format_check_on_calls_the_conform_and_logs(tmp_path, monkeypatch, capsys):
    from src.core import data
    calls = []
    real = data.conform_to_calibration
    monkeypatch.setattr(data, "conform_to_calibration", lambda *a, **k: calls.append(1) or real(*a, **k))
    text = run_freeform(tmp_path, monkeypatch, capsys, None)
    assert "data: format check" in text and calls


def test_foreign_cap_off_does_not_choose_a_cap(tmp_path, monkeypatch, capsys):
    from src.freeform import route
    calls = []
    real = route.choose_foreign_cap
    monkeypatch.setattr(route, "choose_foreign_cap", lambda *a, **k: calls.append(1) or real(*a, **k))
    text = run_freeform(tmp_path, monkeypatch, capsys, "foreign_cap")
    assert not calls and "foreign embedding rows" not in text and "ablation: off foreign_cap" in text


def test_foreign_cap_on_chooses_a_cap(tmp_path, monkeypatch, capsys):
    from src.freeform import route
    calls = []
    real = route.choose_foreign_cap
    monkeypatch.setattr(route, "choose_foreign_cap", lambda *a, **k: calls.append(1) or real(*a, **k))
    run_freeform(tmp_path, monkeypatch, capsys, None)
    assert calls


def test_lr_finder_off_in_the_freeform_rounds_takes_the_first_rate_without_a_probe(tmp_path, monkeypatch, capsys):
    text = run_freeform(tmp_path, monkeypatch, capsys, "lr_finder", memorised=True)
    assert "qc.freeform: block-ap lr probe skipped: ablation" in text
    assert "qc.freeform: block-ap lr 3e-05" in text and "qc.freeform: block-ap round 1 at c=" in text


# ---- one name at a time: fixed (the whole mini route, about 80 s each)

def run_fixed(tmp_path, monkeypatch, capsys, value, min_average_updates=None):
    from src import worker
    from src.core import constants
    def rows(n, offset=0): return instruct_rows(n * 8 if n == 300 else n, offset)
    argv, env, ckpt = fixed_task(tmp_path, SPEC_W2, rows=rows)
    argv[argv.index("--hours-to-complete") + 1] = "0.04"
    for k, v in env.items(): monkeypatch.setenv(k, v)
    monkeypatch.setattr(constants, "BLOCKAP_MAX_STEPS", 100); monkeypatch.setattr(constants, "BLOCKAP_LR_PROBE_STEPS", 10)
    monkeypatch.setattr(constants, "E2E_EVAL_SECONDS", 5.0)
    if min_average_updates is not None:
        monkeypatch.setattr(constants, "E2E_AVERAGE_MIN_UPDATES", min_average_updates)
    set_ablate(monkeypatch, value)
    assert worker.main(argv + ["--attempt", "1"]) == 0
    text = capsys.readouterr().out
    assert "failed" not in text and "e2e end: step" in text
    assert verify_output(ckpt / "t1" / "repo-5FakeKey", "t1", "fixed", None) is None
    return text


def test_blockap_off_skips_the_stage_with_its_line(tmp_path, monkeypatch, capsys):
    text = run_fixed(tmp_path, monkeypatch, capsys, "blockap")
    assert "block-ap skipped: ablation" in text
    assert "block-ap layer" not in text and "after block-ap" not in text
    assert "e2e start: val loss" in text


def test_lr_finder_off_in_the_fixed_blockap_has_no_probe_line(tmp_path, monkeypatch, capsys):
    text = run_fixed(tmp_path, monkeypatch, capsys, "lr_finder")
    assert "lr probe on layer 1" not in text and "e2e lr probe" not in text
    assert "block-ap: lr probe skipped: ablation" in text and "block-ap layer 1/2: mse" in text


def test_cycles_off_ends_the_stage_after_its_first_cycle(tmp_path, monkeypatch, capsys):
    text = run_fixed(tmp_path, monkeypatch, capsys, "cycles")
    assert "e2e cycle 0 done" in text and "e2e cycle 1 done" not in text


def test_average_off_never_tries_the_averaged_candidate(tmp_path, monkeypatch, capsys):
    from src.fixed import trainable
    asked = []
    real = trainable.Ema.values
    monkeypatch.setattr(trainable.Ema, "values", lambda self: asked.append(1) or real(self))
    text = run_fixed(tmp_path / "off", monkeypatch, capsys, "average", min_average_updates=1)
    assert not asked and "e2e average not tried" not in text
    on = run_fixed(tmp_path / "on", monkeypatch, capsys, None, min_average_updates=1)    # the control: without it the duel is reached
    assert asked or "e2e average not tried" in on
