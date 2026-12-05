import pytest
from src.core import constants
from src.freeform import kdrounds


def test_the_prior_is_what_our_rounds_deliver():
    assert constants.KD_RECOVERY_PRIOR == 0.45
    assert kdrounds.blended(constants.KD_RECOVERY_PRIOR, []) == pytest.approx(0.45)
    assert kdrounds.blended(constants.KD_RECOVERY_PRIOR, [0.504]) == pytest.approx(0.477)


def test_the_first_round_is_planned_for_the_prior(tmp_path, monkeypatch, capsys):
    from src import worker
    from tests.test_data import CHAT
    from tests.test_prepare import chat_rows, make_task
    def rows(n, offset=0): return chat_rows(n * 8 if n == 300 else n, offset)             # 2400 train rows, as in test_ff_route
    argv, env, ckpt = make_task(tmp_path, CHAT, rows)
    argv[argv.index("--hours-to-complete") + 1] = "0.04"
    for k, v in env.items(): monkeypatch.setenv(k, v)
    assert worker.main(argv + ["--attempt", "1"]) == 0
    text = capsys.readouterr().out
    assert "qc.freeform: kd round 1 at c=" in text and "for a recovery of f=0.450" in text, text
