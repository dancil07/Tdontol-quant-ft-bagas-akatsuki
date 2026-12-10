# tests/test_ff_latentkd_rows.py
"""The rows the latent rounds teach: up to LKD_ROWS labelled train rows, where the other stages keep the prepared
TRAIN_SUBSET_ROWS (latentkd.train_rows, kd.run_kd(train_rows=...))."""
import dataclasses
import json

import pytest

from src.core import ablate, constants, data
from src.core import prepare as P
from src.core.clock import Clock
from src.core.contract import parse_task
from src.core.modelspec import read_modelspec
from src.freeform import kd, latentkd, route
from tests.test_data import INSTRUCT
from tests.test_ff_collect import free_c, ready  # noqa: F401  (fixture)
from tests.test_ff_latentkd import FakeTime, clock_for, fake_measurer, gptq_state, tensors_at
from tests.test_prepare import instruct_rows, make_task

N_SPLIT = 9000          # longer than TRAIN_SUBSET_ROWS, shorter than LKD_ROWS
PLANTED_AT = (2, 5)     # indices prepare's evenly spaced subset of 6000 of 9000 rows skips (floor(1.5 k))


@pytest.fixture(autouse=True)
def fresh_reading(monkeypatch):
    ablate.reset()
    monkeypatch.setattr(constants, "RECOVERY_MIN_ROWS", 16)                  # mini model: 300 train rows
    yield
    ablate.reset()


def _prepared_task(tmp, rows=None):
    argv, env, ckpt = make_task(tmp, INSTRUCT, instruct_rows)
    if rows is not None:
        (tmp / "cache" / "datasets" / "t1_train_data.json").write_text(json.dumps(rows))
    task = parse_task(argv, env, tmp / "cache", ckpt)
    return task, P.prepare(task, read_modelspec(task.model_dir), Clock(task.hours), lambda line: None)


@pytest.fixture(scope="module")
def long_split(tmp_path_factory):
    """A split of 9000 rows, two of them (where prepare's subset does not look) equal to calibration rows: make_task's
    calibration rows are instruct_rows(120, offset=7)."""
    rows = instruct_rows(N_SPLIT)
    planted = instruct_rows(120, offset=7)[:len(PLANTED_AT)]
    for i, row in zip(PLANTED_AT, planted):
        rows[i] = row
    task, prepared = _prepared_task(tmp_path_factory.mktemp("lkd_rows_long"), rows)
    return task, prepared, planted


@pytest.fixture(scope="module")
def short_split(tmp_path_factory):
    return _prepared_task(tmp_path_factory.mktemp("lkd_rows_short"))          # make_task's 300 rows


def test_the_latent_rounds_teach_more_rows_than_the_prepared_subset_of_a_long_split(long_split):
    task, prepared, planted = long_split
    lines = []
    rows = latentkd.train_rows(task, prepared, Clock(task.hours), lines.append)
    n_prepared, n = len(kd._labelled_rows(prepared.train)), len(kd._labelled_rows(rows))
    assert n_prepared == constants.TRAIN_SUBSET_ROWS                       # prepare keeps its subset, none planted
    assert constants.TRAIN_SUBSET_ROWS < n <= constants.LKD_ROWS
    assert n == N_SPLIT - len(planted)                                      # every row of the split but the planted
    line, = [l for l in lines if l.startswith("lkd: train rows: ")]
    assert line.startswith(f"lkd: train rows: {n} labelled used, of {N_SPLIT} tokenised from the split's {N_SPLIT} "
                           f"rows (empty 0, long 0, render 0, invalid 0, in calibration {len(planted)}); the other "
                           f"stages keep the prepared {n_prepared} ("), line
    print(line)


def test_the_extra_rows_pass_the_calibration_filter(long_split):
    task, prepared, planted = long_split
    assert not set(PLANTED_AT) & set(int(i) for i in data.subset_indices(N_SPLIT, constants.TRAIN_SUBSET_ROWS))
    tok = prepared.tokenizer
    planted_ids = {e.input_ids for e in data.tokenize_rows(planted, task.dataset_type, tok, tok.max_sequence_len())}
    assert len(planted_ids) == len(planted) and planted_ids <= {e.input_ids for e in prepared.calibration.examples}
    lines = []
    rows = latentkd.train_rows(task, prepared, Clock(task.hours), lines.append)
    assert len(rows) == N_SPLIT - len(planted)                              # tokenised N_SPLIT, the planted dropped
    assert not planted_ids & {e.input_ids for e in rows}
    assert f"in calibration {len(planted)});" in lines[0]


def test_a_split_no_longer_than_the_prepared_subset_keeps_the_prepared_rows(short_split):
    task, prepared = short_split
    lines = []
    assert latentkd.train_rows(task, prepared, Clock(task.hours), lines.append) is prepared.train
    line, = lines
    n = len(kd._labelled_rows(prepared.train))
    assert n == 300
    assert line.startswith(f"lkd: train rows: {n} labelled used, of 300 tokenised from the split's 300 rows (empty 0, "
                           f"long 0, render 0, invalid 0, in calibration 0); these are the prepared rows: the split "
                           f"has at most TRAIN_SUBSET_ROWS {constants.TRAIN_SUBSET_ROWS} rows ("), line


def test_a_failed_read_falls_back_to_the_prepared_rows_and_says_why(long_split, tmp_path):
    task, prepared, _ = long_split
    lines = []
    missing = dataclasses.replace(task, train_path=tmp_path / "missing.json")
    assert latentkd.train_rows(missing, prepared, Clock(task.hours), lines.append) is prepared.train
    line, = lines
    assert line.startswith("lkd: train rows: fallback to the prepared rows: FileNotFoundError: "), line
    assert f"; {len(kd._labelled_rows(prepared.train))} labelled rows (" in line


def test_a_failed_tokenisation_falls_back_to_the_prepared_rows_and_says_why(long_split, monkeypatch):
    task, prepared, _ = long_split

    def tokenize_rows(*a, **k):
        raise RuntimeError("the tokeniser broke")
    monkeypatch.setattr(data, "tokenize_rows", tokenize_rows)
    lines = []
    assert latentkd.train_rows(task, prepared, Clock(task.hours), lines.append) is prepared.train
    line, = lines
    assert line.startswith("lkd: train rows: fallback to the prepared rows: RuntimeError: the tokeniser broke; "
                           f"{constants.TRAIN_SUBSET_ROWS} labelled rows ("), line


def test_fewer_labelled_rows_than_the_prepared_subset_fall_back_to_it(long_split, monkeypatch):
    task, prepared, _ = long_split
    monkeypatch.setattr(constants, "LKD_ROWS", 100)
    lines = []
    assert latentkd.train_rows(task, prepared, Clock(task.hours), lines.append) is prepared.train
    line, = lines
    assert line.startswith(f"lkd: train rows: fallback to the prepared rows: 100 labelled of the 100 rows tokenised "
                           f"from the split's {N_SPLIT}, fewer than the prepared rows' "
                           f"{constants.TRAIN_SUBSET_ROWS}; "), line


def test_the_stage_teaches_every_latent_round_the_rows_it_built(ready, tmp_path, monkeypatch):
    task, ms, prepared, state, pub = gptq_state(ready, tmp_path)
    built = list(prepared.train[:20])
    monkeypatch.setattr(latentkd, "train_rows", lambda task_, prepared_, clock_, log: built)
    ft = FakeTime()
    clock = Clock((4000.0 + constants.EXIT_RESERVE_SECONDS) / 3600.0, started_at=0.0, now=ft)
    given = []

    def quantise_for_kd(st, ms_, c, alloc_, keep_residual=False):
        ft.now += 10.0
        return {}

    def run_kd(st, ms_, prepared_, tensors, teacher, regime, clock_, log, *, budget_seconds, on_plan, train_levels,
               rows, max_epochs, walk, on_step=None, train_rows=None, **k):
        given.append(train_rows)
        on_plan(kd.latent_lr(1000, walk), 1000)
        ft.now += 0.3 * budget_seconds
        return kd.KdResult(summary=None, steps=1000, skipped=0, price_before=1.08, price_after=1.04, kept_step=1000,
                           seconds=0.3 * budget_seconds, r_before=1.05, r_after=1.03, moved=1.0, capped=True)
    monkeypatch.setattr(route, "quantise_for_kd", quantise_for_kd)
    monkeypatch.setattr(kd, "run_kd", run_kd)
    latentkd.run_latent_rounds(task, ms, pub, clock, prepared, state, "memorised", [].append,
                               measurer=fake_measurer(state, ft))
    assert len(given) >= 2 and all(g is built for g in given)


def test_a_latent_round_teaches_the_rows_it_is_given(ready):
    task, ms, prepared, state, first, lines = ready
    given = list(prepared.train[:40])
    assert len(kd._labelled_rows(given)) == 40 < len(kd._labelled_rows(prepared.train))
    clock, tick = clock_for()
    out = []
    res = kd.run_kd(state, ms, prepared, tensors_at(state, ms, free_c(state, ms) * 30), state.teacher, "memorised",
                    clock, out.append, budget_seconds=400.0, token_budget=256, on_step=tick, train_levels=True,
                    steps=16, walk=0.14, train_rows=given)
    assert res is not None and res.steps == 16
    assert "qc: lkd: the teacher teaches 40 labelled train rows" in out
