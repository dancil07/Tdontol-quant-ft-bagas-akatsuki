# tests/test_prepare_vocabulary_all_rows.py
import json
from src.core import constants, data, prepare as P
from src.core.clock import Clock
from src.core.contract import parse_task
from src.core.modelspec import read_modelspec
from tests.test_data import INSTRUCT
from tests.test_prepare import instruct_rows, make_task

RARE_WORD = "assistant"   # in the synthetic tokenizer's vocabulary, not in the rows' WORDS


def _run(tmp_path, monkeypatch, n_rows, subset):
    monkeypatch.setattr(constants, "TRAIN_SUBSET_ROWS", subset)
    argv, env, ckpt = make_task(tmp_path, INSTRUCT, instruct_rows)
    task = parse_task(argv, env, tmp_path / "cache", ckpt)
    rows = instruct_rows(n_rows)
    picked = set(data.subset_indices(n_rows, subset).tolist())
    odd = next(i for i in range(n_rows) if i not in picked) if n_rows > subset else 0
    rows[odd]["instruct"] += f" {RARE_WORD}"
    task.train_path.write_text(json.dumps(rows))
    lines = []
    prepared = P.prepare(task, read_modelspec(task.model_dir), Clock(task.hours), lines.append)
    return task, prepared, lines, rows, picked, odd


def _rare_id(task):
    from tests.synth_hf import make_tokenizer
    return make_tokenizer().convert_tokens_to_ids(RARE_WORD)


def test_vocabulary_counts_rows_outside_the_subset(tmp_path, monkeypatch):
    task, prepared, lines, rows, picked, odd = _run(tmp_path, monkeypatch, 300, 40)
    assert len(prepared.train) <= 40
    subset_tokens = sum(len(e.input_ids) for e in prepared.train)
    assert not any(r for r in prepared.train if _rare_id(task) in r.input_ids)
    assert prepared.vocabulary.seen[_rare_id(task)]
    assert prepared.vocabulary.n_tokens > subset_tokens
    sub = next(i for i, l in enumerate(lines) if l.startswith("data: train split:") and "for the vocabulary" not in l)
    allr = next(i for i, l in enumerate(lines) if l.startswith("data: train split:") and l.endswith("from 300 for the vocabulary"))
    voc = next(i for i, l in enumerate(lines) if l.startswith("vocabulary "))
    assert sub < allr < voc
    assert "rows tokenised (instruct) from 300 for the vocabulary" in lines[allr]


def test_no_second_pass_when_the_file_is_not_larger_than_the_subset(tmp_path, monkeypatch):
    task, prepared, lines, rows, picked, odd = _run(tmp_path, monkeypatch, 300, 6000)
    assert not any("for the vocabulary" in l for l in lines)
    assert sum(1 for l in lines if l.startswith("data: train split:")) == 1
