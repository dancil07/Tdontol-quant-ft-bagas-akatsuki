# tests/test_data.py
import json
import numpy as np, pytest
from src.core import data
from src.core.tokenizer import TaskTokenizer
from tests.synth_hf import make_hf_model_dir

INSTRUCT = {"system_prompt": "", "system_format": "{system}", "field_system": None, "field_instruction": "instruct",
            "field_input": "input", "field_output": "output", "format": None, "no_input_format": None, "field": None}
CHAT = {"chat_template": "chatml", "chat_column": "conversations", "chat_role_field": "from",
        "chat_content_field": "value", "chat_user_reference": "human", "chat_assistant_reference": "gpt"}

@pytest.fixture(scope="module")
def tok(tmp_path_factory):
    return TaskTokenizer(make_hf_model_dir(tmp_path_factory.mktemp("m")))

def ids(tok, text): return tok.hf.encode(text, add_special_tokens=False)

def test_instruct_matches_the_evaluator_rule(tok):
    row = {"instruct": "say hello", "input": "", "output": "good day"}
    (ex,) = data.tokenize_rows([row], INSTRUCT, tok, 100)
    prompt, completion = [tok.bos_token_id] + ids(tok, "say hello"), ids(tok, "good day") + [tok.eos_token_id]
    assert list(ex.input_ids) == prompt + completion and list(ex.labels) == [-100] * len(prompt) + completion
    assert data.instruct_prompt_and_completion({**row, "input": "world"}, INSTRUCT) == ("say hello world", "good day")
    assert data.instruct_prompt_and_completion({**row, "output": ""}, INSTRUCT) is None
    with_format = {**INSTRUCT, "format": "{instruction}\n{input}", "no_input_format": "{instruction}\n", "system_prompt": "be brief"}
    assert data.instruct_prompt_and_completion({**row, "input": "world"}, with_format) == ("be briefsay hello\nworld", "good day")
    assert data.instruct_prompt_and_completion(row, with_format) == ("be briefsay hello\n", "good day")
    assert data.instruct_prompt_and_completion({"instruction": "one", "output": "two"}, {}) == ("one", "two")

def test_chat_rows_use_chat_labels(tok):
    row = {"conversations": [{"from": "human", "value": "hello world"}, {"from": "gpt", "value": "good day"},
                             {"from": "human", "value": "one two"}, {"from": "gpt", "value": "three"}]}
    (ex,) = data.tokenize_rows([row], CHAT, tok, 100)
    text = ("<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\ngood day<|im_end|>\n"
            "<|im_start|>user\none two<|im_end|>\n<|im_start|>assistant\nthree<|im_end|>\n")
    assert list(ex.input_ids) == ids(tok, text)
    scored = [tok.hf.convert_ids_to_tokens(t) for t, l in zip(ex.input_ids, ex.labels) if l != -100]
    assert scored == ["good", "day", "<|im_end|>", "\n", "three", "<|im_end|>", "\n"]
    as_string = {"conversations": json.dumps(row["conversations"])}
    assert next(data.tokenize_rows([as_string], CHAT, tok, 100)) == ex

def test_rows_are_skipped_and_counted(tok):
    rows = [{"instruct": "say hello", "output": "good day"},                 # dipakai
            {"instruct": "say hello", "output": ""},                         # kosong
            {"instruct": "say hello", "output": "good " * 200},              # terlalu panjang
            {"instruct": "say hello"}]                                       # kosong
    stats = data.TokenizeStats()
    used = list(data.tokenize_rows(rows, INSTRUCT, tok, 50, stats))
    assert len(used) == 1 and (stats.n_rows, stats.n_used, stats.n_empty, stats.n_long) == (4, 1, 2, 1)
    chat_rows = [{"conversations": [{"from": "human", "value": "hello"}]},   # tanpa giliran asisten
                 {"conversations": "not json"}, {"other": 1},
                 {"conversations": [{"from": "human", "value": "hello"}, {"from": "gpt", "value": "good"}]}]
    stats = data.TokenizeStats()
    assert len(list(data.tokenize_rows(chat_rows, CHAT, tok, 50, stats))) == 1 and stats.n_empty == 3

def test_template_that_rejects_a_row_is_counted_as_render(tmp_path):
    strict = "{% if messages[0]['role'] == 'system' %}{{ raise_exception('no system') }}{% endif %}" \
             "{% for m in messages %}{{ m['role'] + '\n' + m['content'] + '\n' }}{% endfor %}"
    tok = TaskTokenizer(make_hf_model_dir(tmp_path, chat_template=strict))
    rows = [{"conversations": [{"from": "system", "value": "be brief"}, {"from": "human", "value": "hello"}, {"from": "gpt", "value": "good"}]}]
    stats = data.TokenizeStats()
    assert list(data.tokenize_rows(rows, {**CHAT, "chat_template": None}, tok, 50, stats)) == [] and stats.n_render == 1

def test_no_usable_rows(tok):
    stats = data.TokenizeStats()
    assert list(data.tokenize_rows([], INSTRUCT, tok, 50, stats)) == [] and stats.n_rows == 0
    assert data.pack_sequences([], 8).shape == (0, 8)

def test_calibration_file(tmp_path):
    body = {"task_id": "t1", "eval_set_fingerprint": "f", "reference_model": "org/m", "reference_loss": 1.5, "reference_sku": "A100",
            "examples": [{"input_ids": [1, 5, 6], "labels": [-100, 5, 6], "reference_loss": 1.25},
                         {"input_ids": [1, 7], "labels": [-100, -100], "reference_loss": None}]}
    p = tmp_path / "c.json"; p.write_text(json.dumps(body))
    cal = data.load_calibration(p)
    assert cal.reference_loss == 1.5 and cal.reference_losses == (1.25, None)
    assert cal.examples[0] == data.Example((1, 5, 6), (-100, 5, 6))
    p.write_text(json.dumps({"examples": [{"input_ids": [1], "labels": []}]}))
    with pytest.raises(ValueError):
        data.load_calibration(p)

def test_train_rows_file(tmp_path):
    p = tmp_path / "t.json"; p.write_text(json.dumps([{"a": 1}, {"a": 2}]))
    assert data.load_train_rows(p) == [{"a": 1}, {"a": 2}]
    p.write_text(json.dumps({"a": 1}))
    with pytest.raises(ValueError):
        data.load_train_rows(p)

def test_drop_calibration_rows_and_pack_sequences():
    a, b, c = data.Example((1, 2, 3), (-100, 2, 3)), data.Example((1, 4), (-100, 4)), data.Example((1, 2, 3), (-100, -100, 3))
    cal = data.Calibration((b,), (1.0,), 1.0)
    kept, dropped = data.drop_calibration_rows([a, b, c], cal)
    assert kept == [a, c] and dropped == 1
    same_ids_other_labels = data.Example((1, 4), (-100, -100))
    kept, dropped = data.drop_calibration_rows([a, same_ids_other_labels], cal)
    assert kept == [a] and dropped == 1
    seq = data.pack_sequences([data.Example(tuple(range(10)), (-100,) * 10), data.Example((0, 1, 2, 3, 9, 9), (-100,) * 6)], 4)
    assert seq.dtype == np.int64 and seq.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 0, 1], [2, 3, 9, 9]]
    twice = data.pack_sequences([data.Example((5, 6, 7, 8), (-100,) * 4)] * 3, 4)
    assert twice.tolist() == [[5, 6, 7, 8]]

def test_subset_indices():
    assert data.subset_indices(10, 20).tolist() == list(range(10))
    idx = data.subset_indices(28607, 6000)
    assert len(idx) == 6000 and idx[0] == 0 and (np.diff(idx) > 0).all() and idx[-1] <= 28606
