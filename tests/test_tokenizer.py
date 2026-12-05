import hashlib
from pathlib import Path
import pytest
from src.core import chat_labels
from src.core.tokenizer import TaskTokenizer, resolve_chat_template
from tests.synth_hf import CHATML, make_hf_model_dir, make_tokenizer

def test_verbatim_copies():
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert sha("src/core/chat_labels.py") == "a57149ba905634419e2ef80dfeacf569b72859bc902bc6e9683e7c4b74eadff6"
    assert sha("src/core/assets/chatml.jinja") == "e7a3df47d72feec173403ca6c63b3632edde3536fc0f5a4413ab432a2cfddb8d"

def test_tiny_tokenizer_behaviour():
    tok = make_tokenizer()
    ids = tok.encode("hello world", add_special_tokens=True)
    assert tok.is_fast and ids[0] == tok.bos_token_id and len(ids) == 3 and tok.eos_token_id not in ids
    assert len(tok.encode("hello\nworld", add_special_tokens=False)) == 3

def test_task_tokenizer_reads_the_model_dir(tmp_path):
    t = TaskTokenizer(make_hf_model_dir(tmp_path, context_len=512))
    assert t.context_len == 512 and t.max_sequence_len() == 511 and t.vocab_size == len(t.hf)
    assert t.encode("hello world", add_special_tokens=False) == t.hf.encode("hello world", add_special_tokens=False)
    assert TaskTokenizer(make_hf_model_dir(tmp_path / "big", context_len=131072)).max_sequence_len() == 4096

def test_chat_labels_on_a_chatml_row(tmp_path):
    t = TaskTokenizer(make_hf_model_dir(tmp_path))
    messages = [chat_labels.ChatMessage(role="user", content="hello world"),
                chat_labels.ChatMessage(role="assistant", content="good day")]
    out = chat_labels.label_chat(t.chat_labeller("chatml"), messages)
    scored = [i for i, l in enumerate(out.labels) if l != chat_labels.IGNORE_INDEX]
    assert scored == list(range(len(out.input_ids) - 4, len(out.input_ids)))        # good day <|im_end|> \n
    assert [out.labels[i] for i in scored] == out.input_ids[-4:]
    assert t.hf.convert_ids_to_tokens(out.input_ids[-4:]) == ["good", "day", "<|im_end|>", "\n"]

def test_resolve_chat_template_rules():
    plain, named, none = make_tokenizer("X{{ messages[0]['content'] }}"), make_tokenizer({"default": "D", "tool_use": "T"}), make_tokenizer(None)
    assert resolve_chat_template(None, plain).startswith("X") and resolve_chat_template("tokenizer_default", named) == "D"
    assert resolve_chat_template("chatml", plain) == CHATML
    assert resolve_chat_template("tokenizer_default_fallback_chatml", plain).startswith("X")
    assert resolve_chat_template("tokenizer_default_fallback_chatml", none) == CHATML
    for name, tok in [("tokenizer_default", none), ("alpaca", plain), ("tokenizer_default", make_tokenizer({"tool_use": "T"}))]:
        with pytest.raises(ValueError):
            resolve_chat_template(name, tok)
