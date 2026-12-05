"""The evaluator's tokenizer rules, ported from G.O.D/validator/evaluation/chat_templates.py and
G.O.D/validator/tasks/quant_tokenizer.py (without the hub part). Loads files from disk only."""

import json
from functools import cache
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase
from transformers.utils.import_utils import is_jinja_available

from src.core.constants import EVAL_MAX_SEQUENCE_LEN

TOKENIZER_DEFAULT_TEMPLATE = "tokenizer_default"
TOKENIZER_DEFAULT_FALLBACK_PREFIX = "tokenizer_default_fallback_"
CHATML_TEMPLATE = "chatml"
BUNDLED_TEMPLATES_DIR = Path(__file__).parent / "assets"
BUNDLED_TEMPLATE_NAMES = frozenset({CHATML_TEMPLATE})
CONTEXT_LEN_KEY = "max_position_embeddings"
TEXT_CONFIG_KEY = "text_config"
VOCAB_PROBE_TEXT = "Hello world"


@cache
def bundled_chat_template(name: str) -> str:
    if name not in BUNDLED_TEMPLATE_NAMES:
        raise ValueError(f"Chat template {name!r} is not bundled (bundled: {sorted(BUNDLED_TEMPLATE_NAMES)})")
    return (BUNDLED_TEMPLATES_DIR / f"{name}.jinja").read_text(encoding="utf-8")


def tokenizer_chat_template(tokenizer: PreTrainedTokenizerBase) -> str | None:
    """The tokenizer's own template string; a named-template dict yields its "default" entry."""
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, dict):
        if "default" not in template:
            raise ValueError(f"Tokenizer has named chat templates {sorted(template)} but no 'default' one")
        return template["default"]
    return template


def resolve_chat_template(name: str | None, tokenizer: PreTrainedTokenizerBase) -> str:
    """The jinja chat template a task's `chat_template` name selects for this tokenizer."""
    choice = name or TOKENIZER_DEFAULT_TEMPLATE
    tokenizer_template = tokenizer_chat_template(tokenizer)
    if choice == TOKENIZER_DEFAULT_TEMPLATE:
        if not tokenizer_template:
            raise ValueError(f"Chat template {TOKENIZER_DEFAULT_TEMPLATE!r} requested but the tokenizer has no chat_template")
        return tokenizer_template
    if choice.startswith(TOKENIZER_DEFAULT_FALLBACK_PREFIX):
        if tokenizer_template:
            return tokenizer_template
        choice = choice[len(TOKENIZER_DEFAULT_FALLBACK_PREFIX):]
    return bundled_chat_template(choice)


class HfChatTokenizer:
    """`chat_labels.ChatTokenizer` over a transformers tokenizer and a resolved template string."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, chat_template: str):
        if not getattr(tokenizer, "is_fast", False):
            raise TypeError(
                f"Chat labelling needs a fast tokenizer for character offsets; got {type(tokenizer).__name__} (is_fast=False)")
        self.tokenizer = tokenizer
        self.chat_template = chat_template

    def render(self, messages: list[dict], add_generation_prompt: bool) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=add_generation_prompt, chat_template=self.chat_template)

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(encoded["input_ids"]), [(int(start), int(end)) for start, end in encoded["offset_mapping"]]


def config_context_len(config: dict) -> int | None:
    """max_position_embeddings from config.json, else from its text_config; None when neither says."""
    for section in (config, config.get(TEXT_CONFIG_KEY) or {}):
        value = section.get(CONTEXT_LEN_KEY) if isinstance(section, dict) else None
        if isinstance(value, int) and value > 0:
            return value
    return None


def quant_eval_max_sequence_len(context_len: int | None, cap: int) -> int:
    """The longest example the eval set may keep: the scorer's engine holds it plus one generated token."""
    return cap if context_len is None else min(cap, context_len - 1)


class TaskTokenizer:
    """The model directory's own tokenizer, with the evaluator's rules around it."""

    def __init__(self, model_dir: Path):
        model_dir = Path(model_dir)
        self.hf: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
            str(model_dir), local_files_only=True, trust_remote_code=False)
        config = json.loads((model_dir / "config.json").read_text())
        # A directory missing its vocabulary files loads as a tokenizer of special tokens only.
        if not self.hf.encode(VOCAB_PROBE_TEXT, add_special_tokens=False):
            raise ValueError(f"the tokenizer in {model_dir} has no vocabulary (tokenizer files missing)")
        self.bos_token_id: int | None = self.hf.bos_token_id
        self.eos_token_id: int | None = self.hf.eos_token_id
        self.vocab_size: int = len(self.hf)
        self.context_len: int | None = config_context_len(config)

    def encode(self, text: str, add_special_tokens: bool) -> list[int]:
        return self.hf.encode(text, add_special_tokens=add_special_tokens)

    def chat_labeller(self, chat_template: str | None) -> HfChatTokenizer:
        if not is_jinja_available():
            raise RuntimeError("jinja2 is not installed: transformers cannot render chat templates")
        return HfChatTokenizer(self.hf, resolve_chat_template(chat_template, self.hf))

    def max_sequence_len(self) -> int:
        return quant_eval_max_sequence_len(self.context_len, EVAL_MAX_SEQUENCE_LEN)
