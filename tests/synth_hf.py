"""Tiny tokenizer and model directories built in the test process (needs torch and transformers)."""

from pathlib import Path

import torch
from tokenizers import Regex, Tokenizer, models, pre_tokenizers, processors
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

CHATML = (Path(__file__).resolve().parent.parent / "src" / "core" / "assets" / "chatml.jinja").read_text(encoding="utf-8")

_SPECIAL = ["<unk>", "<s>", "</s>", "<|im_start|>", "<|im_end|>"]
_WORDS = ("user assistant system hello world good day say be brief one two three four five six seven eight nine ten "
          "yes no").split()


def make_tokenizer(chat_template: str | dict | None = CHATML) -> PreTrainedTokenizerFast:
    vocab = {t: i for i, t in enumerate(_SPECIAL + ["\n"] + _WORDS + [str(d) for d in range(10)])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    # Words split on whitespace, "\n" and each digit are tokens of their own; spaces are dropped.
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"\n|\d|[^\s\d]+"), behavior="removed", invert=True)
    tok.post_processor = processors.TemplateProcessing(single="<s> $A", pair="<s> $A <s> $B",
                                                       special_tokens=[("<s>", vocab["<s>"])])
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"], chat_template=chat_template)


def make_hf_model_dir(root: Path, *, tied: bool = True, chat_template: str | dict | None = CHATML,
                      hidden: int = 64, layers: int = 2, context_len: int = 512, seed: int = 0,
                      dtype: torch.dtype = torch.bfloat16) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    tokenizer = make_tokenizer(chat_template)
    config = LlamaConfig(
        vocab_size=len(tokenizer), hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=context_len,
        tie_word_embeddings=tied, bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id)
    torch.manual_seed(seed)
    model = LlamaForCausalLM(config).to(dtype)
    model.save_pretrained(root, safe_serialization=True)
    tokenizer.save_pretrained(root)
    return root
