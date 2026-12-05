"""Train rows and the calibration file as tokenised examples, by the evaluator's rules.

Ported from G.O.D/validator/tasks/quant_eval_set.py (instruct_prompt_and_completion, tokenize_instruct,
tokenize_chat, _screen). A dataset type is a plain dict parsed from JSON: a missing key takes the default of the
evaluator's pydantic model, a key present with None is handled as the evaluator handles a None field.
"""

import json
import numbers
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np

from src.core import chat_labels, constants
from src.core.chat_labels import IGNORE_INDEX, ChatLabelSkip
from src.core.tokenizer import TaskTokenizer

DEFAULT_CHAT_ROLE_FIELD = "role"
DEFAULT_CHAT_CONTENT_FIELD = "content"
STANDARD_CHAT_MESSAGES_COLUMN = "conversations"


@dataclass(frozen=True)
class Example:
    input_ids: tuple[int, ...]
    labels: tuple[int, ...]


@dataclass(frozen=True)
class Calibration:
    examples: tuple[Example, ...]
    reference_losses: tuple[float | None, ...]
    reference_loss: float


@dataclass
class TokenizeStats:
    n_rows: int = 0
    n_used: int = 0
    n_empty: int = 0
    n_long: int = 0
    n_render: int = 0
    n_invalid: int = 0


def _is_number(v) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, bool)


def load_calibration(path: Path) -> Calibration:
    body = json.loads(Path(path).read_text())
    if not isinstance(body, dict):
        raise ValueError("calibration file is not a JSON object")
    for key in ("reference_loss", "examples"):
        if key not in body:
            raise ValueError(f"calibration file has no {key!r}")
    if not _is_number(body["reference_loss"]):
        raise ValueError("calibration reference_loss is not a number")
    if not isinstance(body["examples"], list):
        raise ValueError("calibration examples is not a list")
    examples, losses = [], []
    for i, e in enumerate(body["examples"]):
        if not isinstance(e, dict):
            raise ValueError(f"calibration example {i} is not an object")
        for key in ("input_ids", "labels"):
            v = e.get(key)
            if not isinstance(v, list) or not all(isinstance(t, int) and not isinstance(t, bool) for t in v):
                raise ValueError(f"calibration example {i}: {key!r} is missing or not a list of integers")
        if len(e["input_ids"]) == 0 or len(e["input_ids"]) != len(e["labels"]):
            raise ValueError(f"calibration example {i}: input_ids and labels must have the same non-zero length "
                             f"({len(e['input_ids'])} vs {len(e['labels'])})")
        if "reference_loss" not in e or not (e["reference_loss"] is None or _is_number(e["reference_loss"])):
            raise ValueError(f"calibration example {i}: reference_loss must be a number or null")
        examples.append(Example(tuple(e["input_ids"]), tuple(e["labels"])))
        losses.append(None if e["reference_loss"] is None else float(e["reference_loss"]))
    return Calibration(tuple(examples), tuple(losses), float(body["reference_loss"]))


def load_train_rows(path: Path) -> list[dict]:
    rows = json.loads(Path(path).read_text())
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("train rows file is not a JSON array of objects")
    return rows


def _text(value: object) -> str:
    return "" if value is None else str(value)


def instruct_prompt_and_completion(row: dict, dataset_type: dict) -> tuple[str, str] | None:
    """The prompt and completion strings the evaluator builds for this row; None without a completion."""
    field_instruction = dataset_type.get("field_instruction") or "instruction"
    field_input = dataset_type.get("field_input") or "input"
    field_output = dataset_type.get("field_output") or "output"
    field_system = dataset_type.get("field_system") or "system"
    completion = _text(row.get(field_output))
    if not completion:
        return None
    instruction = _text(row.get(field_instruction))
    input_text = _text(row.get(field_input))
    if input_text:
        turn_format = dataset_type.get("format") or (
            "{instruction} {input}" if dataset_type.get("field_input") else "{instruction}")
    else:
        turn_format = dataset_type.get("no_input_format") or "{instruction}"
    system = _text(row[field_system]) if field_system in row else _text(dataset_type.get("system_prompt", ""))
    system_format = dataset_type.get("system_format", "{system}")
    system_prefix = system_format.format(system=system) if system and system_format else ""
    return system_prefix + turn_format.format(instruction=instruction, input=input_text), completion


def _tokenize_instruct(tokenizer: TaskTokenizer, prompt: str, completion: str) -> Example:
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=True) if prompt else []
    completion_ids = tokenizer.encode(completion, add_special_tokens=True)
    if completion_ids and completion_ids[0] == tokenizer.bos_token_id:
        completion_ids = completion_ids[1:]
    if tokenizer.eos_token_id is not None and (not completion_ids or completion_ids[-1] != tokenizer.eos_token_id):
        completion_ids.append(tokenizer.eos_token_id)
    return Example(tuple(prompt_ids + completion_ids), tuple([IGNORE_INDEX] * len(prompt_ids) + completion_ids))


_EMPTY, _RENDER = "empty", "render"


def _tokenize_chat(chat_tokenizer, row: dict, dataset_type: dict) -> Example | str:
    role_map = chat_labels.chat_role_map(dataset_type.get("chat_user_reference", "user"),
                                         dataset_type.get("chat_assistant_reference", "assistant"))
    try:
        messages = chat_labels.chat_messages(
            row,
            dataset_type.get("chat_column", STANDARD_CHAT_MESSAGES_COLUMN) or STANDARD_CHAT_MESSAGES_COLUMN,
            dataset_type.get("chat_role_field", "from") or DEFAULT_CHAT_ROLE_FIELD,
            dataset_type.get("chat_content_field", "value") or DEFAULT_CHAT_CONTENT_FIELD,
            role_map)
    except ValueError:
        return _EMPTY
    try:
        labelled = chat_labels.label_chat(chat_tokenizer, messages)
    except Exception:  # the template rejecting the row
        return _RENDER
    if isinstance(labelled, ChatLabelSkip):
        return _EMPTY if labelled == ChatLabelSkip.EMPTY else _RENDER
    return Example(tuple(labelled.input_ids), tuple(labelled.labels))


def tokenize_rows(rows: Iterable[dict], dataset_type: dict, tokenizer: TaskTokenizer, max_len: int,
                  stats: TokenizeStats | None = None) -> Iterator[Example]:
    """Yield the usable examples in row order; `stats` is updated as rows are consumed."""
    stats = stats if stats is not None else TokenizeStats()
    is_chat = "chat_template" in dataset_type or "chat_column" in dataset_type
    chat_tokenizer = tokenizer.chat_labeller(dataset_type.get("chat_template", "chatml")) if is_chat else None
    for row in rows:
        stats.n_rows += 1
        if not isinstance(row, dict):
            stats.n_empty += 1
            continue
        if is_chat:
            outcome = _tokenize_chat(chat_tokenizer, row, dataset_type)
        else:
            pair = instruct_prompt_and_completion(row, dataset_type)
            outcome = _tokenize_instruct(tokenizer, *pair) if pair else _EMPTY
        if outcome == _EMPTY:
            stats.n_empty += 1
        elif outcome == _RENDER:
            stats.n_render += 1
        elif any(not 0 <= t < tokenizer.vocab_size for t in outcome.input_ids):
            stats.n_invalid += 1        # the evaluator raises here; we skip the row
        elif all(label == IGNORE_INDEX for label in outcome.labels[1:]):
            stats.n_empty += 1
        elif len(outcome.input_ids) > max_len:
            stats.n_long += 1
        else:
            stats.n_used += 1
            yield outcome


def drop_calibration_rows(examples: Iterable[Example], calibration: Calibration) -> tuple[list[Example], int]:
    """The examples whose tokens do not equal those of a calibration example (labels are not compared), and how
    many were dropped."""
    seen = {e.input_ids for e in calibration.examples}
    kept, dropped = [], 0
    for e in examples:
        if e.input_ids in seen:
            dropped += 1
        else:
            kept.append(e)
    return kept, dropped


def pack_sequences(examples: Sequence[Example], length: int) -> np.ndarray:
    """Concatenate all input_ids, cut into consecutive windows of `length`, drop the remainder and duplicate
    windows (first occurrence kept, order kept)."""
    flat = np.fromiter((t for e in examples for t in e.input_ids), dtype=np.int64)
    n = len(flat) // length
    windows, seen = [], set()
    for i in range(n):
        w = flat[i * length:(i + 1) * length]
        key = w.tobytes()
        if key not in seen:
            seen.add(key)
            windows.append(w)
    return np.stack(windows) if windows else np.zeros((0, length), dtype=np.int64)


def subset_indices(n_rows: int, n_wanted: int) -> np.ndarray:
    """Evenly spaced, ascending, without repeats; every index when n_wanted >= n_rows."""
    if n_wanted >= n_rows:
        return np.arange(n_rows, dtype=np.int64)
    return (np.arange(n_wanted, dtype=np.int64) * n_rows) // n_wanted


@dataclass(frozen=True)
class FormatReport:
    first_token: str | None  # "added" | "removed" | None
    last_token: str | None
    changed_rows: int


def _dominant(tokens: Sequence[int]) -> int | None:
    """The token that covers at least TEMPLATE_AGREEMENT of the entries, if there is one."""
    if not tokens:
        return None
    token, count = Counter(tokens).most_common(1)[0]
    return token if count >= constants.TEMPLATE_AGREEMENT * len(tokens) else None


def _dominant_with_label_state(examples: Sequence[Example], index: int, labelled: bool) -> int | None:
    """The dominant token at `index` (0 or -1) when at least TEMPLATE_AGREEMENT of the examples carry it with the
    wanted label state (labelled or not); None otherwise."""
    token = _dominant([e.input_ids[index] for e in examples])
    if token is None:
        return None
    ok = sum(1 for e in examples if e.input_ids[index] == token and (e.labels[index] != IGNORE_INDEX) == labelled)
    return token if ok >= constants.TEMPLATE_AGREEMENT * len(examples) else None


def conform_to_calibration(examples: list[Example], calibration: Calibration,
                           bos_id: int | None) -> tuple[list[Example], FormatReport]:
    """Make the first and last token of the train rows match the calibration rows' dominant ones.

    A dominant calibration first token that is unlabelled is added (unlabelled) to the rows that lack it when the
    train rows have no such dominant token; a dominant train first token equal to `bos_id` is removed when the
    calibration rows have no dominant first token of that kind. A dominant labelled calibration last token is
    added (labelled) to the rows that lack it when the train rows do not end on it. Nothing else changes a row.
    """
    cal_rows = calibration.examples
    if not examples or not cal_rows:
        return examples, FormatReport(None, None, 0)
    first_report = last_report = None
    cal_first = _dominant_with_label_state(cal_rows, 0, labelled=False)
    train_first = _dominant([e.input_ids[0] for e in examples])
    cal_first_any = _dominant([e.input_ids[0] for e in cal_rows])
    add_first = remove_first = False
    if cal_first is not None and train_first != cal_first:
        add_first, first_report = True, "added"
    elif bos_id is not None and train_first == bos_id and cal_first_any != bos_id:
        remove_first, first_report = True, "removed"
    cal_last = _dominant_with_label_state(cal_rows, -1, labelled=True)
    train_last = _dominant([e.input_ids[-1] for e in examples])
    add_last = cal_last is not None and train_last != cal_last
    if add_last:
        last_report = "added"
    if not (add_first or remove_first or add_last):
        return examples, FormatReport(None, None, 0)
    out, changed = [], 0
    for e in examples:
        ids, labels = e.input_ids, e.labels
        if add_first and ids[0] != cal_first:
            ids, labels = (cal_first,) + ids, (IGNORE_INDEX,) + labels
        elif remove_first and ids[0] == bos_id:
            ids, labels = ids[1:], labels[1:]
        if add_last and (not ids or ids[-1] != cal_last):
            ids, labels = ids + (cal_last,), labels + (cal_last,)
        if ids is not e.input_ids or labels is not e.labels:
            changed += 1
            e = Example(ids, labels)
        out.append(e)
    return out, FormatReport(first_report, last_report, changed)
