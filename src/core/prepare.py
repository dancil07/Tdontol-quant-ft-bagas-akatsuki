"""The preparation stage: load the model and the data, score the calibration rows and run the task probes.

Runs after the floor is published; imports torch and transformers (through the core modules)."""

import math
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import torch

from src.core import ablate, constants, data, probes, resources
from src.core.clock import Clock
from src.core.contract import TaskSpec
from src.core.data import Calibration, Example, FormatReport, TokenizeStats
from src.core.loss import example_losses, position_losses
from src.core.model import load_model
from src.core.modelspec import ModelSpec
from src.core.probes import ReferenceCheck, Regime, TaskTraits, TemplateProbe, Vocabulary
from src.core.tokenizer import TaskTokenizer


@dataclass
class Prepared:
    tokenizer: TaskTokenizer
    model: torch.nn.Module
    device: torch.device
    calibration: Calibration
    cal_losses: torch.Tensor
    train: list[Example]
    stats: TokenizeStats
    format_report: FormatReport
    reference: ReferenceCheck
    regime: Regime
    vocabulary: Vocabulary
    template: TemplateProbe
    traits: TaskTraits


def scoring_token_budget(max_sequence_len: int, vocab: int, free_bytes: int | None) -> int:
    """Tokens per scoring batch. On a GPU it follows the free memory (the logits of a batch cost
    tokens * vocab * SCORING_BYTES_PER_LOGIT bytes), within one to eight longest sequences; on the CPU it is
    two longest sequences."""
    if free_bytes is None:
        return 2 * max_sequence_len
    by_memory = math.floor(constants.SCORING_MEMORY_FRACTION * free_bytes / (vocab * constants.SCORING_BYTES_PER_LOGIT))
    return max(max_sequence_len, min(8 * max_sequence_len, by_memory))


def probe_sample(train: list[Example], n: int) -> list[Example]:
    """Rows spread evenly over the tokenised train rows, not its first rows: the file may be ordered."""
    return [train[i] for i in data.subset_indices(len(train), n)]


def _calibration_losses(per_position: list[np.ndarray]) -> torch.Tensor:
    return torch.tensor([float(p.mean()) if len(p) else float("nan") for p in per_position], dtype=torch.float64)  # device: cpu result for cpu callers


def _all_train_examples(rows: list[dict], task: TaskSpec, tokenizer: TaskTokenizer, max_len: int,
                        calibration: Calibration, n_through: list[int], chunk: int = 2000) -> Iterator[Example]:
    """Every train row through the subset's pipeline (tokenise, drop calibration rows, conform), `chunk` rows at a
    time so that no list of all tokenised rows exists; `n_through[0]` counts the examples yielded."""
    for start in range(0, len(rows), chunk):
        tokenised = list(data.tokenize_rows(rows[start:start + chunk], task.dataset_type, tokenizer, max_len))
        kept, _ = data.drop_calibration_rows(tokenised, calibration)
        if not ablate.off("format_check"):
            kept, _ = data.conform_to_calibration(kept, calibration, tokenizer.bos_token_id)
        n_through[0] += len(kept)
        yield from kept


def prepare(task: TaskSpec, ms: ModelSpec, clock: Clock, log: Callable[[str], None]) -> Prepared:
    tokenizer = TaskTokenizer(task.model_dir)
    max_len = tokenizer.max_sequence_len()
    calibration = data.load_calibration(task.calibration_path)

    rows = data.load_train_rows(task.train_path)
    picked = [rows[i] for i in data.subset_indices(len(rows), constants.TRAIN_SUBSET_ROWS)]
    stats = TokenizeStats()
    tokenised = list(data.tokenize_rows(picked, task.dataset_type, tokenizer, max_len, stats))
    train, n_in_calibration = data.drop_calibration_rows(tokenised, calibration)
    format_report = data.FormatReport(None, None, 0)
    if not ablate.off("format_check"):
        train, format_report = data.conform_to_calibration(train, calibration, tokenizer.bos_token_id)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = load_model(task.model_dir, device)
    budget = scoring_token_budget(max_len, ms.vocab, resources.gpu_free_bytes(0))

    per_position = position_losses(model, list(calibration.examples), device, budget)
    cal_losses = _calibration_losses(per_position)
    reference_losses = torch.tensor([math.nan if v is None else v for v in calibration.reference_losses],  # device: cpu, compared with cpu cal_losses
                                    dtype=torch.float64)
    n_usable = int((torch.isfinite(cal_losses) & torch.isfinite(reference_losses)).sum())
    log(f"data: calibration: {n_usable} usable rows, reference loss {calibration.reference_loss:.4f}")
    log(f"data: train split: {stats.n_used} rows tokenised ({task.data_kind}) from {len(rows)} (empty {stats.n_empty}, "
        f"long {stats.n_long}, render {stats.n_render}, invalid {stats.n_invalid}, in calibration {n_in_calibration})")
    if not ablate.off("format_check"):
        log(f"data: format check: first token {format_report.first_token or 'ok'}, "
            f"last token {format_report.last_token or 'ok'}, {format_report.changed_rows} rows changed")

    reference = probes.reference_check(cal_losses, calibration)
    log(f"reference loss: ours {reference.ours:.4f}, evaluator's {reference.evaluator:.4f} ({reference.gap * 100:.3f}% apart)")

    probe_rows = probe_sample(train, constants.REGIME_PROBE_ROWS)
    if probe_rows:
        train_losses = example_losses(model, probe_rows, device, budget)
        regime = probes.regime(train_losses, cal_losses, task.target.reference_loss)
        log(f"regime probe: bf16 loss on {len(probe_rows)} train rows {probes._finite_mean(train_losses):.4f} = "
            f"{regime.rho_cal:.3f} x calibration, {regime.rho_test:.3f} x the test reference -> "
            f"{'distillation only' if regime.memorised else 'labels allowed'} "
            f"(thresholds {constants.REGIME_RHO_CAL:g} / test {constants.REGIME_RHO_TEST:g})")
    else:
        regime = Regime(math.nan, math.nan, False)
        log("regime probe: no train rows, regime unknown -> labels allowed")

    if len(rows) > len(picked):
        # Public tournament log: a second tokenising pass over ALL train rows feeds the vocabulary line
        n_through = [0]
        vocabulary = probes.vocabulary(
            _all_train_examples(rows, task, tokenizer, max_len, calibration, n_through), ms.vocab)
        log(f"data: train split: {n_through[0]} rows tokenised ({task.data_kind}) "
            f"from {len(rows)} for the vocabulary")
    else:
        vocabulary = probes.vocabulary(train, ms.vocab)
    log(f"vocabulary {'closed' if vocabulary.closed else 'open'}: {vocabulary.n_types} token types in "
        f"{vocabulary.n_tokens} train tokens, {vocabulary.n_rare} seen under {constants.RARE_TYPE_COUNT} times "
        f"({vocabulary.new_type_rate:.3g} per token, closed under {constants.CLOSED_VOCABULARY_RATE:g})")

    masks = probes.template_masks(calibration.examples)
    template = probes.template_probe(per_position, masks)
    log(f"template probe: {template.nats_per_row:.1f} nats/row on {template.positions_per_row:.1f} positions/row over "
        f"{len(calibration.examples)} calibration rows, loss without them {template.r_without:.3f} of the total: "
        f"{'template regime' if template.template else 'no template regime'}")

    spec = task.spec
    traits = TaskTraits(
        track=task.track, data_kind=task.data_kind,
        bits=spec.weight_bits if spec else None, group_size=spec.group_size if spec else None,
        n_params=ms.n_params, tied_head=ms.tied_head, vocab=ms.vocab, hours=task.hours,
        n_gpus=resources.gpu_count(), vram_bytes=resources.gpu_total_bytes(0), ram_bytes=resources.ram_limit_bytes(),
        memorised=regime.memorised, template=template.template, vocabulary_closed=vocabulary.closed)
    return Prepared(tokenizer, model, device, calibration, cal_losses, train, stats, format_report, reference,
                    regime, vocabulary, template, traits)
