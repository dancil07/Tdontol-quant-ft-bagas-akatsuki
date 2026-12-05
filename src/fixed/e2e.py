"""Parts of the end-to-end stage: token-sized batches, collation, the cached teacher source and the distillation and
label losses. No branch on a model name or type; nothing assumes the student and the teacher share a device."""

import gc
import math
import re
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch.nn.utils import parametrize

from src.core import ablate, chunked, constants, devices, resources
from src.core import prepare as prepare_mod
from src.core.blocktrain import release_cached
from src.core.chat_labels import IGNORE_INDEX
from src.core.data import Example
from src.core.loss import example_losses, ratio
from src.core.model import block_modules
from src.core.teacher import TopKCache, kd_loss, top_parts
from src.fixed import codemoves, governor
from src.fixed.governor import Checkpointed
from src.fixed.route import FixedState, log_memory, publish_if_better
from src.fixed.trainable import Ema, make_trainable

_CHUNK = 256


def token_batches(lengths: Sequence[int], token_budget: int, generator: torch.Generator) -> list[list[int]]:
    """Every row once: shuffled, chunks of 256 sorted by length, rows added while longest x rows fits the budget (a
    row that alone exceeds it is a batch of its own), batches in random order."""
    n = len(lengths)
    order = torch.randperm(n, generator=generator, device=generator.device).tolist()
    batches: list[list[int]] = []
    for start in range(0, n, _CHUNK):
        chunk = sorted(order[start:start + _CHUNK], key=lambda i: lengths[i])
        current: list[int] = []
        for i in chunk:
            if current and lengths[i] * (len(current) + 1) > token_budget:
                batches.append(current)
                current = []
            current.append(i)
        if current:
            batches.append(current)
    shuffle = torch.randperm(len(batches), generator=generator, device=generator.device).tolist()
    return [batches[i] for i in shuffle]


def collate(examples: Sequence[Example], device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(input_ids [B, T] padded with 0, mask bool [B, T], labelled bool [B, T]: position t is True when token t + 1
    exists and is labelled)."""
    width = max(len(e.input_ids) for e in examples)
    ids = torch.zeros((len(examples), width), dtype=torch.long, device="cpu")  # device: cpu staging, moved by .to(device) below
    mask = torch.zeros((len(examples), width), dtype=torch.bool, device="cpu")  # device: cpu staging, moved by .to(device) below
    labelled = torch.zeros((len(examples), width), dtype=torch.bool, device="cpu")  # device: cpu staging, moved by .to(device) below
    for b, e in enumerate(examples):
        n = len(e.input_ids)
        ids[b, :n] = torch.tensor(e.input_ids, dtype=torch.long, device="cpu")  # device: cpu staging, moved by .to(device) below
        mask[b, :n] = True
        if n > 1:
            labelled[b, :n - 1] = torch.tensor([x != IGNORE_INDEX for x in e.labels[1:]], dtype=torch.bool, device="cpu")  # device: cpu staging, moved by .to(device) below
    return ids.to(device), mask.to(device), labelled.to(device)


def kd_all_positions(n_params: int) -> bool:
    return n_params <= constants.E2E_KD_ALL_POSITIONS_MAX_PARAMS


class TeacherSource:
    """Top-k parts of the teacher's distribution for a batch: from the cache when every row is in it, otherwise from a
    teacher forward (on the teacher's own device) whose rows are then offered to the cache. Results are on `device`."""

    def __init__(self, teacher: torch.nn.Module | None, cache: TopKCache | None, device, ms=None, log=None):
        self.ms = ms                  # with the model's spec the teacher's logits are made in chunks (see _chunks_ok)
        self.log = log
        self.chunked: bool | None = None
        self.teacher = teacher
        self.cache = cache
        self.device = device
        self.reused = 0
        self.forwards = 0

    def parts(self, keys: Sequence[int], input_ids: torch.Tensor, mask: torch.Tensor
              ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rows = self._cached(keys)
        if rows is not None:
            self.reused += 1
        else:
            rows = self._forward(keys, input_ids, mask)
            self.forwards += 1
        return self._assemble(rows, input_ids.shape[1])

    def drop_cache(self) -> None:
        if self.cache is not None:
            self.cache.drop()

    def _cached(self, keys: Sequence[int]):
        if self.cache is None:
            return None
        rows = [self.cache.get(k) for k in keys]
        return None if any(r is None for r in rows) else rows

    def _chunks_ok(self, ids: torch.Tensor, mask: torch.Tensor, n_tokens: int) -> bool:
        """Once: does the chunked head give the teacher's own logits? Without the spec, or when it does not, the
        teacher's full logits are used."""
        if self.ms is None:
            return False
        if self.chunked is None:
            self.chunked = chunked.head_agrees(self.teacher, self.ms, ids[:1], mask[:1],
                                               chunked.check_positions(n_tokens, ids.device),
                                               chunked.softcap_of(self.teacher), self.log)
        return self.chunked

    @torch.no_grad()
    def _forward(self, keys: Sequence[int], input_ids: torch.Tensor, mask: torch.Tensor):
        if self.teacher is None:
            raise ValueError("rows missing from the cache and no teacher to compute them")
        teacher_device = next(self.teacher.parameters()).device
        ids_t, mask_t = devices.to_device(input_ids, teacher_device), devices.to_device(mask, teacher_device)
        lengths = mask.sum(-1).tolist()
        scratch = TopKCache(constants.TEACHER_TOP_K, 2 ** 62)
        rows = []
        if self._chunks_ok(ids_t, mask_t, lengths[0]):
            hidden = chunked.hidden_states(self.teacher, self.ms, ids_t, mask_t)
            cap, step = chunked.softcap_of(self.teacher), chunked.chunk_positions(self.ms.vocab)
            for b, key in enumerate(keys):
                row = hidden[b, :lengths[b]]
                pieces = [top_parts(chunked.head_logits(self.teacher, row[lo:lo + step], cap), constants.TEACHER_TOP_K)
                          for lo in range(0, row.shape[0], step)]
                parts = tuple(torch.cat([p[i] for p in pieces]) for i in range(3))
                stored = self.cache is not None and self.cache.put_parts(key, *parts)
                source = self.cache if stored else scratch
                if not stored:
                    scratch.put_parts(0, *parts)
                rows.append(source.get(key if stored else 0))
            return rows
        logits = self.teacher(ids_t, attention_mask=mask_t, use_cache=False).logits
        for b, key in enumerate(keys):
            row = logits[b, :lengths[b]]
            stored = self.cache is not None and self.cache.put(key, row)
            source = self.cache if stored else scratch
            if not stored:
                scratch.put(0, row)
            rows.append(source.get(key if stored else 0))
        return rows

    def _assemble(self, rows, width: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        k = rows[0][0].shape[1]
        top_logp = torch.zeros((len(rows), width, k), dtype=torch.float32, device=self.device)
        top_idx = torch.zeros((len(rows), width, k), dtype=torch.long, device=self.device)
        rest = torch.zeros((len(rows), width), dtype=torch.float32, device=self.device)
        for b, (lp, ix, rs) in enumerate(rows):
            n = lp.shape[0]
            top_logp[b, :n], top_idx[b, :n], rest[b, :n] = (devices.to_device(lp, self.device), devices.to_device(ix, self.device),
                                                           devices.to_device(rs, self.device))
        return top_logp, top_idx, rest


def _kd_positions(mask: torch.Tensor, labelled: torch.Tensor, every_position: bool) -> torch.Tensor:
    if every_position:
        kd_pos = mask.clone()
        kd_pos[:, -1] = False
        kd_pos[:, :-1] &= mask[:, 1:]
        return kd_pos
    return labelled


def step_losses(student_logits: torch.Tensor, parts, input_ids: torch.Tensor, mask: torch.Tensor, labelled: torch.Tensor,
                every_position: bool, with_kd: bool = True, *, model=None, softcap: float | None = None,
                back: str | None = None, weight: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    """(mean distillation loss, mean label cross-entropy), float32 scalars. Logits are selected at the needed
    positions first and only then cast to float32. With with_kd False the distillation loss is zero and `parts` may
    be None (the label stage needs no teacher).

    With `model` the first argument is the final hidden states [B, T, hidden] instead of the logits: the logits are made
    at the needed positions only, a chunk at a time (`chunked`). `back` ("kd" or "ce") names the loss whose gradient,
    times `weight`, is accumulated on the way, one chunk's logits alive at a time; the other loss is only measured."""
    if model is not None:
        return _chunked_step_losses(student_logits, parts, input_ids, mask, labelled, every_position, with_kd, model,
                                    softcap, back, weight)
    kd_pos = _kd_positions(mask, labelled, every_position)
    zero = student_logits.new_zeros((), dtype=torch.float32)
    if with_kd and bool(kd_pos.any()):
        top_logp, top_idx, rest = parts
        sel = kd_pos.to(top_logp.device)
        kd = kd_loss(student_logits[kd_pos], top_logp[sel], top_idx[sel], rest[sel]).mean()
    else:
        kd = zero
    if bool(labelled.any()):
        following = torch.zeros_like(input_ids)
        following[:, :-1] = input_ids[:, 1:]
        ce = torch.nn.functional.cross_entropy(student_logits[labelled].float(), following[labelled])
    else:
        ce = zero
    return kd, ce


def _chunked_step_losses(hidden, parts, input_ids, mask, labelled, every_position, with_kd, model, softcap, back,
                         weight) -> tuple[torch.Tensor, torch.Tensor]:
    step = chunked.chunk_positions(model.get_output_embeddings().weight.shape[0])
    zero = hidden.new_zeros((), dtype=torch.float32)
    kd = ce = zero
    kd_pos = _kd_positions(mask, labelled, every_position)
    if with_kd and bool(kd_pos.any()):
        top_logp, top_idx, rest = parts
        sel = kd_pos.to(top_logp.device)
        top_logp, top_idx, rest = top_logp[sel], top_idx[sel], rest[sel]
        n = int(top_logp.shape[0])
        scale = weight if back == "kd" else 1.0

        def kd_chunk(h, lo, hi):
            return kd_loss(chunked.head_logits(model, h, softcap), top_logp[lo:hi], top_idx[lo:hi], rest[lo:hi]).sum() * (scale / n)

        h_kd = hidden[kd_pos]
        h_kd = h_kd if back == "kd" else h_kd.detach()
        kd = hidden.new_tensor(chunked.backward_in_chunks(h_kd, kd_chunk, step) / scale, dtype=torch.float32)
    if bool(labelled.any()):
        following = torch.zeros_like(input_ids)
        following[:, :-1] = input_ids[:, 1:]
        target = following[labelled]
        n = int(target.shape[0])
        scale = weight if back == "ce" else 1.0

        def ce_chunk(h, lo, hi):
            logits = chunked.head_logits(model, h, softcap).float()
            return torch.nn.functional.cross_entropy(logits, target[lo:hi], reduction="sum") * (scale / n)

        h_ce = hidden[labelled]
        h_ce = h_ce if back == "ce" else h_ce.detach()
        ce = hidden.new_tensor(chunked.backward_in_chunks(h_ce, ce_chunk, step) / scale, dtype=torch.float32)
    return kd, ce


@dataclass
class E2EPlan:
    budget_seconds: float
    projected_steps: int
    cycle_steps: int
    lr: float
    label_at: float | None  # seconds from the start of the stage at which the label stage begins; None when there is none
    every_position: bool
    reuse_teacher: bool


def plan_e2e(budget_seconds: float, step_seconds: float, eval_seconds: float, eval_cost: float, train_tokens: int,
             token_budget: int, memorised: bool, n_params: int, lr: float) -> E2EPlan:
    step_seconds = max(step_seconds, 1e-9)
    steps_per_eval = eval_seconds / step_seconds
    projected = max(0, math.floor(budget_seconds / (step_seconds + eval_cost / steps_per_eval)))
    epoch_steps = math.ceil(train_tokens / token_budget)
    cycle_steps = max(epoch_steps, math.ceil(2 * steps_per_eval))
    label_at = None if memorised else budget_seconds * (1.0 - constants.E2E_LABEL_SHARE)
    return E2EPlan(budget_seconds, projected, cycle_steps, lr, label_at, kd_all_positions(n_params),
                   projected > epoch_steps)


def pick_lr(held: dict[float, float]) -> float:
    """The multiplier with the smallest finite held-out loss; a tie goes to the one nearest 1; with no finite loss the
    smallest multiplier."""
    finite = {m: v for m, v in held.items() if math.isfinite(v)}
    if not finite:
        return min(held)
    best = min(finite.values())
    return min((m for m, v in finite.items() if v == best), key=lambda m: abs(m - 1.0))


@dataclass
class E2EReport:
    steps: int
    tokens: int
    start_val: float
    best_val: float
    cycles: int
    reused_steps: int
    moved_codes: int
    label_stage: bool
    picked: str  # "best" | "average" | "start"
    seconds: float
    label_given_up: bool = False  # the label stage began and was left again because it made the held-out loss worse


class _Abort(Exception):
    """Out of memory at one row a part with every layer checkpointed: the stage ends with the best state."""


@dataclass
class _Best:
    val: float
    values: list[torch.Tensor]
    codes: dict[str, torch.Tensor] | None
    is_start: bool = False  # the snapshot of the starting state; a flag, not a second reference to it


class _Interval:
    """What the step line of one evaluation interval reports."""

    def __init__(self):
        self.kd = self.ce = 0.0
        self.n = self.clipped = 0
        self.ckpt = 0
        self.norms: list[float] = []       # the gradient norm of every step, as clip_grad_norm_ returns it


class _Loop:
    def __init__(self, task, ms, state: FixedState, prepared, clock, publisher, log, token_budget: int,
                 eval_seconds: float, on_step, started: float, budget_seconds: float):
        self.task, self.ms, self.state, self.prepared = task, ms, state, prepared
        self.clock, self.publisher, self.log = clock, publisher, log
        self.token_budget, self.eval_seconds, self.on_step = token_budget, eval_seconds, on_step
        self.started, self.budget_seconds = started, budget_seconds
        self.device = prepared.device
        self.examples = list(prepared.train)
        self.lengths = [len(e.input_ids) for e in self.examples]
        self.every = kd_all_positions(ms.n_params)
        self.score_budget = prepare_mod.scoring_token_budget(
            prepared.tokenizer.max_sequence_len(), ms.vocab, resources.gpu_free_bytes(0))
        self.generator = torch.Generator().manual_seed(0)
        self.blocks = block_modules(state.model, ms)
        self.softcap = chunked.softcap_of(state.model)
        self.trainable = None
        self.params: list[torch.nn.Parameter] = []
        self.governor = None
        self.last_plan, self.last_rows = None, 0
        self.source = TeacherSource(state.teacher, None, self.device, ms, log)
        self.chunk_ok: bool | None = None
        self.mover = None
        self.ema: Ema | None = None
        self.best: _Best | None = None
        self.start_val = math.nan
        self.eval_cost = 0.0
        self.step = 0
        self.step_began = clock.elapsed()
        self.step_seconds = 0.0  # duration of the last finished training step
        self.optimiser_steps = 0
        self.skipped = 0
        self.tokens = 0
        self.queue: list[list[int]] = []
        self.pool: list[int] = list(range(len(self.examples)))
        self.held: list[int] | None = None
        self.interval = _Interval()
        self.cache_dropped = False
        self.in_label = False

    # ---- time ----
    def reserve(self) -> float:
        return max(constants.EXPORT_RESERVE_MIN_SECONDS, constants.EXPORT_RESERVE_FACTOR * self.state.export_seconds)

    def stage_seconds(self) -> float:
        return self.clock.elapsed() - self.started

    def out_of_time(self) -> bool:
        # the loop looks at the clock only between steps: one more step may still run after this answers False. What
        # follows the loop is kept back at its measured cost: the final evaluation, the average's and the route's
        # measure (an evaluation each), and the exports with their checks (twice the longest one seen)
        return (self.clock.remaining()
                <= self.reserve() + constants.E2E_POST_LOOP_EVALUATIONS * self.eval_cost + self.step_seconds)

    # ---- evaluation and snapshots ----
    def evaluate(self) -> tuple[float, float]:
        began = self.clock.elapsed()
        release_cached(self.device)  # the training steps leave a fragmented cache
        examples = list(self.prepared.calibration.examples)
        floor = max((len(e.input_ids) for e in examples), default=1)
        losses = None
        for attempt in range(1, 4):
            failed = False
            size = ""
            try:
                losses = example_losses(self.state.model, examples, self.device, self.score_budget)
                break
            except torch.OutOfMemoryError as error:
                if attempt == 3:
                    raise
                failed = True  # only recorded here: the exception still holds the frames and tensors of the failed call
                size = _oom_size(error)
            if failed:
                release_cached(self.device)
                self.score_budget = max(floor, self.score_budget // 2)
                self.log(f"e2e evaluation out of memory (attempt {attempt} of 3), {self.score_budget} tokens a batch now{size}")
                log_memory(self.log, "e2e out of memory")
        self.eval_cost = max(self.eval_cost, self.clock.elapsed() - began)
        # rows without a reference loss (no supervised token) have no student loss either: they are left out
        usable = torch.isfinite(self.prepared.cal_losses.double())
        val = float(losses[usable].mean()) if bool(usable.any()) else math.nan
        return (val if math.isfinite(val) else math.inf), ratio(losses, self.prepared.cal_losses).r

    def snapshot(self, val: float) -> _Best:
        return _Best(val, self.trainable.snapshot(), self.mover.codes() if self.mover is not None else None)

    def restore_best(self) -> None:
        self.trainable.load(self.best.values)
        if self.mover is not None and self.best.codes is not None:
            self.mover.load_codes(self.best.codes)

    def evaluate_and_publish(self, note: str = "e2e") -> float:
        val, r = self.evaluate()
        self.line(val)
        if val < self.best.val:
            self.best = self.snapshot(val)
            publish_if_better(self.task, self.ms, self.publisher, self.state, r, note, self.log)
        # the run's one out-of-memory failure was the first step after a publication, on a card 97% full: the cache
        # held blocks of the evaluation's and the export's shapes
        release_cached(self.device)
        return val

    def line(self, val: float) -> None:
        iv = self.interval
        n = max(iv.n, 1)
        ce = f" ce {iv.ce / n:.4f}" if self.in_label else ""
        median = statistics.median(iv.norms) if iv.norms else 0.0
        self.log(f"e2e step {self.step} tokens {self.tokens / 1e6:.2f}M kd {iv.kd / n:.4f}{ce} val {val:.5f} "
                 f"({self.stage_seconds():.0f}s) clipped {iv.clipped / n:.2f} (median norm {median:.3g}) ckpt {iv.ckpt}")
        log_memory(self.log, f"e2e step {self.step}")
        self.interval = _Interval()

    # ---- batches ----
    def next_batch(self) -> list[int]:
        if not self.queue:
            lengths = [self.lengths[i] for i in self.pool]
            self.queue = [[self.pool[j] for j in b] for b in token_batches(lengths, self.token_budget, self.generator)]
        return self.queue.pop()

    def set_up_batches(self) -> None:
        batches = token_batches(self.lengths, self.token_budget, self.generator)
        self.held = batches[0]
        if len(batches) > 8:
            self.queue = batches[1:]
            held = set(self.held)
            self.pool = [i for i in self.pool if i not in held]

    # ---- one forward and backward ----
    def _clear_grads(self) -> None:
        for p in self.params:
            p.grad = None

    def _forward_backward(self, rows: list[int], kind: str, backward: bool):
        """(kd, ce, real tokens, checkpointed layers) of the batch, or None when its loss is not finite or it has no
        loss position. Gradients (when asked for) are summed over the parts of the batch."""
        examples = [self.examples[i] for i in rows]
        ids, mask, labelled = collate(examples, self.device)
        if self.chunk_ok is None:
            self._check_head(ids, mask)
        plan = self.governor.plan(int(ids.numel()), len(rows))
        self.last_plan, self.last_rows = plan, len(rows)
        sizes = [len(c) for c in _split(len(rows), plan.parts)]
        if kind == "kd":
            counts = (mask[:, 1:] & mask[:, :-1]).sum(-1) if self.every else labelled.sum(-1)
        else:
            counts = labelled.sum(-1)
        total = int(counts.sum())
        if total == 0:
            return None
        measure = backward and self.device.type == "cuda"
        if measure:
            torch.cuda.reset_peak_memory_stats(self.device)
            base = torch.cuda.memory_allocated(self.device)
        kd_sum = ce_sum = 0.0
        part_tokens = 0
        start = 0
        with Checkpointed(self.blocks) as ck:
            ck.choose(plan.checkpointed)
            for size in sizes:
                lo, hi = start, start + size
                start = hi
                n_part = int(counts[lo:hi].sum())
                if n_part == 0:
                    continue
                part_tokens = max(part_tokens, int(ids[lo:hi].numel()))
                weight = n_part / total
                teacher_parts = self.source.parts(rows[lo:hi], ids[lo:hi], mask[lo:hi]) if kind == "kd" else None
                with torch.set_grad_enabled(backward), parametrize.cached():
                    if self.chunk_ok:
                        # the logits are made at the loss positions only, a chunk at a time; the gradient of the chosen
                        # loss (times the part's weight) is accumulated inside step_losses
                        hidden = state_hidden(self.state.model, self.ms, ids[lo:hi], mask[lo:hi])
                        kd, ce = step_losses(hidden, teacher_parts, ids[lo:hi], mask[lo:hi], labelled[lo:hi], self.every,
                                             with_kd=kind == "kd", model=self.state.model, softcap=self.softcap,
                                             back=kind if backward else None, weight=weight)
                        loss = kd if kind == "kd" else ce
                        if not bool(torch.isfinite(loss)):
                            return None
                    else:                       # the head did not agree with the model's own: the full logits
                        hidden = state_forward(self.state.model, ids[lo:hi], mask[lo:hi])
                        kd, ce = step_losses(hidden, teacher_parts, ids[lo:hi], mask[lo:hi], labelled[lo:hi], self.every,
                                             with_kd=kind == "kd")
                        loss = kd if kind == "kd" else ce
                        if not bool(torch.isfinite(loss)):
                            return None
                        if backward:
                            (loss * weight).backward()
                kd_sum += weight * float(kd.detach())
                ce_sum += weight * float(ce.detach())
                del hidden
        if measure:
            peak = torch.cuda.max_memory_allocated(self.device) - base
            self.governor.observe(part_tokens, self.ms.n_layers - plan.checkpointed, int(peak))
        return kd_sum, ce_sum, int(mask.sum()), plan.checkpointed

    def _check_head(self, ids: torch.Tensor, mask: torch.Tensor) -> None:
        """Once per stage: does the chunked head give the model's own logits? If not the stage keeps the full logits
        (and the governor holds the whole part's logits)."""
        with parametrize.cached():
            ok = chunked.head_agrees(self.state.model, self.ms, ids[:1], mask[:1],
                                     chunked.check_positions(int(mask[0].sum()), ids.device), self.softcap, self.log)
        self.chunk_ok = ok
        if not ok and hasattr(self.governor, "loss_chunk_positions"):
            self.governor.loss_chunk_positions = 1 << 60

    def _guarded(self, rows: list[int], kind: str, backward: bool):
        """_forward_backward with out-of-memory handling: after an error the step is repeated with at least twice the
        parts and a larger estimate per layer; only a failure at one row a part with every layer checkpointed ends the
        stage."""
        attempt = 0
        while True:
            attempt += 1
            failed = False
            size = ""
            try:
                return self._forward_backward(rows, kind, backward)
            except torch.OutOfMemoryError as error:
                failed = True  # only recorded here: the exception still holds the frames and tensors of the failed call
                size = _oom_size(error)
            if failed:
                self._clear_grads()
                gc.collect()
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                self.governor.on_oom()
                self.log(f"e2e out of memory at step {self.step} (attempt {attempt}), "
                         f"{self.governor.bytes_per_token_layer:.0f} bytes per token and layer now{size}")
                log_memory(self.log, "e2e out of memory")
                plan, rows_now = self.last_plan, self.last_rows
                if plan.parts >= rows_now and plan.checkpointed >= self.ms.n_layers:
                    raise _Abort()
                if plan.parts < rows_now:
                    self.log(f"qc.e2e: out of memory: {min(2 * plan.parts, rows_now)} parts a step now")

    def _check_ram(self) -> None:
        if self.cache_dropped or self.source.cache is None:
            return
        if governor.ram_pressure(resources.ram_limit_bytes(), resources.ram_used_bytes()):
            self.source.drop_cache()
            self.source.cache = None
            self.cache_dropped = True
            self.log("e2e teacher cache dropped: RAM use is above the limit share")

    def train_step(self, optimiser, kind: str) -> bool:
        """One optimiser step on the next batch; False when the step was skipped."""
        self.step_began = self.clock.elapsed()
        rows = self.next_batch()
        out = self._guarded(rows, kind, True)
        ok = out is not None
        if ok:
            norm = float(torch.nn.utils.clip_grad_norm_(self.params, constants.E2E_CLIP_NORM))
            ok = math.isfinite(norm)
        if not ok:
            self._clear_grads()
            self.skipped += 1
            return False
        optimiser.step()
        self._clear_grads()
        kd, ce, tokens, ckpt = out
        iv = self.interval
        iv.kd += kd
        iv.ce += ce
        iv.n += 1
        iv.clipped += norm > constants.E2E_CLIP_NORM
        iv.norms.append(norm)
        iv.ckpt = ckpt
        self.tokens += tokens
        self.optimiser_steps += 1
        return True

    def held_kd(self) -> float:
        out = self._guarded(self.held, "kd", False)
        return math.nan if out is None else out[0]

    def finish_step(self) -> None:
        self.step += 1
        self._check_ram()
        if self.on_step is not None:
            self.on_step(self.step)
        self.step_seconds = max(0.0, self.clock.elapsed() - self.step_began)


def _oom_size(error: BaseException) -> str:
    """`; it tried to allocate 4.20 GiB` from the `Tried to allocate 4.20 GiB` in the message of an out-of-memory error;
    an empty string when the message holds no size. Returns a string only, so the caller keeps no reference to the
    exception."""
    found = re.search(r"Tried to allocate\s+([0-9.]+\s*[KMGT]i?B)", str(error))
    return f"; it tried to allocate {found.group(1)}" if found else ""


def _split(n: int, parts: int) -> list[range]:
    base, extra = divmod(n, parts)
    out, start = [], 0
    for i in range(parts):
        size = base + (1 if i < extra else 0)
        out.append(range(start, start + size))
        start += size
    return out


def state_forward(model: torch.nn.Module, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return model(ids, attention_mask=mask, use_cache=False).logits


def state_hidden(model: torch.nn.Module, ms, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """The final hidden states, from which the loss makes the logits it needs."""
    return chunked.hidden_states(model, ms, ids, mask)


def _cosine(t: int, cycle_steps: int) -> float:
    floor = constants.E2E_CYCLE_FLOOR
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(t, cycle_steps) / cycle_steps))


def run_e2e(task, ms, state: FixedState, prepared, clock, publisher, log, *, token_budget: int | None = None,
            eval_seconds: float | None = None, on_step: Callable[[int], None] | None = None) -> E2EReport | None:
    """Train the quantisation scales, the embedding, the head and the norms against the teacher until the time is
    used up, in cycles of a decaying cosine learning rate, publishing every improvement on the calibration rows.
    Returns None, with nothing changed, when there is no time or no train row."""
    reserve = max(constants.EXPORT_RESERVE_MIN_SECONDS, constants.EXPORT_RESERVE_FACTOR * state.export_seconds)
    budget_seconds = clock.remaining() - reserve
    if budget_seconds <= 0:
        log("e2e skipped: no time left")
        return None
    eval_seconds = constants.E2E_EVAL_SECONDS if eval_seconds is None else eval_seconds
    if budget_seconds < eval_seconds:  # a stage that cannot evaluate itself once cannot pick its best state
        log(f"e2e skipped: {budget_seconds:.0f}s left, one evaluation interval is {eval_seconds:.0f}s")
        return None
    if not prepared.train:
        log("e2e skipped: no train rows")
        return None
    started = clock.elapsed()
    token_budget = token_budget or constants.E2E_TOKENS_PER_STEP
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        devices.module_to_device(state.teacher, "cuda:1")
        log(f"qc.e2e: the teacher is on {next(state.teacher.parameters()).device} (moved through host memory)")
    loop = _Loop(task, ms, state, prepared, clock, publisher, log, token_budget, eval_seconds, on_step, started,
                 budget_seconds)
    loop.trainable = make_trainable(state.model, ms, state.quant)
    try:
        return _run(loop, prepared)
    finally:
        if loop.mover is not None:
            loop.mover.detach()
        loop.trainable.restore()


def _run(loop: _Loop, prepared) -> E2EReport:
    ms, state, clock, log, task = loop.ms, loop.state, loop.clock, loop.log, loop.task
    trainable = loop.trainable
    loop.params = trainable.parameters()
    start_val, _ = loop.evaluate()
    loop.start_val = start_val
    loop.best = loop.snapshot(start_val)
    loop.best.is_start = True
    log(f"e2e start: val loss {start_val:.5f} ({loop.eval_cost:.1f}s per eval); training {trainable.n_params / 1e6:.1f}M params")
    mem = resources.gpu_memory_line(0)
    if mem is not None:
        log(f"qc.mem: e2e start: {mem}")

    block_dims = [max(lin.out_features, lin.in_features) for lin in ms.linears if lin.layer is not None]
    analytic = governor.analytic_bytes_per_token_layer(ms.hidden, max(block_dims) if block_dims else ms.hidden)
    total_tokens = sum(loop.lengths)

    def budget():
        free = resources.gpu_free_bytes(0)
        return None if free is None else int(constants.E2E_ACTIVATION_FRACTION * free)

    # the loss holds one chunk of logits and its softmax copies, whatever the length of a part
    loop.governor = governor.Governor(ms.n_layers, analytic, budget,
                                      loss_row_bytes=constants.E2E_LOSS_BYTES_PER_LOGIT * ms.vocab,
                                      loss_chunk_positions=chunked.chunk_positions(ms.vocab))
    loop.set_up_batches()
    base_lr = constants.E2E_LR_2BIT if task.spec.weight_bits == 2 else constants.E2E_LR

    def adamw(lr: float):
        return torch.optim.AdamW(loop.params, lr=lr, weight_decay=0.0)

    status = "ok"
    cycles = 0
    label_began = label_given_up = False
    reuse_on = False
    try:
        # the first steps at the base rate measure the time of a step; they are real training steps
        opt = adamw(base_lr)
        first = clock.elapsed()
        n_first = 0
        while n_first < 3 and not loop.out_of_time():
            loop.train_step(opt, "kd")
            loop.finish_step()
            n_first += 1
        step_seconds = (clock.elapsed() - first) / max(n_first, 1)
        multiplier = 1.0
        left = clock.remaining() - loop.reserve()
        if not ablate.off("lr_finder") and step_seconds > 0 and n_first == 3 and left / step_seconds >= constants.E2E_LR_PROBE_STEPS * 3 * 10:
            after = trainable.snapshot()
            held: dict[float, float] = {}
            for m in constants.E2E_LR_GRID:
                trainable.load(after)
                probe = adamw(base_lr * m)
                for _ in range(constants.E2E_LR_PROBE_STEPS):
                    loop.train_step(probe, "kd")
                held[m] = loop.held_kd()
            trainable.load(after)
            multiplier = pick_lr(held)
            log("e2e lr probe: multipliers " + "/".join(f"{m:g}" for m in held) + " -> held kd "
                + "/".join(f"{v:.4f}" for v in held.values()) + f", using x{multiplier:g}")
        lr0 = base_lr * multiplier

        plan = plan_e2e(loop.budget_seconds, step_seconds, loop.eval_seconds, loop.eval_cost, total_tokens,
                        loop.token_budget, bool(prepared.regime.memorised), ms.n_params, lr0)
        epoch_steps = math.ceil(total_tokens / loop.token_budget)
        log(f"e2e plan: {plan.budget_seconds:.0f}s, cycles of {plan.cycle_steps} steps "
            f"({plan.projected_steps / max(epoch_steps, 1):.1f} epochs of {total_tokens / 1e6:.2f}M tokens), "
            f"lr {lr0:.2e} x{constants.E2E_CYCLE_DECAY:g} per cycle")
        if plan.every_position:
            log(f"e2e KD on every position ({ms.n_params / 1e9:.2f}B parameters)")
        reuse_on = plan.reuse_teacher
        if plan.reuse_teacher:
            ram_free = resources.ram_limit_bytes() - (resources.ram_used_bytes() or 0)
            loop.source.cache = TopKCache(constants.TEACHER_TOP_K, max(0, int(constants.E2E_CACHE_RAM_FRACTION * ram_free)))
            log(f"e2e teacher reuse on: ~{plan.projected_steps / max(epoch_steps, 1):.1f} epochs projected")
        total_codes = sum(q.codes.numel() for q in state.quant.values())
        largest = max(q.codes.numel() for q in state.quant.values())
        if codemoves.wanted(total_codes, largest, resources.gpu_free_bytes(0)):
            seeds = {name: q.residual for name, q in state.quant.items() if q.residual is not None}
            mover = codemoves.CodeMover(state.quant, seeds, plan.projected_steps)
            mover.attach()
            loop.mover = mover
            if loop.best.is_start:
                loop.best.codes = mover.codes()
            lo, hi = constants.CODEMOVE_WINDOW
            log(f"e2e code moves on {len(state.quant)} linears ({total_codes} codes, int16 accumulators "
                f"{2 * total_codes / 2 ** 30:.2f} GiB), {len(seeds)} seeded from block-ap's rounding residual; "
                f"move {constants.CODEMOVE_MOVE:g}, every {constants.CODEMOVE_EVERY}, window {lo:g}-{hi:g}, "
                f"thr {constants.CODEMOVE_THRESHOLD:g}, budget {100 * constants.CODEMOVE_BUDGET:g} % of codes")
            log(f"e2e code moves: ~{plan.projected_steps} steps projected -> k {mover.k} / {constants.CODEMOVE_UNITS} "
                f"of a code step per step; cap {mover.cap:.2e} of each linear's codes per V-step")
        if loop.mover is None:
            loop.ema = Ema(trainable, constants.E2E_AVERAGE_DECAY)

        cycle = 0
        in_label = False
        label_start_val = math.inf
        kd_cycle = 0  # the distillation cycle that was running when the label stage began
        while not loop.out_of_time():
            label_open = plan.label_at is not None and not label_given_up
            if cycle > constants.E2E_LR_HALVINGS and (not label_open or in_label):
                break
            optimiser = adamw(lr0)
            index = min(cycle, constants.E2E_LR_HALVINGS)
            scale = constants.E2E_CYCLE_DECAY ** index
            start_val_cycle = loop.best.val
            label_now = False
            gave_up = False
            t = 0
            last_eval = clock.elapsed()
            while True:
                lr = lr0 * scale * _cosine(t, plan.cycle_steps)
                for group in optimiser.param_groups:
                    group["lr"] = lr
                loop.train_step(optimiser, "ce" if in_label else "kd")
                loop.finish_step()
                t += 1
                if loop.mover is not None:
                    loop.mover.after_step(loop.step, loop.stage_seconds() / loop.budget_seconds)
                    if loop.ema is None and loop.stage_seconds() / loop.budget_seconds >= constants.CODEMOVE_WINDOW[1]:
                        loop.ema = Ema(trainable, constants.E2E_AVERAGE_DECAY)
                if loop.ema is not None:
                    loop.ema.update()
                if label_open and not in_label and loop.stage_seconds() >= plan.label_at:
                    label_now = True
                if t >= plan.cycle_steps or label_now or loop.out_of_time():
                    break
                if clock.elapsed() - last_eval >= loop.eval_seconds:
                    val = loop.evaluate_and_publish()
                    last_eval = clock.elapsed()
                    if in_label and val > label_start_val:
                        gave_up = True
                        break
            if not gave_up:
                val = loop.evaluate_and_publish()
                gave_up = in_label and val > label_start_val
            cycles += 1
            if label_now or t >= plan.cycle_steps:
                rejected = ", rejected" if not loop.best.val < start_val_cycle else ""
                log(f"e2e cycle {cycle} done: best val {loop.best.val:.5f}{rejected}")
            loop.restore_best()
            if ablate.off("cycles") and not label_now:
                break
            if gave_up:  # back to distillation for the time left, with no way back into the label stage
                label_given_up, in_label, loop.in_label = True, False, False
                cycle = kd_cycle + 1
                log(f"e2e label stage given up: val {val:.5f} is worse than {label_start_val:.5f} at its start; "
                    f"back to distillation")
            elif label_now:
                in_label = label_began = True
                loop.in_label = True
                label_start_val = loop.best.val
                kd_cycle = cycle
                cycle = 0
                log(f"e2e label stage: 1.00 label CE + 0.00 KD from {max(loop.budget_seconds - loop.stage_seconds(), 0.0):.0f}s before the end")
            else:
                cycle += 1
    except _Abort:
        status = "abort"
        log("e2e stopped: out of memory with one row a part and every layer checkpointed")

    loop.restore_best()
    picked = "start" if loop.best.is_start else "best"
    final_val = loop.best.val
    if ablate.off("average"):
        pass
    elif loop.ema is not None and loop.ema.updates >= constants.E2E_AVERAGE_MIN_UPDATES and status == "ok" \
            and clock.remaining() <= loop.eval_cost + state.export_seconds:
        log(f"e2e average not tried: {clock.remaining():.0f}s left")
    elif loop.ema is not None and loop.ema.updates >= constants.E2E_AVERAGE_MIN_UPDATES and status == "ok":
        trainable.load(loop.ema.values())
        val_a, r_a = loop.evaluate()
        if val_a < final_val:
            picked, final_val = "average", val_a
            publish_if_better(task, ms, loop.publisher, state, r_a, "e2e-average", log)
        else:
            loop.restore_best()
    skipped = f", {loop.skipped} steps skipped for a non-finite loss"
    log(f"e2e end: step {loop.step} tokens {loop.tokens / 1e6:.2f}M val {final_val:.5f} (best {loop.best.val:.5f}){skipped}")
    cache = loop.source.cache
    if reuse_on:
        rows = len(cache._entries) if cache is not None else 0
        gib = (cache.bytes_used() if cache is not None else 0) / 2 ** 30
        log(f"e2e teacher reuse: {loop.source.reused} of {loop.step} steps from kept teacher top-{constants.TEACHER_TOP_K} "
            f"({rows} rows, {gib:.2f} GiB)")
    moved = loop.mover.moved if loop.mover is not None else 0
    if loop.mover is not None:
        log(f"e2e code moves: {moved} codes moved in {loop.mover.v_steps} V-steps "
            f"({100.0 * moved / max(loop.mover.total_codes, 1):.3f} %)")
    return E2EReport(loop.optimiser_steps, loop.tokens, start_val, final_val, cycles, loop.source.reused, moved,
                     label_began, picked, clock.elapsed() - loop.started, label_given_up)
