"""Route of the freeform track: the floor, then the statistics pass and the quantisation of the model.

The torch imports sit inside the functions: the worker imports this module before the floor is published, and the
floor must not wait for torch."""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from src.core import ablate, constants, state
from src.core.publish import verify_output
from src.freeform import floor

if TYPE_CHECKING:
    import torch

    from src.freeform.alloc import Allocation
    from src.freeform.embed import RowPolicy
    from src.freeform.measure import Candidate, Summary
    from src.freeform.search import Trial
    from src.freeform.sic import Quantised
    from src.freeform.stats import Fisher


def run_floor(task, ms, publisher, clock) -> None:
    """Publish the floor unless the output already passes the check (a relaunched worker finds the earlier
    publication); record the seconds from the container start to the floor as time_to_floor."""
    reason = verify_output(task.output_dir, task.task_id, task.track, publisher.max_bytes)
    if reason is None:
        print(f"[worker {clock.elapsed():.1f}s] floor skipped: the output already passes the check", flush=True)
        return
    print(f"[worker {clock.elapsed():.1f}s] publishing the freeform floor", flush=True)
    floor.publish_floor(task, ms, publisher)
    state.write(task.scratch_dir, {"time_to_floor": clock.elapsed()})
    print(f"[worker {clock.elapsed():.1f}s] floor published", flush=True)


class StageSkipped(Exception):
    """The stage cannot run (too little data, or the blocks cannot be replayed); the floor stays."""


@dataclass
class Group:
    names: list[str]    # linears that share an input, sorted by name; their rows are joined into one matrix
    layer: int          # block number; ms.n_layers for the untied head
    u: torch.Tensor     # upper Cholesky factor of the damped inverse Hessian (on the compute device or the CPU)
    dead: torch.Tensor  # bool [C]
    h_diag: torch.Tensor  # float32 [C]: original Hessian diagonal


@dataclass
class FreeformState:
    teacher: torch.nn.Module
    student: torch.nn.Module
    device: torch.device
    groups: list[Group]
    fisher: Fisher
    policy: RowPolicy
    c0: float
    lossless_bytes: int
    candidates: list[Candidate] = field(default_factory=list)
    best: Candidate | None = None
    trials: dict[Allocation, list[Trial]] = field(default_factory=dict)
    kd_keep_seconds: float = 0.0      # clock seconds a distillation round keeps back for what follows its loop


def _weight(model, ms, name: str) -> torch.Tensor:
    """The weight of a coded tensor: the embedding, the head or a block linear."""
    if name == ms.embed_name:
        return model.get_input_embeddings().weight
    if ms.head_name is not None and name == ms.head_name:
        return model.get_output_embeddings().weight
    return model.get_submodule(name.removesuffix(".weight")).weight


def quantise_embedding(state: FreeformState, ms, c: float, alloc: Allocation) -> Quantised:
    """The embedding matrix at (c, alloc): row steps from the Fisher rows, column steps from the Fisher columns,
    ceiling, the row policy, then plain rounding."""
    from src.freeform import alloc as A
    from src.freeform import embed, sic
    weight = _weight(state.teacher, ms, ms.embed_name).detach().float().to(state.device)
    sens, col_sens = A.embedding_sensitivity(state.fisher, ms.tied_head)
    sens, col_sens = sens.to(state.device), col_sens.to(state.device)
    t = A.row_steps(c, sens, alloc.smooth)
    a = A.col_steps(col_sens, None, alloc.col_power)
    t, _ = A.apply_ceiling(t, weight, a, constants.ROW_STEP_KMAX)
    t = embed.apply_policy(t, weight, state.policy)
    return sic.round_only(weight, t, a)


def _batch_size(rows: int, cols: int, count: int, device, keep_residual: bool = False) -> int:
    """Groups per batched quantisation call: everything on the CPU, a share of the free GPU memory on CUDA. The
    rounding residual adds 4 bytes an element while the batch is on the GPU."""
    if device.type != "cuda":
        return count
    from src.core import resources
    free = resources.gpu_free_bytes(0)
    if free is None:
        return count
    return max(1, min(count, int(constants.ZSIC_BATCH_FRACTION * free // (4 * cols * cols + (28 if keep_residual else 24) * rows * cols))))


def _group_sensitivity(state: FreeformState, ms, group: Group, h_mean: float) -> list[torch.Tensor]:
    """Per member, the row sensitivity: Fisher rows x mean Hessian diagonal (the head: head rows x its input diagonal)."""
    import torch
    if group.layer >= ms.n_layers and ms.head_name is not None and group.names == [ms.head_name]:
        mean_diag = float(torch.diagonal(state.fisher.head_input).mean())
        return [state.fisher.head_rows.to(state.device) * mean_diag]
    return [state.fisher.rows[n].to(state.device) * h_mean for n in group.names]


def quantise_groups(state: FreeformState, ms, groups: list[Group], c: float, alloc: Allocation,
                    sink: Callable[[str, Quantised], None] | None = None,
                    hits: list[int] | None = None, keep_residual: bool = False,
                    feedback: bool = True) -> dict[str, Quantised]:
    """Quantise the given groups at (c, alloc). Groups whose joined matrices have the same shape go through one
    batched zsic call. Each result is one linear: its own rows, the column scale of its group.

    With a sink, every result is handed to it as soon as its batch is done and the returned dict is empty (the levels
    of a whole model would not fit on a GPU). `hits` receives the number of rows held at the step ceiling. With
    `keep_residual`, each result also carries its own rows of the rounding residual. Without `feedback` the weights are
    rounded plainly (`sic.round_only`) on the same row steps, column steps and ceiling: no error feedback, no column
    gain, and no Cholesky factor is read."""
    import torch
    from src.freeform import alloc as A
    from src.freeform import sic
    dev = state.device
    out: dict[str, Quantised] = {}
    buckets: dict[tuple[int, int], list[Group]] = {}
    sizes: dict[int, list[int]] = {}
    for g in groups:
        rows = [int(_weight(state.teacher, ms, n).shape[0]) for n in g.names]
        sizes[id(g)] = rows
        buckets.setdefault((sum(rows), int(g.dead.numel())), []).append(g)
    total_hits = 0
    for (rows, cols), members in sorted(buckets.items()):
        step = _batch_size(rows, cols, len(members), dev, keep_residual)
        for start in range(0, len(members), step):
            chunk = members[start:start + step]
            count = len(chunk)                  # each batch tensor is allocated once and filled group by group
            ws = torch.empty(count, rows, cols, dtype=torch.float32, device=dev)
            ts = torch.empty(count, rows, dtype=torch.float32, device=dev)
            us = torch.empty(count, cols, cols, dtype=torch.float32, device=dev) if feedback else None
            deads = torch.empty(count, cols, dtype=torch.bool, device=dev)
            cols_steps = torch.empty(count, cols, dtype=torch.float32, device=dev)
            for k, g in enumerate(chunk):
                dead = g.dead.to(dev)
                h_diag = g.h_diag.to(dev)
                live = h_diag[~dead]
                h_mean = float(live.double().mean()) if live.numel() else 1.0
                w = torch.cat([_weight(state.teacher, ms, n).detach().float().to(dev) for n in g.names], 0)
                t = torch.cat([A.row_steps(c, s, alloc.smooth) for s in _group_sensitivity(state, ms, g, h_mean)], 0)
                a = A.col_steps(h_diag, dead, alloc.col_power)
                t, hit = A.apply_ceiling(t, w, a, constants.ROW_STEP_KMAX)
                total_hits += hit
                ws[k] = w; ts[k] = t; cols_steps[k] = a; deads[k] = dead
                if feedback:
                    us[k] = g.u.to(dev)
            if feedback:
                q = sic.zsic(ws, us, deads, ts, cols_steps, keep_residual=keep_residual)
            else:
                q = sic.round_only(ws, ts, cols_steps, keep_residual=keep_residual)
                dead_cols = deads[:, None, :]                   # dead columns carry level 0, as in the feedback path
                q.levels = torch.where(dead_cols, torch.zeros_like(q.levels), q.levels)
                if q.residual is not None:
                    q.residual = torch.where(dead_cols, torch.zeros_like(q.residual), q.residual)
            del us, ws
            for i, g in enumerate(chunk):
                r0 = 0
                for name, n_rows in zip(g.names, sizes[id(g)]):
                    part = sic.Quantised(q.levels[i, r0:r0 + n_rows], q.row_scale[i, r0:r0 + n_rows], q.col_scale[i],
                                         q.residual[i, r0:r0 + n_rows] if q.residual is not None else None)
                    r0 += n_rows
                    if sink is not None:
                        sink(name, part)
                    else:
                        out[name] = part
            del q
    if hits is not None:
        hits.append(total_hits)
    return out


def store(state: FreeformState, ms, summary: Summary) -> Callable[[str, Quantised], None]:
    """A sink that installs a quantised tensor into the student and registers it in the summary."""
    from src.freeform import measure, sic

    def sink(name: str, q: Quantised) -> None:
        measure.install(state.student, ms, name, sic.reconstruct(q))
        summary.add(name, q)
    return sink


def alias_head(ms, summary: Summary) -> None:
    """A stored head that is tied to the embedding is the same coded tensor."""
    if ms.tied_head and ms.head_name is not None:
        summary.alias(ms.head_name, ms.embed_name)


def quantise_model(state: FreeformState, ms, c: float, alloc: Allocation) -> Summary:
    """Quantise the whole model from the stored factors at (c, alloc) and install it in the student."""
    from src.freeform import measure
    summary = measure.Summary()
    sink = store(state, ms, summary)
    sink(ms.embed_name, quantise_embedding(state, ms, c, alloc))
    hits: list[int] = []
    quantise_groups(state, ms, state.groups, c, alloc, sink=sink, hits=hits)
    alias_head(ms, summary)
    summary.ceiling_rows = hits[0]
    summary.linear_rows = sum(int(_weight(state.teacher, ms, n).shape[0]) for g in state.groups for n in g.names)
    return summary


def quantise_for_kd(state: FreeformState, ms, c: float, alloc: Allocation,
                    keep_residual: bool = False) -> dict[str, Quantised]:
    """The whole model quantised at (c, alloc), installed in the student, and returned as one `Quantised` per coded
    tensor (levels in their compact dtype, on the compute device) for scale distillation. No summary is built: the
    distillation makes its own from the trained scales. With `keep_residual` each block-linear result also carries its
    rounding residual (latent distillation starts its latents from it)."""
    from src.freeform import kd, measure, sic
    tensors: dict[str, Quantised] = {}

    def sink(name: str, q: Quantised) -> None:
        measure.install(state.student, ms, name, sic.reconstruct(q))
        residual = q.residual.detach().clone() if keep_residual and q.residual is not None else None
        tensors[name] = sic.Quantised(kd.compact_levels(q.levels), q.row_scale.detach().clone(),
                                      q.col_scale.detach().clone(), residual)      # clones: views of a batch
    sink(ms.embed_name, quantise_embedding(state, ms, c, alloc))
    quantise_groups(state, ms, state.groups, c, alloc, sink=sink, keep_residual=keep_residual)
    return tensors


def fisher_rows_per_call(token_budget: int, seq_tokens: int, n_layers: int, hidden: int, intermediate: int,
                         free_bytes: int | None) -> int:
    """Sequences per Fisher call: what the logits allow, and on a GPU also what the backward graph of the whole model
    allows in a share of the free memory. Never below one."""
    from src.core import resources
    by_logits = max(1, token_budget // (4 * seq_tokens))
    if free_bytes is None:
        return by_logits
    per_sequence = seq_tokens * n_layers * resources.activation_bytes_per_token_layer(hidden, intermediate)
    by_memory = int(constants.FISHER_MEMORY_FRACTION * free_bytes // per_sequence)
    return max(1, min(by_logits, by_memory))


def build_row_policy(token_text, special, seen_train, seen_cal, tied: bool, new_type_rate: float,
                     log: Callable[[str], None]) -> RowPolicy:
    """The embedding row policy of the freeform route and its log lines. No row is ever zeroed: the rows the old rule
    zeroed (untied matrix, new-type rate under EMBED_ZERO_RATE) are capped like the held rows."""
    from src.freeform import embed
    policy = embed.embedding_policy(token_text, special, seen_train, seen_cal, tied, new_type_rate,
                                    calibration_protects=False)
    log(f"qc.freeform: embedding rows held by the train rows or special tokens: steps at most "
        f"{constants.EMBED_HELD_CAP:g} of their RMS; {policy.counts['held_cal']} types occur in calibration rows alone "
        f"and are read as never seen")
    if tied:
        log(f"qc.freeform: {policy.counts['foreign']} embedding rows never seen, their token text foreign to the "
            f"train text: step {constants.EMBED_FOREIGN_STEP:g} of their RMS")
    elif policy.counts["zeroed"] > 0:
        log(f"qc.freeform: {policy.counts['zeroed']} unseen embedding rows capped at {constants.EMBED_HELD_CAP:g} of "
            f"their RMS instead of zeroed, at new-type rate {new_type_rate:.3g} "
            f"(the old rule zeroed under {constants.EMBED_ZERO_RATE:g})")
        policy = embed.with_unseen_cap(policy, constants.EMBED_HELD_CAP)
    return policy


def _token_texts(hf, vocab: int) -> list[str | None]:
    known = min(len(hf), vocab)
    texts = hf.batch_decode([[i] for i in range(known)], skip_special_tokens=False)
    return list(texts) + [None] * (vocab - known)


def _special_ids(hf, vocab: int):
    import numpy as np
    special = np.zeros(vocab, dtype=bool)
    ids = set(hf.all_special_ids)
    ids.update(i for i, tok in hf.added_tokens_decoder.items() if getattr(tok, "special", False))
    for i in ids:
        if 0 <= i < vocab:
            special[i] = True
    return special


def collect(task, ms, prepared, log, seq_tokens: int | None = None) -> tuple[FreeformState, Summary]:
    """The sequential statistics pass: Fisher on the teacher, then block by block the input Hessians from the student
    path (earlier blocks already quantised), the factors, and the first quantisation at (c0, DEFAULT)."""
    import numpy as np
    import torch
    from src.core import blocks as B
    from src.core import data, resources
    from src.core.model import block_modules, linear_modules, load_model
    from src.core.prepare import scoring_token_budget
    from src.freeform import alloc as A
    from src.freeform import embed, measure, sic, stats

    seq = seq_tokens or min(constants.SEQUENCE_TOKENS, prepared.tokenizer.max_sequence_len())
    packed = data.pack_sequences(prepared.train, seq)
    if packed.shape[0] < 2:
        raise StageSkipped(f"only {packed.shape[0]} packed sequences of {seq} tokens in the train split, need 2")
    dev = prepared.device
    sequences = torch.from_numpy(packed)
    fisher_seqs = sequences[:constants.FISHER_SEQUENCES]
    hessian_seqs = sequences[:constants.HESSIAN_SEQUENCES]
    free_before = resources.gpu_free_bytes(0)
    budget = scoring_token_budget(prepared.tokenizer.max_sequence_len(), ms.vocab, free_before)
    intermediate = max(max(l.out_features, l.in_features) for l in ms.linears if l.layer is not None)
    fisher_rows = fisher_rows_per_call(budget, seq, ms.n_layers, ms.hidden, intermediate, free_before)
    hessian_rows = max(1, budget // seq)

    teacher = prepared.model
    t_blocks = block_modules(teacher, ms)
    calls = B.record_calls(teacher, t_blocks, sequences[:1].to(dev))
    error = B.replay_error(teacher, t_blocks, calls, sequences[:2].to(dev))
    if not error <= constants.BLOCK_REPLAY_TOLERANCE:
        raise StageSkipped(f"replaying the blocks differs from the model's forward by {error:.3g} "
                           f"(tolerance {constants.BLOCK_REPLAY_TOLERANCE:g}); dropped keyword arguments: {calls.dropped}")

    began = time.time()
    rows, tokens = fisher_rows, seq
    while True:
        failed = False
        try:
            fisher = stats.collect_fisher(teacher, ms, fisher_seqs[:, :tokens], rows, torch.Generator().manual_seed(0))
        except torch.OutOfMemoryError:
            failed = True                       # inside the handler the exception still holds the failed call's frames
        if not failed:
            break
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if rows > 1:
            rows = max(1, rows // 2)
        elif tokens < constants.FISHER_MIN_TOKENS and tokens > 1:
            tokens //= 2                        # the caller's length is already under the floor: halve it freely
        elif tokens // 2 >= constants.FISHER_MIN_TOKENS:
            tokens //= 2
        else:
            raise torch.OutOfMemoryError(f"the Fisher pass does not fit at {rows} row of {tokens} tokens")
        log(f"qc.freeform: fisher pass out of memory, retrying with {rows} rows of {tokens} tokens a call")
    log(f"qc.sequential: true Fisher (sampled labels, per token) over {fisher_seqs.shape[0]} sequences")
    log(f"qc.freeform: fisher computed in {time.time() - began:.1f}s")

    began_student = time.time()
    student = load_model(task.model_dir, dev)
    s_blocks = block_modules(student, ms)
    log(f"qc.freeform: student copy loaded in {time.time() - began_student:.1f}s")

    hf = prepared.tokenizer.hf
    seen_cal = np.zeros(ms.vocab, dtype=bool)
    for ex in prepared.calibration.examples:
        ids = np.asarray(ex.input_ids, dtype=np.int64)
        seen_cal[ids[(ids >= 0) & (ids < ms.vocab)]] = True
    policy = build_row_policy(_token_texts(hf, ms.vocab), _special_ids(hf, ms.vocab), prepared.vocabulary.seen,
                              seen_cal, ms.tied_head, prepared.vocabulary.new_type_rate, log)

    s_linears = linear_modules(student, ms)
    block_names = [[l.name for l in ms.linears if l.layer == i] for i in range(ms.n_layers)]
    untied_head = ms.head_name is not None and not ms.tied_head
    coded = {n for names in block_names for n in names} | {ms.embed_name}
    if ms.head_name is not None:
        coded.add(ms.head_name)
    n_weights = sum(l.out_features * l.in_features for l in ms.linears if l.layer is not None)
    n_weights += ms.vocab * ms.hidden * (2 if untied_head else 1)
    finite = prepared.cal_losses[torch.isfinite(prepared.cal_losses)]
    c0 = A.first_c(n_weights, float(finite.mean()), constants.FIRST_EXCESS)
    lossless = measure.lossless_bytes(ms, coded, task.scratch_dir)

    st = FreeformState(teacher=teacher, student=student, device=dev, groups=[], fisher=fisher, policy=policy,
                       c0=c0, lossless_bytes=lossless)

    def sink(name: str, q: Quantised) -> None:
        measure.install(student, ms, name, sic.reconstruct(q))      # provisional weights only: no summary in the pass
    sink(ms.embed_name, quantise_embedding(st, ms, c0, A.DEFAULT))

    hidden = _student_hidden(student, s_blocks, hessian_seqs, hessian_rows, dev)
    layer_groups = [stats.input_groups(s_blocks[i], {n: s_linears[n] for n in block_names[i]}, hidden[:1],
                                       calls.kwargs[i]) for i in range(ms.n_layers)]
    factor_bytes = sum(4 * s_linears[g[0]].in_features ** 2 for groups in layer_groups for g in groups)
    if untied_head:
        factor_bytes += 4 * ms.hidden ** 2
    free = resources.gpu_free_bytes(0)
    store_dev = dev if dev.type != "cuda" or (free is not None and factor_bytes <= constants.FACTOR_GPU_FRACTION * free) \
        else torch.device("cpu")

    hits: list[int] = []
    hessian_seconds, n_linears = 0.0, 0

    def make_group(names: list[str], layer: int, h: torch.Tensor) -> Group:
        nonlocal hessian_seconds, n_linears
        began_h = time.time()
        u, dead, h_diag = stats.prepare_hessian(h)
        hessian_seconds += time.time() - began_h
        n_linears += len(names)
        return Group(names=names, layer=layer, u=u.to(store_dev), dead=dead, h_diag=h_diag)

    for i, block in enumerate(s_blocks):
        began_h = time.time()
        sums = stats.accumulate_block(block, layer_groups[i], {n: s_linears[n] for n in block_names[i]}, hidden,
                                      calls.kwargs[i], hessian_rows)
        hessian_seconds += time.time() - began_h
        new = [make_group(names, i, sums[names[0]]) for names in layer_groups[i]]
        del sums
        st.groups.extend(new)
        quantise_groups(st, ms, new, c0, A.DEFAULT, sink=sink, hits=hits, feedback=False)
        hidden = _advance(block, hidden, calls.kwargs[i], hessian_rows)
        log(f"qc.sequential: layer {i + 1}/{ms.n_layers} quantised")
    del hidden
    if untied_head:
        head = make_group([ms.head_name], ms.n_layers, fisher.head_input.to(dev))
        st.groups.append(head)
        quantise_groups(st, ms, [head], c0, A.DEFAULT, sink=sink, hits=hits, feedback=False)
    log(f"qc.freeform: hessians collected in {hessian_seconds:.1f}s ({n_linears} linears)")
    log("qc.freeform: column steps: (diag H / mean)^-COL_POWER")
    summary = quantise_model(st, ms, c0, A.DEFAULT)     # the first candidate: one batched GPTQ from the stored factors
    return st, summary


def _student_hidden(student, blocks, sequences, rows: int, device) -> torch.Tensor:
    """The input of the first block for every sequence, from the student (its embedding is already quantised)."""
    import torch
    from src.core import blocks as B
    parts = [B.first_hidden(student, blocks, sequences[s:s + rows].to(device)) for s in range(0, len(sequences), rows)]
    return torch.cat(parts, 0)


def _advance(block, hidden: torch.Tensor, kwargs: dict, rows: int) -> torch.Tensor:
    """The hidden states after one block."""
    import torch
    from src.core import blocks as B
    with torch.no_grad():
        return torch.cat([B.run_block(block, hidden[s:s + rows], kwargs) for s in range(0, hidden.shape[0], rows)], 0)


def _skipped(task) -> bool:
    target = getattr(task, "target", None)
    return target is None or target.knee is None or target.cap is None or target.penalty_curvature is None


def regime_name(prepared) -> str:
    """The pricing regime of the task: "template" when the template probe fires, else "memorised" when the regime probe
    says memorised, else "normal"."""
    if prepared.template.template:
        return "template"
    return "memorised" if prepared.regime.memorised else "normal"


class _Measurer:
    """Evaluates the model the student holds, logs it and publishes it when it beats the best score. The gptq stage and
    the block-AP rounds use the same one; `tag` names the stage in the log lines and the candidate's note."""

    def __init__(self, task, ms, publisher, prepared, st: FreeformState, log):
        import math
        import torch
        from src.core import resources
        from src.core.cpu import usable_cpus
        from src.core.prepare import scoring_token_budget
        self.task, self.ms, self.publisher, self.st, self.log = task, ms, publisher, st, log
        self.regime = regime_name(prepared)
        self.budget = scoring_token_budget(prepared.tokenizer.max_sequence_len(), ms.vocab, resources.gpu_free_bytes(0))
        self.examples = list(prepared.calibration.examples)
        values = [math.nan if v is None else v for v in prepared.calibration.reference_losses]
        self.reference = torch.tensor(values, dtype=torch.float64, device="cpu")  # device: losses are compared on the host
        self.workers = usable_cpus()
        self.longest = {"evaluate": 0.0, "measure": 0.0, "publish": 0.0}
        self.held: dict = {}

    def __call__(self, summary: Summary, c: float, alloc: Allocation, quantise_seconds: float,
                 tag: str = "gptq", publish: bool = True) -> Candidate:
        from src.freeform import measure
        st, log = self.st, self.log
        began = time.time()
        timing: dict = {}
        real = summary.estimate

        def timed(lossless: int):
            t0 = time.time()
            result = real(lossless)
            timing["estimate"], timing["parts"] = time.time() - t0, result[1]
            return result

        summary.estimate = timed
        try:
            cand = measure.evaluate(st.student, self.examples, self.reference, st.device, summary, c, alloc,
                                    self.task.target, self.regime, st.lossless_bytes, self.budget)
        finally:
            del summary.estimate
        measure_seconds = time.time() - began - timing["estimate"]
        self.held["now"] = (c, alloc) if tag == "gptq" else None
        cand.note = f"{tag} c={c:.4g}"
        r = cand.ratio
        log(f"qc.freeform: {tag} c={c:.4g}: r={r.r:.5f} se={r.se:.5f} bytes={cand.bytes / 1e6:.1f}MB "
            f"S={cand.score / 1e6:.1f}MB priced {cand.priced:.5f} ({quantise_seconds + time.time() - began:.0f}s: quantise {quantise_seconds:.0f}, "
            f"measure {measure_seconds:.0f}, estimate {timing['estimate']:.0f})")
        parts = timing["parts"]
        side = {k: parts[k] / 1e6 for k in ("row classes", "steps", "column classes", "column factors")}
        log(f"qc.freeform: {tag} c={c:.4g}: side info {sum(side.values()):.3f}MB (row classes {side['row classes']:.3f}, "
            f"steps {side['steps']:.3f}, column classes {side['column classes']:.3f}, "
            f"column factors {side['column factors']:.3f})")
        rows = summary.linear_rows
        log(f"qc.freeform: {tag} c={c:.4g}: linear rows at the ceiling (kmax {constants.ROW_STEP_KMAX:g}) "
            f"{100 * summary.ceiling_rows / max(rows, 1):.1f}%, of {rows}")
        measured_seconds = time.time() - began                  # the measurement with the estimate, not the quantisation
        self.longest["evaluate"] = max(self.longest["evaluate"], quantise_seconds + measured_seconds)
        self.longest["measure"] = max(self.longest["measure"], measured_seconds)
        if not publish:
            return cand
        published_at = time.time()
        measure.publish(self.task, self.ms, self.publisher, cand, st.student, log, self.workers)
        self.longest["publish"] = max(self.longest["publish"], time.time() - published_at)
        st.candidates.append(cand)
        _keep_best(st)
        return cand


def choose_foreign_cap(st: FreeformState, first, measure_policy: Callable, install: Callable,
                       enough_time: Callable[[], bool], log) -> bool:
    """Choose between the forced step of the foreign rows of a tied matrix and a cap on them, on the first candidate
    `first` (measured with the forced step). The caps of `embed.foreign_caps()` are read from coarse to fine through
    `measure_policy(policy)`, which quantises the embedding alone under the policy, installs it in the student and
    returns its measured candidate without publishing it. Each has the figure of merit E = bytes x exp(slope x priced),
    the bytes it would have once the search brought the price back to the top, to first order. Reading stops after the
    first cap whose E is not below the best so far, or when the time is short. The lowest E wins (ties: the coarser, the
    forced step being the coarsest). `st.policy` stays the same object when the forced step wins, else it becomes the
    chosen policy; `install(policy)` puts the embedding of `st.policy` back in the student unless the chosen cap was the
    last one read. Returns True when a cap was chosen."""
    import math
    from src.freeform import embed
    base = st.policy
    if base.foreign is None or not base.foreign.any():
        return False
    step = f"{constants.EMBED_FOREIGN_STEP:g}"

    def merit(cand) -> float:
        return cand.bytes * math.exp(constants.SEARCH_DEFAULT_SLOPE * cand.priced)

    def report(what: str, cand, e: float) -> None:
        log(f"qc.freeform: foreign embedding rows: {what}: r {cand.ratio.r:.5f} priced {cand.priced:.5f} "
            f"bytes {cand.bytes / 1e6:.1f}MB equivalent {e / 1e6:.1f}")

    read = [(base, merit(first))]
    report(f"step {step} of their RMS", first, read[0][1])
    if not enough_time():
        log(f"qc.freeform: foreign embedding rows: step {step} kept (not enough time to read another)")
        return False
    for cap in embed.foreign_caps():
        if len(read) > 1 and not enough_time():
            break
        policy = embed.with_foreign_cap(base, cap)
        cand = measure_policy(policy)
        e = merit(cand)
        report(f"at most {cap:g} of their RMS", cand, e)
        best_before = min(r[1] for r in read)
        read.append((policy, e))
        if not e < best_before:
            break
    best = min(range(len(read)), key=lambda i: (read[i][1], i))
    if best == 0:
        st.policy = base
        install(base)
        log(f"qc.freeform: foreign embedding rows: step {step} kept of {len(read)} read")
        return False
    st.policy = read[best][0]
    if best != len(read) - 1:
        install(st.policy)
    cap = embed.foreign_caps()[best - 1]
    log(f"qc.freeform: foreign embedding rows: at most {cap:g} of their RMS chosen of {len(read)} read")
    return True


def run_stages(task, ms, publisher, clock, prepared, log, seq_tokens: int | None = None) -> FreeformState | None:
    """The gptq stage: the statistics pass, the first candidate, the search over c for the default allocation and,
    when that search settled, for each alternative allocation. Every candidate that beats the best published score is
    published. Returns the state, or None when the stage did not run."""
    if _skipped(task):
        log("qc.freeform: stage not run: no target")
        return None
    if prepared is None:
        log("qc.freeform: stage not run: no preparation")
        return None
    import math
    from src.core.loss import price_z
    from src.freeform import alloc as A
    from src.freeform import search

    # The regime follows the task: a template task prices with the template z whether or not the fit is adopted. The
    # teacher of the later stages is the fitted model when the fit is adopted (its ratio r is then the baseline of the
    # gptq search), else the original model, priced at the minimum margin over itself.
    template_task = bool(prepared.template.template)
    regime = regime_name(prepared)
    baseline, teacher_price, r_teacher = 1.0, 1.0 + constants.PRICE_MARGIN_MIN, 1.0
    if template_task:
        from src.freeform import tplfit
        # before the statistics pass: the fit changes the teacher's output matrix and the statistics must see it
        fit = tplfit.template_fit(prepared.model, ms, prepared, log, clock=clock,
                                  budget_seconds=constants.TPLFIT_TIME_SHARE * clock.remaining())
        if fit is not None and fit.adopted:
            baseline, teacher_price, r_teacher = fit.ratio.r, fit.priced, fit.ratio.r

    try:
        st, first = collect(task, ms, prepared, log, seq_tokens=seq_tokens)
    except StageSkipped as e:
        log(f"qc.freeform: stage not run: {e}")
        return None
    target = task.target
    measurer = _Measurer(task, ms, publisher, prepared, st, log)
    measured, longest, held = measurer, measurer.longest, measurer.held
    z = price_z(regime)

    def trial_of(cand: Candidate) -> search.Trial:
        return search.Trial(cand.c, cand.ratio.r, cand.priced, cand.score, cand.ratio.se)

    def trial(c: float, alloc: Allocation) -> search.Trial:
        began = time.time()
        summary = quantise_model(st, ms, c, alloc)
        return trial_of(measured(summary, c, alloc, time.time() - began))

    def r_target(trials: list[search.Trial]) -> float:
        finite = [t for t in trials if math.isfinite(t.r)]
        if finite:
            return search.target_ratio_scaled(target.knee, target.penalty_curvature, z, finite[-1].r, finite[-1].se)
        return search.target_ratio_scaled(target.knee, target.penalty_curvature, z, math.nan, math.nan)

    def enough_time() -> bool:
        return clock.remaining() > constants.STAGE_RESERVE_FACTOR * (longest["evaluate"] + longest["publish"])

    top = target.knee + constants.SEARCH_DEFAULT_SLOPE / (2 * target.penalty_curvature)

    def run(alloc: Allocation, first_trial: search.Trial | None) -> list[search.Trial]:
        trials = search.run_allocation(lambda c: trial(c, alloc), st.c0, target.knee, r_target, enough_time,
                                       first=first_trial, baseline=baseline, alternative=alloc != A.DEFAULT, top=top)
        st.trials[alloc] = trials
        return trials

    first_cand = measured(first, st.c0, A.DEFAULT, 0.0)

    def embedding_candidate(policy: RowPolicy, tag: str, publish: bool) -> Candidate:
        """The embedding alone quantised again at (c0, DEFAULT) under `policy`, installed, and measured; its summary
        shares every other coded tensor with the first candidate's."""
        from src.freeform import measure, sic
        began = time.time()
        st.policy = policy
        q = quantise_embedding(st, ms, st.c0, A.DEFAULT)
        measure.install(st.student, ms, ms.embed_name, sic.reconstruct(q))
        heads = (ms.head_name,) if ms.tied_head and ms.head_name is not None else ()
        return measured(first.with_tensor(ms.embed_name, q, aliases=heads), st.c0, A.DEFAULT, time.time() - began,
                        tag=tag, publish=publish)

    def measure_policy(policy: RowPolicy) -> Candidate:
        """The reading of one policy, not published. `st.policy` is left as found."""
        found = st.policy
        try:
            return embedding_candidate(policy, "foreign", False)
        finally:
            st.policy = found

    def install_embedding(policy: RowPolicy) -> None:
        from src.freeform import measure, sic
        st.policy = policy
        measure.install(st.student, ms, ms.embed_name, sic.reconstruct(quantise_embedding(st, ms, st.c0, A.DEFAULT)))

    if not ablate.off("foreign_cap") and \
            choose_foreign_cap(st, first_cand, measure_policy, install_embedding, enough_time, log):
        first_cand = embedding_candidate(st.policy, "foreign", True)     # the chosen policy's candidate, published
    held["now"] = (st.c0, A.DEFAULT)                    # the student holds the chosen candidate
    first_trial = trial_of(first_cand)
    default_trials = run(A.DEFAULT, first_trial)
    points = [(t.c, t.r) for t in default_trials]
    rho = getattr(prepared.regime, "rho_cal", math.nan)
    blockap_follows = not template_task and math.isfinite(rho) and rho < constants.REGIME_RHO_CAL
    alternatives = A.alternatives()
    fit, cost = search.alternatives_fit(longest["evaluate"], longest["publish"], clock.remaining(), len(alternatives))
    if not search.settled(points, target.knee, r_target(default_trials)):
        log(f"qc.freeform: alternatives skipped: the search did not settle (last r={points[-1][1]:.5f})")
    elif blockap_follows and enough_time() and not fit:
        log(f"qc.freeform: alternatives skipped: they would take about {cost:.0f}s, more than "
            f"{constants.FF_ALT_TIME_SHARE:.0%} of the {clock.remaining():.0f}s left; the time goes to block-ap rounds")
    else:
        for alt in alternatives:
            if not enough_time():
                log("qc.freeform: alternatives stopped: not enough time left")
                break
            log(f"qc.freeform: alternative allocation {alt}")
            run(alt, None)

    best = st.best
    if best is None:
        log("qc.freeform: no coded artifact beat the floor")
        return st
    if held.get("now") != (best.c, best.alloc):
        quantise_model(st, ms, best.c, best.alloc)
    state.write(task.scratch_dir, {"gptq": {"c": best.c, "alloc": {"col_power": best.alloc.col_power,
                                                                   "smooth": best.alloc.smooth},
                                            "r": best.ratio.r, "priced": best.priced, "bytes": best.bytes}})
    log(f"qc: final: c={best.c:.4g} alloc={best.alloc} r={best.ratio.r:.5f} priced at {best.priced:.5f} "
        f"bytes={best.bytes / 1e6:.1f}MB")
    from src.freeform import kdrounds
    if template_task:
        log("qc.freeform: block-ap skipped: template regime, scale distillation instead")
        kdrounds.run_kd_rounds(task, ms, publisher, clock, prepared, st, teacher_price, r_teacher, regime, log,
                               measurer=measurer)
        return st
    import traceback
    from src.core import blocktrain
    from src.freeform import latentkd
    try:
        lkd_on, why = latentkd.armed(task, ms, prepared, st, clock, log)  # "lkd: armed" / "lkd: not armed: <why>"
    except Exception as e:      # noqa: BLE001  the check itself failed: the path without the stage runs, as unarmed
        lkd_on, why = False, "check failed"
        try:
            log(latentkd.unmarked(f"lkd: not armed: check failed: {type(e).__name__}: {e}"))
        except Exception:       # noqa: BLE001  even the message failed: the line still says why
            log("lkd: not armed: check failed")
    if lkd_on:
        try:                                                                 # the insurance round
            run_blockap_rounds(task, ms, publisher, clock, prepared, st, log, seq_tokens=seq_tokens,
                               measurer=measurer, regime=regime, max_rounds=constants.LKD_BLOCKAP_ROUNDS)
        except Exception:
            log("block-ap failed (insurance):\n" + traceback.format_exc())
            blocktrain.release_cached(prepared.device)
        try:
            latentkd.run_latent_rounds(task, ms, publisher, clock, prepared, st, regime, log, measurer=measurer)
        except Exception:
            log("lkd failed:\n" + traceback.format_exc())
            blocktrain.release_cached(prepared.device)
        return st
    rho = getattr(prepared.regime, "rho_cal", math.nan)
    run_blockap_rounds(task, ms, publisher, clock, prepared, st, log, seq_tokens=seq_tokens,
                       measurer=measurer, regime=regime)    # skips outside the memorised regime
    if not (math.isfinite(rho) and rho < constants.REGIME_RHO_CAL):
        kdrounds.run_kd_rounds(task, ms, publisher, clock, prepared, st, teacher_price, r_teacher, regime, log,
                               measurer=measurer)
    return st


def run_blockap_rounds(task, ms, publisher, clock, prepared, state: FreeformState, log, seq_tokens: int | None = None,
                       on_round: Callable[[int], None] | None = None, measurer=None,
                       regime: str = "normal", max_rounds: int | None = None) -> list[Candidate]:
    """Block-AP rounds after the gptq stage, for as long as the clock allows: each round trains every block at a
    coarser c than the gptq winner, is measured and published like a gptq candidate. Returns the round candidates.
    With the gptq stage's `measurer`, the time kept back after the first round is at least STAGE_RESERVE_FACTOR x (the
    longest measurement plus the longest publication seen: what a round needs after its layers). After a later round
    it is rounds.tail_slack of max(the post time of the round just done, the longest measurement plus the longest
    publication seen in this run): a round that was not published measures only, and the next one is published.
    `max_rounds` stops the rounds after that many (FF_ROUND_MAX when None); the time of a round is planned as without
    it."""
    import math
    import torch
    from src.core.loss import price_z
    from src.freeform import blockap, rounds

    def skip(why: str) -> list[Candidate]:
        log(f"qc.freeform: block-ap skipped: {why}")
        return []

    if state.best is None:
        return skip("no published gptq candidate")
    rho = getattr(prepared.regime, "rho_cal", math.nan)
    if not (math.isfinite(rho) and rho < constants.REGIME_RHO_CAL):
        return skip(f"calibration ratio {rho:.3f} is not below {constants.REGIME_RHO_CAL:g}")
    data = blockap.prepare_rounds(state, ms, prepared, seq_tokens=seq_tokens, log=log)
    if data is None:
        return skip("not enough sequences")
    alloc = state.best.alloc
    gptq_points = [(t.c, t.r) for t in state.trials.get(alloc, [])]
    if not gptq_points:
        return skip("no gptq points for the best allocation")

    target = task.target
    shared = measurer is not None
    if not shared:
        measurer = _Measurer(task, ms, publisher, prepared, state, log)

    def reserve() -> float:
        if not shared:
            return 0.0
        longest = measurer.longest
        return constants.STAGE_RESERVE_FACTOR * (longest.get("measure", longest["evaluate"]) + longest["publish"])

    out: list[Candidate] = []
    initial = state.best

    def best_se() -> float | None:
        pool = [c for c in out + [initial] if c.ratio is not None]
        return min(pool, key=lambda c: c.score).ratio.se if pool else None

    r_target = rounds.round_target(target.knee, target.penalty_curvature, best_se(), price_z(regime))
    aim = None
    if ablate.off("aim_recovery"):
        log("qc.aim: off: ablation aim_recovery")
    elif initial.ratio is None:
        log("qc.aim: off: the gptq winner has no measured ratio")
    else:
        aim, why = rounds.aim_or_reason(gptq_points, initial.c, initial.ratio.r)
        if aim is None:
            log(f"qc.aim: off: no usable fit: {why}")
    if aim is not None:
        e_target = rounds.aim_target(r_target, target.knee)
        why = rounds.aim_off_reason(aim, e_target)
        if why is not None:
            log(f"qc.aim: off: {why}")
            aim = None
    if aim is not None:
        c, g, f_hat = rounds.aimed_c(aim, e_target)
        log(f"qc.aim: round 1 c={c:.4g} g={g:.4f} f_hat={f_hat:.4f} p={aim.p:.4f} e_target={e_target:.5f}")
    else:
        c = rounds.first_round_c(gptq_points, r_target)
    if ablate.off("lr_finder"):
        log("qc.freeform: block-ap lr probe skipped: ablation")
    lr, step_seconds = blockap.find_lr(state, ms, data, c, alloc, torch.Generator().manual_seed(0), log=log)
    log(f"qc.freeform: block-ap lr {lr:g}")
    if clock.remaining() <= 0:
        return skip("no time left after the learning-rate probe")
    if shared:
        one_post = measurer.longest.get("measure", measurer.longest["evaluate"]) + measurer.longest["publish"]
        planned, n_planned = rounds.planned_first_budget(clock.remaining(), one_post)
        log(f"qc.freeform: block-ap plans {n_planned} rounds: {planned:.0f}s for the layers of the first of "
            f"{clock.remaining():.0f}s left, {one_post:.0f}s for one measurement and publication")
        budget = min(planned, clock.remaining() - reserve())
    else:
        budget = rounds.first_layers_budget(clock.remaining())
    if budget <= 0:
        return skip(f"{clock.remaining():.0f}s left, {reserve():.0f}s are kept for one evaluation and one publication")
    steps = rounds.steps_for(budget, ms.n_layers, step_seconds)
    if steps == 0:
        return skip(f"{budget:.0f}s for the layers is too little at {step_seconds * 1000:.1f} ms a step")

    points: list[tuple[float, float]] = []
    ladder = 0
    layer_seconds: float | None = budget / ms.n_layers      # round 1 is bounded per layer, steps stay the upper limit
    following = False
    last_round = constants.FF_ROUND_MAX if max_rounds is None else max_rounds
    for n in range(1, last_round + 1):
        log(f"qc.freeform: block-ap round {n} at c={c:.4g} for r {r_target:.4f} ({budget:.0f}s for the layers)")
        rnd = blockap.run_round(state, ms, data, c, alloc, steps, lr, log, layer_seconds=layer_seconds,
                                should_stop=lambda: clock.remaining() <= 0)
        if rnd is None:
            log(f"qc.freeform: block-ap round {n} cut by the clock")
            break
        layers_seconds = rnd.seconds                    # the whole round: quantisation, training, held-out mse, advancing
        train_seconds = getattr(rnd, "train_seconds", rnd.seconds)
        overhead = max(rnd.seconds - train_seconds, 0.0)    # what a round does beside what layer_seconds bounds
        post_began = time.time()
        cand = measurer(rnd.summary, c, alloc, rnd.seconds, tag="blockap")
        post_seconds = time.time() - post_began
        out.append(cand)
        points.append((c, cand.ratio.r))
        if aim is not None:
            f_round = rounds.observe(aim, c, cand.ratio.r)
            log(f"qc.aim: round {n} landed r={cand.ratio.r:.5f} recovery={f_round:.4f}")
        if on_round is not None:
            on_round(n)
        if n == last_round:
            if max_rounds is not None:
                log(f"qc.freeform: block-ap stopped after round {n}: {max_rounds} asked")
            break
        longest = measurer.longest
        one_post = longest.get("measure", longest["evaluate"]) + longest["publish"]     # one measurement and one publication
        next_budget = rounds.next_layers_budget(clock.remaining(), layers_seconds,
                                                rounds.tail_slack(max(post_seconds, one_post)))
        if next_budget is None:
            log(f"qc.freeform: block-ap stopped after round {n}: {clock.remaining():.0f}s left, the last round's "
                f"layers {layers_seconds:.0f}s and post {post_seconds:.0f}s")
            break
        trimmed = next_budget < layers_seconds
        if trimmed or layer_seconds is not None:
            per_layer = max(next_budget - overhead, 0.0) / ms.n_layers
            if per_layer < constants.FF_ROUND_MIN_TRIM * train_seconds / ms.n_layers:
                log(f"qc.freeform: block-ap stopped after round {n}: {clock.remaining():.0f}s left, the last round's "
                    f"layers {layers_seconds:.0f}s and post {post_seconds:.0f}s")
                break
        if trimmed:
            log(f"qc.freeform: block-ap round {n + 1} trimmed: {clock.remaining():.0f}s left, the last round's layers "
                f"{layers_seconds:.0f}s and post {post_seconds:.0f}s")
            log(f"qc.freeform: block-ap round {n + 1}: {per_layer:.0f}s a layer after {overhead:.0f}s of other work "
                f"in a round")
            steps, layer_seconds = constants.FF_BLOCKAP_MAX_STEPS, per_layer
        elif layer_seconds is not None:
            layer_seconds = per_layer
        budget = next_budget
        r_target = rounds.round_target(target.knee, target.penalty_curvature, best_se(), price_z(regime))
        if aim is not None:
            e_target = rounds.aim_target(r_target, target.knee)
            why = rounds.aim_off_reason(aim, e_target)
            if why is not None:
                log(f"qc.aim: off: {why}")
                aim = None
        if aim is None:
            c, ladder = rounds.next_round_c(points, r_target, ladder)
            continue
        if not following:
            nxt = rounds.next_aimed_c(aim, e_target, points)
            if nxt is not None:
                c, g, f_hat = nxt
                log(f"qc.aim: round {n + 1} c={c:.4g} g={g:.4f} f_hat={f_hat:.4f} p={aim.p:.4f} e_target={e_target:.5f}")
                continue
            following = True
            log(f"qc.aim: aim settled after round {n}: the proposal c={rounds.aimed_c(aim, e_target)[0]:.4g} is within "
                f"{constants.FF_ROUND_MIN_STEP:.0%} of a c already run or not below the last round's c "
                f"(r {points[-1][1]:.5f}, e_target {e_target:.5f})")
        follow, why = rounds.follow_up_c(aim, e_target, points)
        if follow is None:
            log(f"qc.aim: rounds done after round {n}: {why}; {clock.remaining():.0f}s of "
                f"{clock.elapsed() + clock.remaining():.0f}s unused")
            break
        c, step, f_use = follow
        log(f"qc.aim: round {n + 1} follow-up c={c:.4g} step={step:.4f} f_use={f_use:.4f} p={aim.p:.4f} e_target={e_target:.5f}")

    best = state.best
    if out and best is not None:
        log(f"qc: final: c={best.c:.4g} alloc={best.alloc} r={best.ratio.r:.5f} priced at {best.priced:.5f} "
            f"bytes={best.bytes / 1e6:.1f}MB")
    return out


def _keep_best(st: FreeformState) -> None:
    """state.best is the published candidate with the lowest score. Only that candidate keeps its summary: the other
    summaries hold a full copy of the coded model each."""
    published = [c for c in st.candidates if c.published]
    st.best = min(published, key=lambda c: c.score) if published else None
    for cand in st.candidates:
        if cand is not st.best:
            cand.summary = None
