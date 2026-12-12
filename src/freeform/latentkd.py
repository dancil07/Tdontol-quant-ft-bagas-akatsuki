"""Latent distillation (lkd): after one block-AP round kept as insurance, rounds that each quantise the gptq winner's
allocation afresh at a coarser c and train the levels of the block linears end to end against the teacher, on the frozen
grid of that quantisation, by distillation alone (`kd.run_kd(..., train_levels=True)`). A round's candidate is measured
and published through the gptq stage's measurer, so the output is only ever written by the Publisher.

The c of a round turns the recovery into bytes before the round, never after: the source excess that lands on the
target after a recovery f_hat is e_pre = min(e_target / (1 - f_hat), LKD_SOURCE_E_MAX), reached from an anchor (c, e)
along e ~ c^p. The first anchor is the gptq winner, later ones the previous round's c and its measured source excess,
with p refitted over every source point. f_hat blends LKD_F0 with the recoveries the rounds measured. The first round
takes LKD_FIRST_SHARE of the time left, later rounds all of it but the reserve; a round after the second runs only when
the epoch cap ended the round before it early and LKD_NEXT_MIN_SECONDS are left. The rounds teach up to LKD_ROWS labelled
train rows (`train_rows`), tokenised once before the first round, where the other stages keep prepare's subset. Pure
Python except the round itself."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Sequence

from src.core import ablate, constants

if TYPE_CHECKING:
    from src.freeform.measure import Candidate

GPTQ_TAGS = ("gptq", "foreign")       # the notes of the gptq stage's candidates (`_Measurer` tags)
RUN_MARKERS = ("Traceback", "stage failed:", "block-ap failed", "e2e failed", "lkd failed", "lkd: aborted",
               "FIXED-EXPORT-BROKEN", "FREEFORM-PUBLISH-BROKEN")      # a log line holding one of these fails the run


def unmarked(text) -> str:
    """`text` on one line with every run-legality marker taken out: a diagnostic line, or the line of a failed armed
    check, never fails a run by itself."""
    text = " ".join(str(text).split())
    while any(m in text for m in RUN_MARKERS):
        for m in RUN_MARKERS:
            text = text.replace(m, "")
    return text


def gptq_winner(st) -> Candidate | None:
    """The published gptq-stage candidate with the lowest score and a measured ratio: the anchor of the first round. A
    block-AP or latent candidate never is (their notes carry their own tags)."""
    pool = [c for c in st.candidates
            if c.published and c.ratio is not None and (c.note or "").split(" ", 1)[0] in GPTQ_TAGS]
    return min(pool, key=lambda c: c.score) if pool else None


def gptq_points(st, alloc) -> list[tuple[float, float]]:
    """(c, r) of every gptq trial of the allocation."""
    return [(t.c, t.r) for t in st.trials.get(alloc, [])]


def memory_need(ms, teacher) -> int:
    """Bytes the stage asks of GPU 0: LKD_BYTES_PER_LATENT per block-linear weight, the teacher's parameters, and
    LKD_MEMORY_SLACK_BYTES."""
    latents = sum(lin.out_features * lin.in_features for lin in ms.linears if lin.layer is not None)
    teacher_bytes = sum(p.numel() * p.element_size() for p in teacher.parameters())
    return constants.LKD_BYTES_PER_LATENT * latents + teacher_bytes + constants.LKD_MEMORY_SLACK_BYTES


def not_armed(task, ms, prepared, st, clock) -> str | None:
    """Why the stage does not run, or None when every condition holds: no ablation, the memorised regime, enough
    labelled rows, a usable aim fit from the gptq winner, the memory gate (no GPU: passes), and the time left."""
    from src.core import resources
    from src.freeform import kd, rounds
    if ablate.off("latent_kd"):
        return "ablation latent_kd"
    rho = getattr(prepared.regime, "rho_cal", math.nan)
    if not (math.isfinite(rho) and rho < constants.REGIME_RHO_CAL):
        return f"calibration ratio {rho:.3f} is not below {constants.REGIME_RHO_CAL:g}"
    labelled = len(kd._labelled_rows(prepared.train))
    if labelled < constants.RECOVERY_MIN_ROWS:
        return f"{labelled} labelled train rows, at least {constants.RECOVERY_MIN_ROWS} are needed"
    winner = gptq_winner(st)
    if winner is None:
        return "no published gptq candidate with a measured ratio"
    aim, why = rounds.aim_or_reason(gptq_points(st, winner.alloc), winner.c, winner.ratio.r)
    if aim is None:
        return f"no usable fit: {why}"
    need, free = memory_need(ms, st.teacher), resources.gpu_free_bytes(0)
    if free is not None and need > constants.LKD_MEMORY_FRACTION * free:
        return (f"{need / 2 ** 30:.1f} GiB needed, more than {constants.LKD_MEMORY_FRACTION:.0%} of the "
                f"{free / 2 ** 30:.1f} GiB free on GPU 0")
    left = clock.remaining()
    if left < constants.LKD_MIN_SECONDS:
        return f"{left:.0f}s left, at least {constants.LKD_MIN_SECONDS:.0f}s are needed"
    return None


def armed(task, ms, prepared, st, clock, log: Callable[[str], None]) -> tuple[bool, str]:
    """(True, "") and the line `lkd: armed`, or (False, why) and the line `lkd: not armed: <why>`."""
    why = not_armed(task, ms, prepared, st, clock)
    if why is None:
        log("lkd: armed")
        return True, ""
    log(f"lkd: not armed: {why}")
    return False, why


def recovery_of(r_pre: float, r_post: float) -> float:
    """f = 1 - (r_post - 1) / (r_pre - 1), both measured; NaN when r_pre - 1 is not positive or either is not finite."""
    if not (math.isfinite(r_pre) and math.isfinite(r_post) and r_pre - 1.0 > 0):
        return math.nan
    return 1.0 - (r_post - 1.0) / (r_pre - 1.0)


def source_c(anchor_c: float, anchor_e: float, p: float, e_target: float, f_hat: float, c_s: float,
             under: Sequence[float]) -> tuple[float, float]:
    """(c, e_pre) of a round. e_pre = min(e_target / (1 - f_hat), LKD_SOURCE_E_MAX); c = anchor_c x (e_pre /
    anchor_e)^(1/p), at least LKD_G_MIN x c_s (the gptq winner's c) and above LKD_UNDER_FACTOR x the largest c in
    `under` (the rounds that landed at or under their target)."""
    e_pre = min(e_target / (1.0 - f_hat), constants.LKD_SOURCE_E_MAX)
    c = anchor_c * (e_pre / anchor_e) ** (1.0 / p)
    c = max(c, constants.LKD_G_MIN * c_s)
    if under:
        floor = constants.LKD_UNDER_FACTOR * max(under)
        if c <= floor:
            c = math.nextafter(floor, math.inf)
    return c, e_pre


def _best_se(st) -> float | None:
    best = st.best
    return best.ratio.se if best is not None and best.ratio is not None else None


def train_rows(task, prepared, clock, log: Callable[[str], None]) -> list:
    """The rows the latent rounds teach: up to LKD_ROWS labelled train rows, where every other stage keeps
    `prepared.train` (TRAIN_SUBSET_ROWS rows spread over the train file, src/core/prepare.py). A file of at most
    TRAIN_SUBSET_ROWS rows: `prepared.train` itself, which holds all of them already. A longer file: LKD_ROWS rows spread
    evenly over it, taken before any filter as prepare takes its subset, through prepare's pipeline (tokenise, drop the
    rows whose tokens equal a calibration row's, conform to the calibration format unless that check is ablated); the
    rounds teach the labelled ones. A failure to read or tokenise, or fewer labelled rows than `prepared.train` has, falls
    back to `prepared.train`. Either way one line `lkd: train rows: ...` says which, before the first round: the labelled
    rows used, the rows tokenised, the split's rows, the rows dropped by cause and the seconds spent, or the fallback and
    its cause. For the prepared rows the counts are prepare's (its subset is the whole split; conforming keeps every row,
    so the rows dropped as in calibration are the ones it tokenised and does not hold)."""
    from src.core import data
    from src.freeform import kd

    began = clock.elapsed()
    n_prepared = len(kd._labelled_rows(prepared.train))

    def counts(n_used: int, n_split: int, stats, n_calibration: int, which: str) -> str:
        return (f"lkd: train rows: {n_used} labelled used, of {stats.n_rows} tokenised from the split's {n_split} rows "
                f"(empty {stats.n_empty}, long {stats.n_long}, render {stats.n_render}, invalid {stats.n_invalid}, "
                f"in calibration {n_calibration}); {which} ({clock.elapsed() - began:.1f}s)")

    def fallback(why: str) -> list:
        log(f"lkd: train rows: fallback to the prepared rows: {why}; {n_prepared} labelled rows "
            f"({clock.elapsed() - began:.1f}s)")
        return prepared.train

    try:
        rows = data.load_train_rows(task.train_path)
        if len(rows) <= constants.TRAIN_SUBSET_ROWS:
            ps = prepared.stats
            log(counts(n_prepared, len(rows), ps, ps.n_used - len(prepared.train),
                       f"these are the prepared rows: the split has at most TRAIN_SUBSET_ROWS "
                       f"{constants.TRAIN_SUBSET_ROWS} rows"))
            return prepared.train
        picked = [rows[i] for i in data.subset_indices(len(rows), constants.LKD_ROWS)]
        stats = data.TokenizeStats()
        tokenizer = prepared.tokenizer
        tokenised = list(data.tokenize_rows(picked, task.dataset_type, tokenizer, tokenizer.max_sequence_len(), stats))
        kept, n_calibration = data.drop_calibration_rows(tokenised, prepared.calibration)
        if not ablate.off("format_check"):
            kept, _ = data.conform_to_calibration(kept, prepared.calibration, tokenizer.bos_token_id)
        n_labelled = len(kd._labelled_rows(kept))
    except Exception as e:      # noqa: BLE001  the stage goes on with the prepared rows; the line says why
        return fallback(f"{type(e).__name__}: {e}")
    if n_labelled < n_prepared:
        return fallback(f"{n_labelled} labelled of the {stats.n_rows} rows tokenised from the split's {len(rows)}, "
                        f"fewer than the prepared rows' {n_prepared}")
    log(counts(n_labelled, len(rows), stats, n_calibration, f"the other stages keep the prepared {n_prepared}"))
    return kept


def run_latent_rounds(task, ms, publisher, clock, prepared, st, regime: str, log: Callable[[str], None],
                      measurer=None, on_step: Callable[[int], None] | None = None) -> list[Candidate]:
    """The latent rounds, for as long as the clock allows (see the module text); returns the round candidates. Ends with
    `lkd: rounds done after round <n>: <why>; <left>s of <task budget>s unused`. With the gptq stage's `measurer`, the
    end of every round keeps STAGE_RESERVE_FACTOR x (the longest measurement plus the longest publication seen)."""
    from src.core.loss import price_z
    from src.freeform import kd, recovery, rounds, route

    out: list[Candidate] = []

    def close(n: int, why: str) -> list[Candidate]:
        log(f"lkd: rounds done after round {n}: {why}; {clock.remaining():.0f}s of "
            f"{clock.elapsed() + clock.remaining():.0f}s unused")         # the budget as the block-AP rounds' line has it
        best = st.best
        if out and best is not None and best.ratio is not None:
            log(f"qc: final: c={best.c:.4g} alloc={best.alloc} r={best.ratio.r:.5f} priced at {best.priced:.5f} "
                f"bytes={best.bytes / 1e6:.1f}MB")
        return out

    winner = gptq_winner(st)
    if winner is None:
        return close(0, "no published gptq candidate with a measured ratio")
    alloc = winner.alloc
    points = gptq_points(st, alloc)
    aim, why = rounds.aim_or_reason(points, winner.c, winner.ratio.r)
    if aim is None:
        return close(0, f"no usable fit: {why}")
    shared = measurer is not None
    if not shared:
        measurer = route._Measurer(task, ms, publisher, prepared, st, log)
    measurer.regime = regime

    def reserve() -> float:
        """Seconds kept for the end of a round; nothing without the shared measurer (its record starts empty)."""
        if not shared:
            return 0.0
        longest = measurer.longest
        return constants.STAGE_RESERVE_FACTOR * (longest.get("measure", longest["evaluate"]) + longest["publish"])

    target = task.target
    z = price_z(regime)
    anchor_c, anchor_e, p = winner.c, aim.e_s, aim.p
    measured: list[float] = []                 # the recovery f of every round so far
    under: list[float] = []                    # c of the rounds that landed at or under their target
    taught = train_rows(task, prepared, clock, log)          # its seconds come off the stage before the first share
    first_budget = constants.LKD_FIRST_SHARE * clock.remaining()
    post_seconds, overhead = 0.0, 0.0
    for n in range(1, constants.LKD_MAX_ROUNDS + 1):
        left = clock.remaining()
        kept = reserve() if n == 1 else max(post_seconds, reserve())
        budget = min(first_budget, left - kept) if n == 1 else left - kept
        if budget <= 0:
            return close(n - 1, f"{left:.0f}s left, {kept:.0f}s are kept for the end of a round")
        r_target = rounds.round_target(target.knee, target.penalty_curvature, _best_se(st), z)
        e_target = rounds.aim_target(r_target, target.knee) - constants.LKD_EVAL_GAP_EXTRA
        if not (math.isfinite(e_target) and e_target > 0):
            return close(n - 1, f"e_target={e_target:.5f} is not above 0")
        f_hat = recovery.blend(constants.LKD_F0, measured, constants.LKD_W0, constants.LKD_F_MAX)
        c, e_pre = source_c(anchor_c, anchor_e, p, e_target, f_hat, winner.c, under)
        log(f"lkd round {n} budget {budget:.1f}s of {left:.1f}s left ({kept:.1f}s kept); source e_pre={e_pre:.5f} "
            f"from c={anchor_c:.4g} e={anchor_e:.5f} p={p:.4f}")
        kd.diag(log, "round settings", lambda n=n: (
            f"lkd round {n}: start residual {constants.LKD_START_RESIDUAL}, "
            f"first share {constants.LKD_FIRST_SHARE}, walk {constants.LKD_WALK}, "
            f"lr bounds {constants.LKD_LR_MIN}..{constants.LKD_LR_MAX}"))

        def on_plan(lr: float, steps: int, n=n, c=c, e_target=e_target, f_hat=f_hat) -> None:
            log(f"lkd round {n}: c={c:.4g} e_target={e_target:.5f} f_hat={f_hat:.4f} lr={lr:.6g} steps={steps}")

        kd.diag(log, "round memory", lambda n=n: f"lkd round {n} memory: {kd.memory_line()}")
        began = clock.elapsed()
        tensors = route.quantise_for_kd(st, ms, c, alloc, keep_residual=True)
        quantise_seconds = clock.elapsed() - began
        overhead = max(overhead, quantise_seconds)
        st.kd_keep_seconds = max(post_seconds, reserve())      # what the end of the round needs after its loop
        try:
            res = kd.run_kd(st, ms, prepared, tensors, st.teacher, regime, clock, log, budget_seconds=budget - overhead,
                            on_step=on_step, train_levels=True, rows=constants.LKD_ROWS,
                            max_epochs=constants.LKD_MAX_EPOCHS, walk=constants.LKD_WALK, on_plan=on_plan,
                            train_rows=taught)
        except kd.LatentAborted:
            log("lkd: aborted: oom")
            return close(n - 1, f"round {n} ran out of memory at the smallest step plan")
        finally:
            del tensors
        if res is None:
            return close(n - 1, f"round {n} gave no candidate (not run, or cut short)")
        f = recovery_of(res.r_before, res.r_after)
        log(f"lkd round {n} done: r_pre={res.r_before:.5f} r_post={res.r_after:.5f} f={f:.4f} moved={res.moved:.3f}% "
            f"kept_step={res.kept_step}")
        if math.isfinite(f):
            measured.append(f)
        if math.isfinite(res.r_after) and res.r_after - 1.0 <= e_target:
            under.append(c)
        post_began = clock.elapsed()
        cand = measurer(res.summary, c, alloc, quantise_seconds + res.seconds, tag="lkd")
        post_seconds = clock.elapsed() - post_began
        kd.diag(log, "round post", lambda n=n, s=post_seconds: f"lkd round {n} post: {s:.1f}s ({kd.memory_line()})")
        out.append(cand)
        # the next anchor: this round's c and its measured source excess; p refitted over every source point
        points.append((c, res.r_before))
        refit, _ = recovery.fit_exponent_why(points)
        if refit is not None:
            p = refit
        if math.isfinite(res.r_before) and res.r_before - 1.0 >= constants.FF_AIM_FIT_MIN_E:
            anchor_c, anchor_e = c, res.r_before - 1.0
        if n == constants.LKD_MAX_ROUNDS:
            return close(n, f"{n} rounds, the most a stage runs")
        if n >= 2:          # round 2 always follows round 1; a later one only when the epoch cap ended this one early
            left = clock.remaining()
            if not res.capped:
                return close(n, f"round {n} had the time that was left")
            if left < constants.LKD_NEXT_MIN_SECONDS:
                return close(n, f"the epoch cap ended round {n} early with {left:.0f}s left, under "
                                f"{constants.LKD_NEXT_MIN_SECONDS:.0f}s")
    return close(constants.LKD_MAX_ROUNDS, "the round limit")
