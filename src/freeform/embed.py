"""Row policy for the embedding matrix: which rows are held by the data, which are foreign, which can be zeroed."""
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from src.core import constants


def scripts_of(text: str) -> frozenset[str]:
    """Scripts of the letters of a text: the first word of the Unicode name of each letter."""
    out = set()
    for ch in text:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            if name:
                out.add(name.split(" ")[0])
    return frozenset(out)


def train_scripts(token_text: Sequence[str | None], seen: np.ndarray) -> frozenset[str]:
    """The most common scripts among the letters of tokens seen in train, until they cover SCRIPT_COVERAGE of them."""
    counts: Counter = Counter()
    for text, was_seen in zip(token_text, seen):
        if was_seen and text is not None:
            for ch in text:
                if ch.isalpha():
                    name = unicodedata.name(ch, "")
                    if name:
                        counts[name.split(" ")[0]] += 1
    total = sum(counts.values())
    kept, covered = set(), 0
    for script, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if covered >= constants.SCRIPT_COVERAGE * total:
            break
        kept.add(script)
        covered += n
    return frozenset(kept)


@dataclass
class RowPolicy:
    cap: np.ndarray        # float32 [vocab]: upper bound of the step relative to the row RMS (inf = no special bound)
    force: np.ndarray      # float32 [vocab]: step relative to the row RMS that is imposed (nan = not imposed)
    zero: np.ndarray       # bool [vocab]: the row is zeroed
    counts: dict[str, int]  # "held", "held_cal", "foreign", "zeroed"
    foreign: np.ndarray | None = None  # bool [vocab]: the rows the foreign rule forces (None: none)


def embedding_policy(token_text: Sequence[str | None], special: np.ndarray, seen_train: np.ndarray,
                     seen_cal: np.ndarray, tied: bool, new_type_rate: float,
                     calibration_protects: bool = True) -> RowPolicy:
    """With `calibration_protects` False, types that occur in calibration rows alone are treated as types seen nowhere
    (`counts["held_cal"]` still counts them)."""
    n = len(token_text)
    no_text = np.array([t is None for t in token_text], dtype=bool)
    held = np.asarray(special, dtype=bool) | no_text | np.asarray(seen_train, dtype=bool)
    held_cal = ~held & np.asarray(seen_cal, dtype=bool)
    cap = np.full(n, np.inf, dtype=np.float32)
    cap[held | (held_cal if calibration_protects else False)] = np.float32(constants.EMBED_HELD_CAP)
    force = np.full(n, np.nan, dtype=np.float32)
    zero = np.zeros(n, dtype=bool)
    free = ~held & ~held_cal if calibration_protects else ~held
    foreign = np.zeros(n, dtype=bool)
    if tied:
        task = train_scripts(token_text, seen_train)
        for i in np.flatnonzero(free):
            scripts = scripts_of(token_text[i])
            if scripts and not (scripts & task):
                foreign[i] = True
        force[foreign] = np.float32(constants.EMBED_FOREIGN_STEP)
    elif new_type_rate < constants.EMBED_ZERO_RATE:
        zero = free.copy()
    counts = {"held": int(held.sum()), "held_cal": int(held_cal.sum()), "foreign": int(foreign.sum()),
              "zeroed": int(zero.sum())}
    return RowPolicy(cap=cap, force=force, zero=zero, counts=counts, foreign=foreign)


def foreign_caps() -> list[float]:
    """The caps tried for the foreign rows instead of the forced step, from coarse to fine: a geometric ladder from
    ROW_STEP_KMAX down to EMBED_HELD_CAP."""
    n = constants.EMBED_FOREIGN_CAP_STEPS
    kmax, held = constants.ROW_STEP_KMAX, constants.EMBED_HELD_CAP
    return [kmax * (held / kmax) ** (k / n) for k in range(n + 1)]


def with_foreign_cap(policy: RowPolicy, cap: float) -> RowPolicy:
    """A new policy in which the foreign rows are not forced to a step but capped at `cap` of their RMS; the input
    policy is not changed."""
    force, new_cap = policy.force.copy(), policy.cap.copy()
    if policy.foreign is not None:
        force[policy.foreign] = np.float32(np.nan)
        new_cap[policy.foreign] = np.float32(cap)
    return RowPolicy(cap=new_cap, force=force, zero=policy.zero, counts=policy.counts, foreign=policy.foreign)


def with_unseen_cap(policy: RowPolicy, cap: float) -> RowPolicy:
    """A new policy in which the rows that would be zeroed are not zeroed but capped at `cap` of their RMS; the input
    policy is not changed. `force`, `counts` and `foreign` stay as they are."""
    new_cap = policy.cap.copy()
    new_cap[policy.zero] = np.float32(cap)
    return RowPolicy(cap=new_cap, force=policy.force, zero=np.zeros_like(policy.zero), counts=policy.counts,
                     foreign=policy.foreign)


def apply_policy(row_step: torch.Tensor, weight: torch.Tensor, policy: RowPolicy) -> torch.Tensor:
    dev = row_step.device
    cap = torch.from_numpy(policy.cap).to(dev)
    force = torch.from_numpy(policy.force).to(dev)
    zero = torch.from_numpy(policy.zero).to(dev)
    rms = weight.float().pow(2).mean(1).sqrt().to(dev)
    limit = torch.where(torch.isinf(cap), cap, cap * rms)
    step = torch.minimum(row_step.float(), limit)
    step = torch.where(torch.isnan(force), step, force * rms)
    step = torch.where(zero, torch.full_like(step, float("inf")), step)
    return step.to(row_step.dtype)
