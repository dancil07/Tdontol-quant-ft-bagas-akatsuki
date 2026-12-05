"""A budgeted cache of the teacher's top-k log-probabilities and the distillation loss that uses it."""

import math

import torch

_MIN_LOG_REST = -30.0  # floor of the log of the remaining mass, so an empty rest never becomes -inf
_MIN_REST_MASS = math.exp(_MIN_LOG_REST)


def top_parts(logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """float32 (top-k log-probabilities [T, k], their indices, the log of the mass outside them [T]) of log_softmax(logits)."""
    logp = torch.log_softmax(logits.detach().float(), dim=-1)
    top_logp, top_idx = logp.topk(min(k, logp.shape[-1]), dim=-1)
    rest_mass = (1.0 - top_logp.exp().sum(-1)).clamp(min=_MIN_REST_MASS)
    return top_logp, top_idx, rest_mass.log().clamp(min=_MIN_LOG_REST)


class TopKCache:
    """Top-k of log_softmax(logits) per position, kept on the CPU: log-probabilities as float16, indices as int32,
    plus the log of the mass outside the top-k (float16). An entry of T positions costs T * (k * 6 + 2) bytes."""

    def __init__(self, k: int, budget_bytes: int):
        self.k = k
        self.budget_bytes = budget_bytes
        self._entries: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._bytes = 0

    @staticmethod
    def _size(entry) -> int:
        return sum(a.numel() * a.element_size() for a in entry)

    def put(self, key: int, logits: torch.Tensor) -> bool:
        """Store the top-k of `logits` [T, V] under `key`; False (and nothing stored) when the budget would be exceeded."""
        positions, vocab = logits.shape
        if not self._fits(key, positions, min(self.k, vocab)):
            return False
        return self.put_parts(key, *top_parts(logits, self.k))

    def _fits(self, key: int, positions: int, k: int) -> bool:
        old = self._size(self._entries[key]) if key in self._entries else 0
        return self._bytes - old + positions * (k * 6 + 2) <= self.budget_bytes

    def put_parts(self, key: int, top_logp: torch.Tensor, top_idx: torch.Tensor, rest: torch.Tensor) -> bool:
        """Store parts made elsewhere (in chunks); False (and nothing stored) when the budget would be exceeded."""
        if not self._fits(key, top_logp.shape[0], top_logp.shape[1]):
            return False
        old = self._size(self._entries[key]) if key in self._entries else 0
        entry = (top_logp.to(torch.float16).cpu(), top_idx.to(torch.int32).cpu(), rest.to(torch.float16).cpu())
        self._entries[key] = entry
        self._bytes += self._size(entry) - old
        return True

    def get(self, key: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """(log-probabilities float32 [T, k], indices int64 [T, k], log rest mass float32 [T]) or None."""
        entry = self._entries.get(key)
        if entry is None:
            return None
        top_logp, top_idx, rest = entry
        return top_logp.float(), top_idx.long(), rest.float()

    def bytes_used(self) -> int:
        return self._bytes

    def drop(self) -> None:
        self._entries.clear()
        self._bytes = 0


def kd_loss(student_logits: torch.Tensor, top_logp: torch.Tensor, top_idx: torch.Tensor,
            rest_logp: torch.Tensor) -> torch.Tensor:
    """KL(teacher || student) per position [T], float32, over the k kept tokens plus one bucket for all others.

    The student is grouped like the teacher: its log-probability for the bucket is log(1 - the student's mass on
    the kept tokens), kept away from minus infinity."""
    student_logp = torch.log_softmax(student_logits.float(), dim=-1)
    kept = student_logp.gather(-1, top_idx.to(student_logp.device))
    rest_mass = (1.0 - kept.exp().sum(-1)).clamp(min=_MIN_REST_MASS)
    student_rest = rest_mass.log()
    top_logp = top_logp.to(student_logp.device).float()
    rest_logp = rest_logp.to(student_logp.device).float()
    kl_kept = (top_logp.exp() * (top_logp - kept)).sum(-1)
    kl_rest = rest_logp.exp() * (rest_logp - student_rest)
    return kl_kept + kl_rest
