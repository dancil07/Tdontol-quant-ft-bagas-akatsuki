"""Memory budget of the activations that block-wise training keeps: shared by the fixed and the freeform track."""
from src.core import constants


def activation_budget(free_bytes: int) -> int:
    """Bytes the stored activations may take: the fixed budget, or a fraction of what is free on a smaller device."""
    return int(min(constants.BLOCKAP_ACTIVATION_BYTES, constants.BLOCKAP_ACTIVATION_FRACTION * free_bytes))


def activation_capacity(budget_bytes: int, seq_tokens: int, hidden: int) -> int:
    """Sequences whose two bf16 activation copies (full-precision path and quantised path) fit in the budget."""
    return int(budget_bytes // (2 * 2 * seq_tokens * hidden))
