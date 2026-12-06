# src/core/ablate.py
"""Ablation switches. QT_ABLATE is a comma list of mechanism names; a mechanism named there is turned off, so that a
run can measure it on and off. Unset or empty: nothing is off."""
import os

NAMES = frozenset({"lr_finder", "average", "cycles", "blockap", "foreign_cap", "format_check",
                   "teacher_once", "adamw_fused", "grid_one_div", "liger", "adamw8bit"})

_cache: tuple[frozenset[str], tuple[str, ...]] | None = None


def _parsed() -> tuple[frozenset[str], tuple[str, ...]]:
    """(the known names that are off, the unknown names given), read once."""
    global _cache
    if _cache is None:
        items = [x.strip() for x in (os.environ.get("QT_ABLATE") or "").split(",")]
        items = [x for x in items if x]
        _cache = (frozenset(x for x in items if x in NAMES), tuple(dict.fromkeys(x for x in items if x not in NAMES)))
    return _cache


def off(name: str) -> bool:
    if name not in NAMES:
        raise ValueError(f"unknown ablation name {name!r}")
    return name in _parsed()[0]


def describe() -> list[str]:
    """The log lines for the start of a run; empty when nothing is ablated."""
    known, unknown = _parsed()
    if not known and not unknown:
        return []
    lines = [f"ablation: off {' '.join(sorted(known))}"] if known else ["ablation: off"]
    return lines + [f"ablation: unknown name {x} ignored" for x in unknown]


def reset() -> None:
    """Forget the cached reading of QT_ABLATE (for tests)."""
    global _cache
    _cache = None
