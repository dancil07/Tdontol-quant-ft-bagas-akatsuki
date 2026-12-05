"""Memory limits of the container (cgroup v2, then v1, then physical RAM) and GPU memory queries.

torch is imported only inside the GPU functions, so the cgroup functions work without it.
"""

import os
from pathlib import Path

_CGROUP_ROOT = Path("/sys/fs/cgroup")


def _physical_ram_bytes() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def _read_int(path: Path) -> int | None:
    """The integer in a cgroup file; None when the file is missing, unreadable or says `max`."""
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def ram_limit_bytes(cgroup_root: Path = _CGROUP_ROOT) -> int:
    """The cgroup memory limit (v2 memory.max, else v1 memory/memory.limit_in_bytes), else the physical RAM.
    A limit above the physical RAM counts as no limit."""
    physical = _physical_ram_bytes()
    root = Path(cgroup_root)
    for candidate in (root / "memory.max", root / "memory" / "memory.limit_in_bytes"):
        value = _read_int(candidate)
        if value is not None and value > 0:
            return min(value, physical)
    return physical


def _stat_values(path: Path) -> dict[str, int]:
    """The `name number` lines of a cgroup memory.stat file; lines that do not parse are skipped, a missing file is empty."""
    try:
        text = path.read_text()
    except OSError:
        return {}
    values: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            try:
                values[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return values


def ram_used_bytes(cgroup_root: Path = _CGROUP_ROOT) -> int | None:
    """Memory the cgroup currently uses, without the file cache; None when it is not known.

    cgroup v2: memory.current minus the active_file and inactive_file lines of memory.stat. cgroup v1:
    memory/memory.usage_in_bytes minus total_active_file and total_inactive_file of memory/memory.stat (active_file
    and inactive_file when the total_ lines are missing). The file cache is taken out because the kernel reclaims it
    before the limit kills anything: with it, a container that has just read a model looks full. Never below zero;
    without a stat file the usage is returned as it is."""
    root = Path(cgroup_root)
    usage = _read_int(root / "memory.current")
    stat_path = root / "memory.stat"
    prefixes = ("", )
    if usage is None:
        usage = _read_int(root / "memory" / "memory.usage_in_bytes")
        stat_path = root / "memory" / "memory.stat"
        prefixes = ("total_", "")
    if usage is None:
        return None
    stat = _stat_values(stat_path)
    cache = 0
    for kind in ("active_file", "inactive_file"):
        for prefix in prefixes:
            if prefix + kind in stat:
                cache += stat[prefix + kind]
                break
    return max(0, usage - cache)


def gpu_count() -> int:
    import torch
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def activation_bytes_per_token_layer(hidden: int, intermediate: int) -> float:
    """Bytes of activations one block keeps per token for the backward pass in bf16: 2 x (16 x hidden + 6 x intermediate)."""
    return 2.0 * (16 * hidden + 6 * intermediate)


def gpu_free_bytes(index: int) -> int | None:
    """Memory of GPU `index` a new allocation can use: what the driver reports free plus what PyTorch holds in its cache
    without using it; None without CUDA."""
    import torch
    if not torch.cuda.is_available():
        return None
    free, _total = torch.cuda.mem_get_info(index)
    cached = torch.cuda.memory_reserved(index) - torch.cuda.memory_allocated(index)
    return int(free) + int(cached)


def gpu_memory_line(index: int = 0) -> str | None:
    """`allocated X GiB, reserved Y GiB, free Z of T GiB` for GPU `index` (the driver's free memory, which does not
    count PyTorch's cache); None without CUDA."""
    import torch
    try:  # a log line must never break a stage: a fake or broken CUDA gives no line
        if not torch.cuda.is_available():
            return None
        gib = 2.0 ** 30
        free, total = torch.cuda.mem_get_info(index)
        return (f"allocated {torch.cuda.memory_allocated(index) / gib:.1f} GiB, "
                f"reserved {torch.cuda.memory_reserved(index) / gib:.1f} GiB, "
                f"free {free / gib:.1f} of {total / gib:.1f} GiB")
    except Exception:
        return None


def gpu_total_bytes(index: int) -> int | None:
    """Total memory of GPU `index`; None without CUDA."""
    import torch
    if not torch.cuda.is_available():
        return None
    _free, total = torch.cuda.mem_get_info(index)
    return int(total)
