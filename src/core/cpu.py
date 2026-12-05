"""Usable CPU count. No torch."""

import math
import os
from pathlib import Path
from typing import Mapping

# The thread variables the validator sets for a job's CPU count: G.O.D/trainer/host_resources.py THREAD_ENV_VARS.
THREAD_ENV_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                   "NUMEXPR_MAX_THREADS", "RAYON_NUM_THREADS")

_CGROUP_ROOT = Path("/sys/fs/cgroup")


def _mask_cpus() -> int:
    """CPUs in the affinity mask where the platform has one, else the machine's CPU count."""
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
    return max(1, os.cpu_count() or 1)


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _quota_period(quota: str | None, period: str | None) -> float | None:
    if quota is None or period is None:
        return None
    try:
        q, p = float(quota), float(period)
    except ValueError:
        return None
    if not (math.isfinite(q) and math.isfinite(p)) or q <= 0 or p <= 0:
        return None
    return q / p


def cgroup_cpu_quota(cgroup_root: Path = _CGROUP_ROOT) -> float | None:
    """CPUs the CFS quota allows (v2 cpu.max `<quota> <period>`; v1 cpu.cfs_quota_us / cpu.cfs_period_us under cpu/
    then cpu,cpuacct/). None when there is no quota or the files are missing or unreadable."""
    root = Path(cgroup_root)
    text = _read(root / "cpu.max")
    if text is not None:
        parts = text.split()
        if len(parts) == 2:
            quota = _quota_period(parts[0], parts[1])
            if quota is not None:
                return quota
    for sub in ("cpu", "cpu,cpuacct"):
        quota = _quota_period(_read(root / sub / "cpu.cfs_quota_us"), _read(root / sub / "cpu.cfs_period_us"))
        if quota is not None:
            return quota
    return None


def usable_cpus(cgroup_root: Path = _CGROUP_ROOT) -> int:
    """CPUs this process may run on: the affinity mask, capped by the cgroup CPU quota rounded up (a container
    limited by quota still shows every host CPU in the mask)."""
    mask = _mask_cpus()
    quota = cgroup_cpu_quota(cgroup_root)
    if quota is None:
        return mask
    return max(1, min(mask, math.ceil(quota - 1e-9)))


def thread_env(env: Mapping[str, str], cpus: int) -> dict[str, str]:
    """The thread variables missing or empty in `env`, set to `cpus`; variables already set are left alone."""
    return {name: str(cpus) for name in THREAD_ENV_VARS if not env.get(name)}
