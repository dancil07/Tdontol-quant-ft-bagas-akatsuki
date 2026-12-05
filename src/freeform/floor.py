"""Freeform-track floor: the lossless artifact, verified bit-exact with the shipped decoder, then published.
No torch."""

import shutil
from pathlib import Path

from src.core.cpu import usable_cpus
from src.core.modelspec import ModelSpec
from src.freeform.codec import container


def publish_floor(task, ms: ModelSpec, publisher) -> None:
    """Raises RuntimeError with the reason when the artifact does not decode back to the input."""
    workers = usable_cpus()
    staging = task.scratch_dir / "floor-staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        name = publisher.next_freeform_name()
        path = staging / name
        n_bytes = container.write_lossless_artifact(ms, path, workers)
        reason = container.verify_bit_exact(ms, staging, task.scratch_dir, workers)
        if reason:
            raise RuntimeError(f"freeform floor failed the bit-exact check: {reason}")
        publisher.publish_freeform({name: path}, float(n_bytes), "floor")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
