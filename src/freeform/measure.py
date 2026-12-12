"""Byte estimate from histograms, measurement of a candidate, and verified publication of a coded artifact."""
import hashlib
import math
import multiprocessing
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src.core import constants
from src.core.cpu import usable_cpus
from src.core.loss import Ratio, effective_bytes, example_losses, priced, ratio
from src.core.modelspec import ModelSpec, tensor_files
from src.freeform.alloc import Allocation
from src.freeform.codec import container, sideinfo
from src.freeform.codec import tables as tbl
from src.freeform.sic import Quantised

_BLOCK_ELEMENTS = 1 << 24
_V = 2 * constants.TABLE_HALF_WIDTH + 1

#: From this many "writing failed" outcomes of publish() in a row, each one also logs the FREEFORM-PUBLISH-BROKEN marker.
FREEFORM_PUBLISH_BROKEN_AFTER = 2
_write_failures = 0  # "writing failed" outcomes of publish() in a row in this worker process; a publication resets it


def _blocks(rows: int, cols: int):
    step = max(1, _BLOCK_ELEMENTS // max(1, cols))
    for i in range(0, rows, step):
        yield slice(i, min(rows, i + step))


def _class(magnitude: torch.Tensor, bias: int, count: int) -> torch.Tensor:
    out = torch.zeros(magnitude.shape, dtype=torch.uint8, device=magnitude.device)
    nz = magnitude > 0
    cls = torch.round(constants.CLASS_STEPS_PER_OCTAVE * torch.log2(magnitude[nz])) + bias
    out[nz] = cls.clamp(1, count - 1).to(torch.uint8)
    return out


def classes(levels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(row classes uint8 [R], column classes uint8 [C]): the rule of sideinfo.classes_from_levels, on levels' device."""
    rows, cols = levels.shape
    a = torch.empty(rows, dtype=torch.float64, device=levels.device)
    for sl in _blocks(rows, cols):
        a[sl] = levels[sl].to(torch.float64).abs().sum(1) / cols  # integer sums are exact in float64
    live = torch.nonzero(a > 0).reshape(-1)
    b = torch.zeros(cols, dtype=torch.float64, device=levels.device)
    step = max(1, _BLOCK_ELEMENTS // max(1, cols))
    for i in range(0, len(live), step):
        idx = live[i:i + step]
        b += (levels[idx].to(torch.float64).abs() / a[idx, None]).sum(0)
    if len(live):
        b /= len(live)
    return (_class(a, constants.ROW_CLASS_BIAS, constants.ROW_CLASS_COUNT),
            _class(b, constants.COL_CLASS_BIAS, constants.COL_CLASS_COUNT))


def histogram(levels: torch.Tensor, row_cls, col_cls) -> torch.Tensor:
    """int64 [32, 16, 511]: the rule of tables.pair_histogram, on levels' device."""
    rows, cols = levels.shape
    pairs = constants.ROW_CLASS_COUNT * constants.COL_CLASS_COUNT
    hist = torch.zeros(pairs * _V, dtype=torch.int64, device=levels.device)
    col_part = col_cls.to(torch.int64)[None, :]
    half = constants.TABLE_HALF_WIDTH
    for sl in _blocks(rows, cols):
        pair = row_cls[sl].to(torch.int64)[:, None] * constants.COL_CLASS_COUNT + col_part
        key = pair * _V + (levels[sl].clamp(-half, half).to(torch.int64) + half)
        hist += torch.bincount(key.reshape(-1), minlength=pairs * _V)
    return hist.reshape(constants.ROW_CLASS_COUNT, constants.COL_CLASS_COUNT, _V)


@dataclass
class Coded:
    levels: np.ndarray       # int16 when every level fits, else int32; [R, C], on the CPU
    row_scale: np.ndarray    # float32 [R]
    col_scale: np.ndarray    # float32 [C]
    row_cls: np.ndarray      # uint8 [R]
    col_cls: np.ndarray      # uint8 [C]
    scale_dtype: str = "BF16"  # how the writer stores both scales: "BF16" or "F32"


def _scale_blob(scale: np.ndarray, scale_dtype: str = "BF16") -> bytes:
    """The bytes the writer stores for a scale of the given dtype."""
    if scale_dtype == "F32":
        return sideinfo.pack_array(np.ascontiguousarray(scale, dtype=np.float32))
    return sideinfo.pack_array((np.ascontiguousarray(scale, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16))


class Summary:
    def __init__(self):
        self.coded: dict[str, Coded] = {}
        self.ceiling_rows = 0
        self.linear_rows = 0
        self._hists: dict[str, np.ndarray] = {}      # per name added (not alias): its histogram
        self._shape_hist: dict[tuple[int, int], np.ndarray] = {}

    def _count(self, shape: tuple[int, int], hist: np.ndarray) -> None:
        if shape in self._shape_hist:
            self._shape_hist[shape] += hist
        else:
            self._shape_hist[shape] = hist.copy()

    def add(self, name: str, q: Quantised, scale_dtype: str = "BF16") -> None:
        levels = q.levels
        row_cls, col_cls = classes(levels)
        hist = histogram(levels, row_cls, col_cls).cpu().numpy()
        fits = int(levels.min()) >= -32768 and int(levels.max()) <= 32767
        host = levels.cpu().numpy().astype(np.int16 if fits else np.int32)
        self.coded[name] = Coded(levels=host, row_scale=q.row_scale.cpu().numpy().astype(np.float32),
                                 col_scale=q.col_scale.cpu().numpy().astype(np.float32),
                                 row_cls=row_cls.cpu().numpy(), col_cls=col_cls.cpu().numpy(),
                                 scale_dtype=scale_dtype)
        self._hists[name] = hist
        self._count(tuple(host.shape), hist)

    def alias(self, name: str, of: str) -> None:
        coded = self.coded[of]
        self.coded[name] = coded
        self._count(tuple(coded.levels.shape), self._hists[of])
        self._hists[name] = self._hists[of]

    def with_tensor(self, name: str, q: Quantised, aliases: tuple[str, ...] = ()) -> "Summary":
        """A new summary that shares every coded tensor of this one except `name` (and the aliases of it, re-aliased),
        which is coded from `q`. This summary is not changed; the shared `Coded` records are never written to."""
        other = Summary()
        other.coded = dict(self.coded)
        other._hists = dict(self._hists)
        other._shape_hist = {shape: hist.copy() for shape, hist in self._shape_hist.items()}
        other.ceiling_rows, other.linear_rows = self.ceiling_rows, self.linear_rows
        for old in (name, *aliases):
            if old in other.coded:
                other._shape_hist[tuple(other.coded[old].levels.shape)] -= other._hists[old]
        other.add(name, q)
        for alias in aliases:
            other.alias(alias, name)
        return other

    def tables(self) -> dict[tuple[int, int], tbl.TableSet]:
        return {shape: tbl.build_tables_from_counts(h) for shape, h in self._shape_hist.items()}

    def estimate(self, lossless_bytes: int) -> tuple[int, dict[str, int]]:
        parts = dict.fromkeys(("stream", "tables", "row classes", "steps", "column classes", "column factors",
                               "patches"), 0)
        patches = 0
        table_blobs: set[bytes] = set()
        for shape, ts in self.tables().items():
            bits, n_patch = tbl.cost_from_counts(self._shape_hist[shape], ts)
            parts["stream"] += math.ceil(bits / 8)
            patches += n_patch
            blob = tbl.pack_tables(ts)
            if blob not in table_blobs:  # the writer stores identical table sets once
                table_blobs.add(blob)
                parts["tables"] += len(blob)
        seen: set[bytes] = set()
        for name in sorted(self.coded):
            c = self.coded[name]
            for part, blob in (("row classes", sideinfo.pack_array(c.row_cls)), ("steps", _scale_blob(c.row_scale, c.scale_dtype)),
                               ("column classes", sideinfo.pack_array(c.col_cls)),
                               ("column factors", _scale_blob(c.col_scale, c.scale_dtype))):
                key = hashlib.sha256(blob).digest()  # the writer stores identical blobs once
                if key not in seen:
                    seen.add(key)
                    parts[part] += len(blob)
        parts["patches"] = patches * constants.PATCH_BYTES
        return sum(parts.values()) + int(lossless_bytes), parts


@dataclass
class Candidate:
    c: float
    alloc: Allocation
    summary: Summary
    ratio: Ratio | None
    priced: float
    bytes: int
    score: float
    note: str = ""
    published: bool = False


def _parameter(model, ms: ModelSpec, name: str) -> torch.nn.Parameter:
    if name == ms.embed_name:
        return model.get_input_embeddings().weight
    if ms.head_name is not None and name == ms.head_name:
        return model.get_output_embeddings().weight
    if name in {lin.name for lin in ms.linears}:
        return model.get_submodule(name.rsplit(".", 1)[0]).weight
    raise ValueError(f"{name} is not a tensor that can be installed")


def install(model, ms: ModelSpec, name: str, weight: torch.Tensor) -> None:
    param = _parameter(model, ms, name)
    with torch.no_grad():
        param.copy_(weight)  # keeps the dtype of the parameter


def student_bits(model, ms: ModelSpec, name: str) -> np.ndarray:
    param = _parameter(model, ms, name).detach()
    return param.to(torch.bfloat16).cpu().view(torch.int16).numpy().view(np.uint16)


def lossless_bytes(ms: ModelSpec, coded_names: set[str], scratch: Path) -> int:
    rest = [t for t in ms.tensors if t.name not in coded_names]
    if not rest:
        return 0
    files = tensor_files(ms)
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="ll-", dir=scratch))
    try:
        writer = container.ArtifactWriter(work / "ll.bin", workers=usable_cpus())
        for t in rest:
            writer.add_lossless(t.name, t.shape, container.SourceBits(files[t.name], t.name, t.dtype))
        return writer.close()
    finally:
        shutil.rmtree(work, ignore_errors=True)


def evaluate(student, examples, reference: torch.Tensor, device, summary: Summary, c: float, alloc: Allocation,
             target, regime: str, lossless_bytes: int, token_budget: int) -> Candidate:
    r = ratio(example_losses(student, examples, device, token_budget), reference)
    p = priced(r, regime)
    n_bytes, _ = summary.estimate(lossless_bytes)
    return Candidate(c=c, alloc=alloc, summary=summary, ratio=r, priced=p, bytes=n_bytes,
                     score=effective_bytes(n_bytes, p, target))


def _write_artifact(task, ms, candidate: Candidate, path: Path, levels_dir: Path, workers: int) -> int:
    summary = candidate.summary
    tables = summary.tables()
    files = tensor_files(ms)
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) \
        if workers > 1 else None
    try:
        writer = container.ArtifactWriter(path, workers=workers, pool=pool)
        saved: dict[int, Path] = {}
        for name in sorted(summary.coded):
            c = summary.coded[name]
            levels = c.levels
            if pool is not None:
                if id(c) not in saved:
                    levels_dir.mkdir(parents=True, exist_ok=True)
                    saved[id(c)] = levels_dir / f"{len(saved)}.npy"
                    np.save(saved[id(c)], c.levels)
                levels = saved[id(c)]
            writer.add_coded(name, levels, c.row_scale, c.col_scale, c.scale_dtype, tables[tuple(c.levels.shape)],
                             c.row_cls, c.col_cls)
        for t in ms.tensors:
            if t.name not in summary.coded:
                writer.add_lossless(t.name, t.shape, container.SourceBits(files[t.name], t.name, t.dtype))
        return writer.close()
    finally:
        if pool is not None:
            pool.shutdown()


def publish(task, ms: ModelSpec, publisher, candidate: Candidate, student, log, workers: int) -> bool:
    global _write_failures
    best = publisher.best_score()
    if not math.isfinite(candidate.score) or (best is not None and candidate.score >= best):
        log(f"qc.freeform: not published: estimated score {candidate.score:.6g} is not below {best}")
        return False
    staging = task.scratch_dir / "ff-staging"
    levels_dir = task.scratch_dir / "ff-levels"
    for d in (staging, levels_dir):
        shutil.rmtree(d, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        name = publisher.next_freeform_name()
        path = staging / name
        began = time.monotonic()
        try:
            real = _write_artifact(task, ms, candidate, path, levels_dir, workers)
        except Exception as e:
            _write_failures += 1
            log(f"qc.freeform: not published: writing failed: {type(e).__name__}: {e}")
            if _write_failures >= FREEFORM_PUBLISH_BROKEN_AFTER:
                log(f"FREEFORM-PUBLISH-BROKEN: {_write_failures} consecutive write failures, latest: "
                    f"{type(e).__name__}: {e}")
            return False
        written = time.monotonic()
        timing = {"verified": written}

        def log_timing() -> None:
            total = time.monotonic() - began
            log(f"qc.freeform: publication took {total:.0f}s (write {written - began:.0f}, "
                f"verify {timing['verified'] - written:.0f}) with {workers} workers")

        score = effective_bytes(real, candidate.priced, task.target)
        if not math.isfinite(score) or (best is not None and score >= best):
            log(f"qc.freeform: not published: real score {score:.6g} is not below {best}")
            log_timing()
            return False
        files = tensor_files(ms)
        by_name = {t.name: t for t in ms.tensors}

        def expected(t):
            if t.name in candidate.summary.coded:
                return student_bits(student, ms, t.name)
            return container.SourceBits(files[t.name], t.name, by_name[t.name].dtype)()

        reason = container.verify_artifact(ms, staging, task.scratch_dir, workers, expected)
        timing["verified"] = time.monotonic()
        if reason:
            log(f"qc.freeform: not published: {reason}")
            log_timing()
            return False
        try:
            publisher.publish_freeform({name: path}, score, candidate.note)
        except ValueError as e:
            log(f"qc.freeform: not published: {e}")
            log_timing()
            return False
        candidate.bytes, candidate.score, candidate.published = real, score, True
        _write_failures = 0
        log(f"qc: published coded artifact: {real / 1e6:.1f} MB")
        log_timing()
        return True
    finally:
        for d in (staging, levels_dir):
            shutil.rmtree(d, ignore_errors=True)
