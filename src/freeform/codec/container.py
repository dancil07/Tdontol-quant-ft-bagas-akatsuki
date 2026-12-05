"""Freeform container v2: the artifact writer and the bit-exact check against the decoder.

Layout: b"QTF1" | body | header (one zstd frame of UTF-8 JSON) | u32 little-endian byte length of the header frame.
Every offset in the header is an absolute file offset.

header = {"v": 2,
          "seg": [{"t": [tensor, ...], "k": lanes, "st": [offset, length] | null, "w": [offset, length] | null}, ...],
          "ts":  [{"nx": contexts, "ng": symbols, "b": [offset, length]}, ...]}
lossless tensor = {"n": name, "s": shape, "k": "ll", "c": [[offset, len_hi, len_lo, n_elements], ...]}
coded tensor    = {"n": name, "s": [R, C], "k": "rc", "ts": table set index, "rp": rows per chunk,
                   "rc": [offset, length], "cc": [offset, length],
                   "rs": [offset, length, "BF16" | "F32"], "cs": [offset, length, "BF16" | "F32"] | null,
                   "p": [offset_pos, length_pos, "U32" | "U64", offset_val, length_val, count] | null}
"st" = int64 little-endian lane states; "w" = uint32 little-endian rANS words. A segment is one output file.
A lossless chunk is the zstd frame of the high bytes (len_hi bytes) immediately followed by the one of the low bytes.
"""

import contextlib
import hashlib
import json
import math
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import zstandard

from src.core import constants, stio
from src.core.modelspec import ModelSpec, TensorInfo, tensor_files
from src.freeform.codec import lossless, rans, sideinfo
from src.freeform.codec import tables as tbl
from src.freeform.codec.tables import TableSet

_CHUNK_ELEMENTS = constants.LOSSLESS_CHUNK_BYTES // 2
_DECODER_PATH = Path(__file__).resolve().parents[3] / "decoder" / "decode.py"
_SCALE_DTYPES = ("BF16", "F32")
# The thread variables the sandbox sets to its CPU count: G.O.D/trainer/host_resources.py:24.
_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "NUMEXPR_MAX_THREADS", "RAYON_NUM_THREADS")


def reconstruct_bits(levels: np.ndarray, row_scale: np.ndarray, col_scale: np.ndarray | None) -> np.ndarray:
    """The reconstruction the decoder performs, as uint16 bf16 bit patterns [R, C]. float32 order of operations:
    (row_scale[i] * col_scale[j]) * level, rounded to nearest even; without a column scale row_scale[i] * level."""
    rs = np.asarray(row_scale, dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        scale = rs[:, None]
        if col_scale is not None:
            scale = scale * np.asarray(col_scale, dtype=np.float32)[None, :]
        prod = scale * np.asarray(levels).astype(np.float32)
    return stio.to_bf16_bits(prod, "F32")


class _BitsView:
    """1-D view of a source tensor that converts to bf16 bits only for the slice asked for."""

    def __init__(self, source: np.ndarray, dtype: str):
        self._source = source.reshape(-1)
        self._dtype = dtype
        self.size = self._source.size

    def reshape(self, *_shape) -> "_BitsView":
        return self

    def __getitem__(self, key) -> np.ndarray:
        return stio.to_bf16_bits(np.asarray(self._source[key]), self._dtype)


class SourceBits:
    """Picklable callable: opens one tensor of a safetensors file as bf16 bits, converting chunk by chunk."""

    def __init__(self, path: Path, name: str, dtype: str):
        self.path, self.name, self.dtype = Path(path), name, dtype

    def __call__(self) -> _BitsView:
        return _BitsView(stio.open_tensor(self.path, self.name), self.dtype)


_SourceBits = SourceBits  # the old private name


@dataclass(frozen=True)
class _Item:
    name: str
    shape: tuple[int, ...]
    kind: str  # "ll" or "rc"
    bits: object = None  # "ll": uint16 array or a callable returning one
    levels: object = None  # "rc": integer array or a Path of a .npy file
    row_scale: np.ndarray | None = None
    col_scale: np.ndarray | None = None
    scale_dtype: str = "BF16"
    row_cls: np.ndarray | None = None
    col_cls: np.ndarray | None = None
    tables: TableSet | None = None
    ts_index: int = -1


@dataclass(frozen=True)
class _SegmentJob:
    items: tuple[_Item, ...]
    lanes: int
    workers: int
    chunk_elements: int
    coded_chunk_symbols: int


@dataclass(frozen=True)
class _SegmentResult:
    # per tensor: its header entry (blob references are indices into its own blob list) and the blobs
    # (bytes, deduplicate); states and words of the segment's stream, None when it has no coded tensor
    tensors: list[tuple[dict, list[tuple[bytes, bool]]]]
    states: bytes | None
    words: bytes | None


def _encode_lossless(item: _Item, job: _SegmentJob, pool: ThreadPoolExecutor | None):
    bits = item.bits() if callable(item.bits) else item.bits
    flat = bits.reshape(-1)
    total = math.prod(item.shape)
    if flat.size != total:
        raise ValueError(f"{item.name}: {flat.size} elements, shape {item.shape} needs {total}")
    step = job.chunk_elements

    def compress(start: int) -> tuple[bytes, bytes, int]:
        part = np.asarray(flat[start:start + step], dtype=np.uint16)
        hi, lo = lossless.encode_chunk(part)
        return hi, lo, int(part.size)

    results: list[tuple[bytes, bytes, int]] = []
    pending: deque = deque()
    for start in range(0, total, step):
        if pool is None:
            results.append(compress(start))
            continue
        while len(pending) >= job.workers:
            results.append(pending.popleft().result())
        pending.append(pool.submit(compress, start))
    while pending:
        results.append(pending.popleft().result())
    blobs = [(hi + lo, False) for hi, lo, _ in results]
    chunks = [[i, len(hi), len(lo), n] for i, (hi, lo, n) in enumerate(results)]
    return {"n": item.name, "s": list(item.shape), "k": "ll", "c": chunks}, blobs


def _scale_blob(scale: np.ndarray, dtype: str) -> bytes:
    if dtype == "BF16":
        return sideinfo.pack_array((np.ascontiguousarray(scale, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16))
    return sideinfo.pack_array(np.ascontiguousarray(scale, dtype=np.float32))


def _encode_coded(item: _Item, job: _SegmentJob, enc: rans.StreamEncoder, gts: dict[int, rans.GlobalTables]):
    levels = np.load(item.levels, mmap_mode="r") if isinstance(item.levels, Path) else item.levels
    rows, cols = item.shape
    if tuple(levels.shape) != (rows, cols):
        raise ValueError(f"{item.name}: levels are {tuple(levels.shape)}, expected {(rows, cols)}")
    if item.ts_index not in gts:
        gts[item.ts_index] = rans.global_tables(item.tables.freqs)
    gt = gts[item.ts_index]
    rp = max(1, job.coded_chunk_symbols // cols)
    parts: list[tuple[np.ndarray, np.ndarray]] = []
    for r0 in reversed(range(0, rows, rp)):  # the stream encoder takes chunks in reverse of decode order
        r1 = min(rows, r0 + rp)
        g, pos, val = tbl.symbol_indices(levels[r0:r1], item.row_cls[r0:r1], item.col_cls, item.tables)
        enc.push(g, gt)
        parts.append((pos + r0 * cols, val))
        del g
    parts.reverse()
    pos = np.concatenate([p for p, _ in parts]) if parts else np.zeros(0, dtype=np.int64)
    val = np.concatenate([v for _, v in parts]) if parts else np.zeros(0, dtype=np.int32)
    blobs: list[tuple[bytes, bool]] = [(sideinfo.pack_array(item.row_cls), True), (sideinfo.pack_array(item.col_cls), True),
                                      (_scale_blob(item.row_scale, item.scale_dtype), True)]
    entry = {"n": item.name, "s": [rows, cols], "k": "rc", "ts": item.ts_index, "rp": rp,
             "rc": 0, "cc": 1, "rs": [2, item.scale_dtype], "cs": None, "p": None}
    if item.col_scale is not None:
        blobs.append((_scale_blob(item.col_scale, item.scale_dtype), True))
        entry["cs"] = [len(blobs) - 1, item.scale_dtype]
    if len(pos):
        pos_blob, pos_dtype, val_blob = sideinfo.pack_patches(pos, val)
        blobs.append((pos_blob, True))
        blobs.append((val_blob, True))
        entry["p"] = [len(blobs) - 2, pos_dtype, len(blobs) - 1, int(len(pos))]
    return entry, blobs


def encode_segment(job: _SegmentJob) -> _SegmentResult:
    """Encode one segment. Module level and taking one picklable job, so that a process pool can map it.
    Tensors and chunks are encoded last first (the stream encoder needs reverse order); one array of the
    size of a chunk is the most that is alive for a coded tensor."""
    items = job.items
    has_coded = any(i.kind == "rc" for i in items)
    enc = rans.StreamEncoder(job.lanes) if has_coded else None
    gts: dict[int, rans.GlobalTables] = {}
    threads = job.workers > 1 and any(i.kind == "ll" for i in items)
    pool = ThreadPoolExecutor(max_workers=job.workers) if threads else None
    staged: list = [None] * len(items)
    try:
        for idx in reversed(range(len(items))):
            item = items[idx]
            staged[idx] = _encode_lossless(item, job, pool) if item.kind == "ll" else _encode_coded(item, job, enc, gts)
    finally:
        if pool is not None:
            pool.shutdown()
    states = words = None
    if enc is not None:
        st, w = enc.finish()
        states, words = st.astype("<i8").tobytes(), w.astype("<u4").tobytes()
    return _SegmentResult(tensors=staged, states=states, words=words)


def _resolve(entry: dict, locs: list[tuple[int, int]]) -> dict:
    """Replace the local blob indices of an entry by [offset, length] pairs."""
    if entry["k"] == "ll":
        entry["c"] = [[locs[i][0], hi, lo, n] for i, hi, lo, n in entry["c"]]
        return entry
    entry["rc"], entry["cc"] = list(locs[entry["rc"]]), list(locs[entry["cc"]])
    entry["rs"] = [*locs[entry["rs"][0]], entry["rs"][1]]
    if entry["cs"] is not None:
        entry["cs"] = [*locs[entry["cs"][0]], entry["cs"][1]]
    if entry["p"] is not None:
        ip, dtype, iv, count = entry["p"]
        entry["p"] = [*locs[ip], dtype, *locs[iv], count]
    return entry


class ArtifactWriter:
    """Collects tensors with add_lossless / add_coded and writes the container in close().

    Nothing is encoded before close(): the add calls only record their arguments (arrays, .npy paths or callables).
    With a pool, a callable given to add_lossless must be picklable."""

    def __init__(self, path: Path, lanes: int = constants.RANS_LANES, segment_bytes: int | None = None,
                 workers: int = 1, pool: Executor | None = None):
        if lanes < 1 or workers < 1 or (segment_bytes is not None and segment_bytes < 1):
            raise ValueError("lanes, workers and segment_bytes must be positive")
        self._path = Path(path)
        self._lanes = lanes
        self._segment_bytes = segment_bytes
        self._workers = workers
        self._pool = pool
        self._items: dict[str, _Item] = {}
        self._closed = False

    def _new_name(self, name: str) -> None:
        if self._closed:
            raise ValueError("the writer is closed")
        if name in self._items:
            raise ValueError(f"tensor {name} was added twice")

    def add_lossless(self, name: str, shape: tuple[int, ...], bits: np.ndarray | Callable[[], np.ndarray]) -> None:
        self._new_name(name)
        shape = tuple(int(s) for s in shape)
        if not callable(bits):
            bits = np.asarray(bits)
            if bits.dtype != np.uint16 or bits.size != math.prod(shape):
                raise ValueError(f"{name}: lossless bits must be uint16 with {math.prod(shape)} elements")
        self._items[name] = _Item(name=name, shape=shape, kind="ll", bits=bits)

    def add_coded(self, name: str, levels: np.ndarray | Path, row_scale: np.ndarray, col_scale: np.ndarray | None,
                  scale_dtype: str, tables: TableSet, row_cls: np.ndarray, col_cls: np.ndarray) -> None:
        self._new_name(name)
        if scale_dtype not in _SCALE_DTYPES:
            raise ValueError(f"scale_dtype must be one of {_SCALE_DTYPES}")
        if isinstance(levels, (str, Path)):
            levels = Path(levels)
            probe = np.load(levels, mmap_mode="r")
        else:
            levels = probe = np.asarray(levels)
        if probe.ndim != 2 or not np.issubdtype(probe.dtype, np.integer):
            raise ValueError(f"{name}: levels must be a 2-D array of an integer dtype")
        rows, cols = probe.shape
        del probe
        if rows < 1 or cols < 1:
            raise ValueError(f"{name}: a coded tensor needs at least one row and one column")
        if not isinstance(tables, TableSet) or tables.pair_ctx.shape != (constants.ROW_CLASS_COUNT, constants.COL_CLASS_COUNT) \
                or int(tables.pair_ctx.max()) >= len(tables.values):
            raise ValueError(f"{name}: invalid table set")

        def scale(a, count, what):
            a = np.ascontiguousarray(a, dtype=np.float32)
            if a.shape != (count,):
                raise ValueError(f"{name}: {what} has shape {a.shape}, expected ({count},)")
            if not (np.isfinite(a).all() and (a > 0).all()):
                raise ValueError(f"{name}: every {what} must be finite and positive")
            if scale_dtype == "BF16" and not sideinfo.is_bf16_exact(a):
                raise ValueError(f"{name}: {what} is not exactly representable in bf16")
            return a

        def classes(a, count, limit, what):
            a = np.asarray(a)
            if a.shape != (count,) or not np.issubdtype(a.dtype, np.integer):
                raise ValueError(f"{name}: {what} must be an integer array of length {count}")
            if int(a.min()) < 0 or int(a.max()) >= limit:
                raise ValueError(f"{name}: {what} must lie in [0, {limit})")
            return np.ascontiguousarray(a, dtype=np.uint8)

        rs = scale(row_scale, rows, "row scale")
        cs = None if col_scale is None else scale(col_scale, cols, "column scale")
        rc = classes(row_cls, rows, constants.ROW_CLASS_COUNT, "row classes")
        cc = classes(col_cls, cols, constants.COL_CLASS_COUNT, "column classes")
        self._items[name] = _Item(name=name, shape=(rows, cols), kind="rc", levels=levels, row_scale=rs, col_scale=cs,
                                  scale_dtype=scale_dtype, row_cls=rc, col_cls=cc, tables=tables)

    def _limit(self, items: list[_Item]) -> int:
        if self._segment_bytes is not None:
            return self._segment_bytes
        total = sum(2 * math.prod(i.shape) for i in items)
        return min(constants.SHARD_MAX_BYTES,
                   max(constants.SEGMENT_MIN_BYTES, -(-total // constants.SEGMENT_TARGET_COUNT)))

    def close(self) -> int:
        """Write the file through a temporary name and return its size in bytes."""
        if self._closed:
            raise ValueError("the writer is closed")
        self._closed = True
        items = [self._items[n] for n in sorted(self._items)]

        # table sets: each once, in order of first use
        ts_blobs: list[bytes] = []
        ts_meta: list[tuple[int, int]] = []
        by_object: dict[int, int] = {}
        by_blob: dict[bytes, int] = {}
        numbered: list[_Item] = []
        for it in items:
            if it.kind == "rc":
                index = by_object.get(id(it.tables))
                if index is None:
                    blob = tbl.pack_tables(it.tables)
                    index = by_blob.get(blob)
                    if index is None:
                        index = len(ts_blobs)
                        by_blob[blob] = index
                        ts_blobs.append(blob)
                        ts_meta.append((len(it.tables.values), sum(len(v) for v in it.tables.values)))
                    by_object[id(it.tables)] = index
                it = _Item(**{**it.__dict__, "ts_index": index})
            numbered.append(it)

        # segments: greedy packing of the name-sorted tensors by decoded bytes
        limit = self._limit(numbered)
        groups: list[list[_Item]] = []
        used = 0
        for it in numbered:
            nbytes = 2 * math.prod(it.shape)
            if groups and used + nbytes > limit:
                groups.append([])
                used = 0
            if not groups:
                groups.append([])
            groups[-1].append(it)
            used += nbytes
        jobs = [_SegmentJob(items=tuple(g), lanes=self._lanes, workers=self._workers, chunk_elements=_CHUNK_ELEMENTS,
                            coded_chunk_symbols=constants.CODED_CHUNK_SYMBOLS) for g in groups]

        tmp_path = self._path.with_name(self._path.name + ".tmp")
        try:
            with open(tmp_path, "wb") as f:
                f.write(constants.CONTAINER_MAGIC)
                header_ts = []
                for blob, (nx, ng) in zip(ts_blobs, ts_meta):
                    header_ts.append({"nx": nx, "ng": ng, "b": [f.tell(), len(blob)]})
                    f.write(blob)
                seen: dict[bytes, tuple[int, int]] = {}

                def put(blob: bytes, dedup: bool) -> tuple[int, int]:
                    key = hashlib.sha256(blob).digest() if dedup else None
                    if key is not None and key in seen:
                        return seen[key]
                    loc = (f.tell(), len(blob))
                    f.write(blob)
                    if key is not None:
                        seen[key] = loc
                    return loc

                def _iter_results():
                    if self._pool is None:
                        for j in jobs:
                            yield j, encode_segment(j)
                        return
                    limit = min(len(jobs), constants.SEGMENT_TARGET_COUNT)
                    pending: deque = deque()
                    it = iter(jobs)
                    try:
                        for _ in range(limit):
                            j = next(it)
                            pending.append((j, self._pool.submit(encode_segment, j)))
                        while pending:
                            j, fut = pending.popleft()
                            yield j, fut.result()
                            nxt = next(it, None)
                            if nxt is not None:
                                pending.append((nxt, self._pool.submit(encode_segment, nxt)))
                    finally:
                        for _, fut in pending:
                            fut.cancel()

                header_seg = []
                for job, res in _iter_results():
                    tensors = []
                    for entry, blobs in res.tensors:
                        tensors.append(_resolve(entry, [put(b, d) for b, d in blobs]))
                    st = w = None
                    if res.states is not None:
                        st = list(put(res.states, False))
                        w = list(put(res.words, False))
                    header_seg.append({"t": tensors, "k": job.lanes, "st": st, "w": w})
                    del res
                header = zstandard.ZstdCompressor(level=constants.ZSTD_LEVEL).compress(
                    json.dumps({"v": 2, "seg": header_seg, "ts": header_ts}, separators=(",", ":")).encode())
                f.write(header)
                f.write(struct.pack("<I", len(header)))
                size = f.tell()
            os.replace(tmp_path, self._path)
            return size
        finally:
            if tmp_path.exists():
                tmp_path.unlink()


def write_lossless_artifact(ms: ModelSpec, out_path: Path, workers: int, segment_bytes: int | None = None) -> int:
    """Write the lossless artifact to out_path (through a temporary name) and return the bytes written."""
    files = tensor_files(ms)
    workers = max(1, workers)
    multi_segment = segment_bytes is not None or ms.bf16_bytes > constants.SEGMENT_MIN_BYTES
    pool_workers = min(workers, constants.SEGMENT_TARGET_COUNT) if multi_segment else 1
    ctx = ThreadPoolExecutor(max_workers=pool_workers) if pool_workers > 1 else contextlib.nullcontext()
    with ctx as pool:
        writer = ArtifactWriter(out_path, workers=1 if pool is not None else workers,
                                segment_bytes=segment_bytes, pool=pool)
        for t in ms.tensors:
            writer.add_lossless(t.name, t.shape, _SourceBits(files[t.name], t.name, t.dtype))
        return writer.close()


class DecodeError(Exception):
    """The decoder failed, or ran out of time and was killed."""


def decode_to(artifact_dir: Path, out_dir: Path, workers: int | None, timeout: float) -> float:
    """Run decoder/decode.py as a separate process the way the sandbox does (own session, minimal environment,
    HOME next to the output directory, the thread variables at the sandbox CPU count; workers None: no --workers flag, the
    sandbox's exact command) and return the seconds it took. Raises DecodeError when it exits with a
    non-zero code or when `timeout` passes, in which case its whole process group is killed."""
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    env = {"PATH": os.environ.get("PATH", os.defpath), "HOME": str(out_dir.parent),
           **{k: str(constants.DECODE_SANDBOX_CPUS) for k in _THREAD_ENV}}
    cmd = [sys.executable, str(_DECODER_PATH), str(artifact_dir), str(out_dir)]
    if workers is not None:
        cmd += ["--workers", str(max(1, workers))]
    started = time.monotonic()
    proc = subprocess.Popen(cmd, env=env, start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE)
    try:
        _, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise DecodeError(f"decoder exceeded {timeout:g} s and was killed") from None
    except BaseException:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise
    if proc.returncode != 0:
        detail = err.decode(errors="replace").strip().splitlines()
        raise DecodeError(f"decoder exited with code {proc.returncode}: {detail[-1] if detail else 'no message'}")
    return time.monotonic() - started


_BF16_EXPONENT_MASK = 0x7F80  # all exponent bits set = inf or NaN
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # the safetensors library's cap, as in the validator


def _read_safetensors_header(path: Path) -> tuple[dict[str, tuple[str, tuple[int, ...]]], dict[str, tuple[int, int]], int]:
    """(name -> (dtype, shape), name -> (begin, end) relative to the data start, data start). Raises ValueError."""
    file_size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError("file shorter than header length prefix")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"header length {header_len} exceeds cap")
        data_start = 8 + header_len
        if data_start > file_size:
            raise ValueError("header length beyond file size")
        try:
            header = json.loads(f.read(header_len))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise ValueError(f"header is not JSON: {e}") from e
    if not isinstance(header, dict):
        raise ValueError("header is not a JSON object")
    specs: dict[str, tuple[str, tuple[int, ...]]] = {}
    offsets: dict[str, tuple[int, int]] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        try:
            specs[name] = (str(entry["dtype"]), tuple(int(x) for x in entry["shape"]))
            begin, end = (int(x) for x in entry["data_offsets"])
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"bad entry for {name}: {e}") from e
        if not 0 <= begin <= end or data_start + end > file_size:
            raise ValueError(f"offsets of {name} beyond file size")
        offsets[name] = (begin, end)
    return specs, offsets, data_start


def check_decoded(out_dir: Path, ms: ModelSpec, expected: Callable[[TensorInfo], np.ndarray | None]) -> str | None:
    """Port of the validator's check of a decoder's output (G.O.D/trainer/quant_decode/output_check.py), same order:
    only regular *.safetensors files (or the index json), no symlinks; readable headers; no name in two files; the
    tensor names of `ms`; all BF16; shapes; data length 2 x elements; no value with all exponent bits set. Then,
    for every tensor whose `expected(t)` is not None (uint16 bit patterns, any shape), the bits must be equal.
    Returns the first problem, or None. Never raises."""
    try:
        out_dir = Path(out_dir)
        for entry in sorted(out_dir.iterdir()):
            regular = entry.is_file() and not entry.is_symlink()
            if not (regular and (entry.suffix == ".safetensors" or entry.name == "model.safetensors.index.json")):
                return f"unexpected file {entry.name}"
        files = sorted(out_dir.glob("*.safetensors"))
        if not files:
            return "no safetensors output"
        found: dict[str, tuple[Path, str, tuple[int, ...], tuple[int, int], int]] = {}
        for file in files:
            try:
                specs, offsets, data_start = _read_safetensors_header(file)
            except (ValueError, OSError) as e:
                return f"corrupt header in {file.name}: {e}"
            for name, (dtype, shape) in specs.items():
                if name in found:
                    return f"tensor {name} appears in more than one file"
                found[name] = (file, dtype, shape, offsets[name], data_start)
        want = {t.name: t for t in ms.tensors}
        missing, extra = sorted(set(want) - set(found))[:5], sorted(set(found) - set(want))[:5]
        if missing or extra:
            return f"tensor names differ from base model; missing {missing}, extra {extra}"
        for name, (_, dtype, shape, _, _) in found.items():
            if dtype != "BF16":
                return f"tensor {name} has dtype {dtype}, expected BF16"
            if shape != want[name].shape:
                return f"tensor {name} has shape {list(shape)}, expected {list(want[name].shape)}"
        for name, (_, _, shape, (begin, end), _) in found.items():
            if end - begin != 2 * math.prod(shape):
                return f"tensor {name} has {end - begin} data bytes, expected {2 * math.prod(shape)}"
        step = constants.LOSSLESS_CHUNK_BYTES
        for file in files:
            data = np.memmap(file, dtype=np.uint8, mode="r")
            for name, (path, _, _, (begin, end), start) in found.items():
                if path != file:
                    continue
                for pos in range(start + begin, start + end, step):
                    chunk = data[pos:min(pos + step, start + end)].view("<u2")
                    if np.any((chunk & _BF16_EXPONENT_MASK) == _BF16_EXPONENT_MASK):
                        return f"tensor {name} has non-finite values"
            del data
        for t in ms.tensors:
            wanted = expected(t)
            if wanted is None:
                continue
            path, _, shape, (begin, end), start = found[t.name]
            flat = wanted.reshape(-1)
            if flat.size != math.prod(shape):
                return f"{t.name}: expected {flat.size} elements, tensor has {math.prod(shape)}"
            got = np.memmap(path, dtype="<u2", mode="r", offset=start + begin, shape=(flat.size,)) if flat.size else flat
            for pos in range(0, flat.size, _CHUNK_ELEMENTS):
                if not np.array_equal(np.asarray(got[pos:pos + _CHUNK_ELEMENTS]),
                                      np.asarray(flat[pos:pos + _CHUNK_ELEMENTS], dtype=np.uint16)):
                    return f"{t.name}: decoded bits differ from the expectation"
            del got
        return None
    except Exception as e:  # a check never raises: whatever goes wrong is a reason
        return f"{type(e).__name__}: {e}"


def verify_artifact(ms: ModelSpec, artifact_dir: Path, scratch: Path, workers: int,
                    expected: Callable[[TensorInfo], np.ndarray | None]) -> str | None:
    """Decode the artifact exactly as the sandbox would (decode_to, DECODE_SELF_LIMIT_SECONDS) into a fresh
    directory under `scratch`, run check_decoded, and remove the decoded files, also on failure. The decoder gets
    min(DECODE_SANDBOX_CPUS, workers) processes: the sandbox gives it at most that many CPUs. Returns the first reason or None. Never raises."""
    out_dir = None
    try:
        scratch = Path(scratch)
        scratch.mkdir(parents=True, exist_ok=True)
        out_dir = Path(tempfile.mkdtemp(prefix="verify-", dir=scratch))
        decode_to(Path(artifact_dir), out_dir, min(constants.DECODE_SANDBOX_CPUS, max(1, workers)), constants.DECODE_SELF_LIMIT_SECONDS)
        return check_decoded(out_dir, ms, expected)
    except DecodeError as e:
        return f"decode failed: {e}"
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    finally:
        if out_dir is not None:
            shutil.rmtree(out_dir, ignore_errors=True)


def verify_bit_exact(ms: ModelSpec, artifact_dir: Path, scratch: Path, workers: int) -> str | None:
    """verify_artifact with the source tensors, converted to bf16 bits, as the expectation. Never raises."""
    try:
        files = tensor_files(ms)
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return verify_artifact(ms, artifact_dir, scratch, workers,
                           lambda t: _SourceBits(files[t.name], t.name, t.dtype)())
