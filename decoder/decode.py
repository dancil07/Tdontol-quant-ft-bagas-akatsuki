"""Standalone decoder for the freeform container v2. Standard library, numpy and zstandard only.

Usage: python decode.py ARTIFACT_DIR OUTPUT_DIR [--workers N] [--segments I/N]

Container layout: b"QTF1" | body | header (one zstd frame of UTF-8 JSON) | u32 little-endian header frame length.
Every offset in the header is an absolute file offset. header = {"v": 2, "seg": [...], "ts": [...]}; a segment is
{"t": [tensor, ...], "k": lanes, "st": [offset, length] | null, "w": [offset, length] | null}; a tensor is either
lossless {"n", "s", "k": "ll", "c": [[offset, len_hi, len_lo, n_elements], ...]} or coded {"n", "s": [R, C], "k": "rc",
"ts": table set index, "rp": rows per chunk, "rc", "cc": [offset, length], "rs", "cs": [offset, length, "BF16" | "F32"],
"p": [offset_pos, length_pos, "U32" | "U64", offset_val, length_val, count] | null}.
Output: model-00000.safetensors, model-00001.safetensors, ...: segment i is file i, of bf16 tensors in header order.
A coded tensor is rebuilt as (row_scale[i] * col_scale[j]) * level in float32 (row_scale[i] * level without a column
scale), then rounded to bf16 to nearest even.
"""

import os
import sys

# The sandbox sets these to its CPU count (G.O.D/trainer/host_resources.py:24, G.O.D/trainer/quant_decode/sandbox.py:106).
# numpy's OpenBLAS starts that many threads per process when it is imported; with one pool per child process the
# sandbox limit of 256 tasks (G.O.D/core/constants/quant.py:17) would be passed. This decoder uses neither BLAS nor
# OpenMP, so every pool is one thread. Only when run as the decoder: importing this file changes nothing.
_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "NUMEXPR_MAX_THREADS", "RAYON_NUM_THREADS")
_THREAD_HINT = os.environ.get("OMP_NUM_THREADS")
if __name__ == "__main__":
    for _name in _THREAD_ENV:
        os.environ[_name] = "1"

import argparse
import json
import math
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
import zstandard

MAGIC = b"QTF1"
VERSION = 2
_HEADER_LIMIT = 1 << 30


def _has_magic(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(len(MAGIC)) == MAGIC


def read_header(path: Path) -> dict:
    """The header of one container file. Raises ValueError for anything that is not a container of version 2."""
    path = Path(path)
    with open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path.name}: not a container")
        size = f.seek(0, os.SEEK_END)
        if size < len(MAGIC) + 4:
            raise ValueError(f"{path.name}: file too short")
        f.seek(size - 4)
        (n,) = struct.unpack("<I", f.read(4))
        if n > size - len(MAGIC) - 4:
            raise ValueError(f"{path.name}: header length {n} exceeds the file")
        f.seek(size - 4 - n)
        frame = f.read(n)
    header = json.loads(zstandard.ZstdDecompressor().decompress(frame, max_output_size=_HEADER_LIMIT))
    if not isinstance(header, dict) or header.get("v") != VERSION:
        version = header.get("v") if isinstance(header, dict) else None
        raise ValueError(f"{path.name}: unsupported container version {version!r}")
    if not isinstance(header.get("seg"), list) or not isinstance(header.get("ts"), list):
        raise ValueError(f"{path.name}: malformed header")
    return header


def _read(fd: int, offset: int, length: int) -> bytes:
    """Exactly `length` bytes at `offset`, or ValueError when the file ends first."""
    parts = []
    done = 0
    while done < length:
        raw = os.pread(fd, length - done, offset + done)
        if not raw:
            raise ValueError("data lies beyond the end of the file")
        parts.append(raw)
        done += len(raw)
    return b"".join(parts)


def _shard_header(entries: list[dict]) -> bytes:
    header: dict = {"__metadata__": {"format": "pt"}}
    offset = 0
    for e in entries:
        nbytes = 2 * math.prod(e["s"])
        header[e["n"]] = {"dtype": "BF16", "shape": list(e["s"]), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    body = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    body += b" " * (-(8 + len(body)) % 8)
    return struct.pack("<Q", len(body)) + body


# Probability precision of the rANS frequencies (they sum to 2**16): paper arXiv 1402.3392 section 5.
PROB_BITS = 16
_PROB_TOTAL = 1 << PROB_BITS
_STATE_LOWER = 1 << 31  # state invariant 2**31 <= x < 2**63; the initial and final state of every lane


def slot_table(freq: np.ndarray) -> np.ndarray:
    """int32 [(n_ctx + 1) * 65536]: key (context << 16 | slot) -> global symbol index. `freq` ends with the identity symbol."""
    return np.repeat(np.arange(len(freq), dtype=np.int32), np.asarray(freq, dtype=np.int64))


class StreamDecoder:
    """Forward decoder of interleaved rANS lanes; keeps the lane states and the word position between calls."""

    def __init__(self, states: np.ndarray, words: np.ndarray):
        self.x = np.array(states, dtype=np.int64)
        self.words = np.asarray(words, dtype=np.uint32).reshape(-1)
        self.pos = 0

    def decode(self, ctx: np.ndarray, freq: np.ndarray, cabs: np.ndarray, table: np.ndarray) -> np.ndarray:
        """Decode one chunk: contexts uint16 [n] -> global symbol indices int32 [n]."""
        ctx = np.asarray(ctx).reshape(-1)
        n = len(ctx)
        k = len(self.x)
        steps = -(-n // k)
        identity = len(table) // _PROB_TOTAL - 1
        grid = np.full(steps * k, identity, dtype=np.int64)
        grid[:n] = ctx
        grid = (grid << PROB_BITS).reshape(steps, k)
        out = np.empty((steps, k), dtype=np.int32)
        x, words, pos = self.x, self.words, self.pos
        key = np.empty(k, dtype=np.int64)
        xh = np.empty(k, dtype=np.int64)
        fb = np.empty(k, dtype=np.int64)
        cb = np.empty(k, dtype=np.int64)
        low = np.empty(k, dtype=bool)
        gb = np.empty(k, dtype=np.int32)
        take = np.take
        for s in range(steps):
            np.bitwise_and(x, _PROB_TOTAL - 1, out=key)
            np.bitwise_or(key, grid[s], out=key)
            take(table, key, out=gb, mode="clip")
            take(freq, gb, out=fb, mode="clip")
            take(cabs, gb, out=cb, mode="clip")
            np.right_shift(x, PROB_BITS, out=xh)
            np.multiply(xh, fb, out=xh)
            np.subtract(key, cb, out=key)
            np.add(xh, key, out=x)
            np.less(x, _STATE_LOWER, out=low)
            c = np.count_nonzero(low)
            if c:
                if pos + c > len(words):
                    raise ValueError("rANS stream is truncated: out of words")
                idx = np.flatnonzero(low)
                x[idx] = (x[idx] << 32) | words[pos:pos + c].astype(np.int64)
                pos += c
            out[s] = gb
        self.pos = pos
        return out.reshape(-1)[:n]

    def finished(self) -> bool:
        """True when every word is used and every lane is back at its initial state."""
        return self.pos == len(self.words) and bool((self.x == _STATE_LOWER).all())


# Number of row classes: measured in our lab log of target models, row classes run 1 to 31.
ROW_CLASS_COUNT = 32

# Number of column classes: measured in our lab log of target models, column classes are mostly 5 to 11.
COL_CLASS_COUNT = 16

_ARRAY_DTYPES = {"BF16": "<u2", "F32": "<f4", "U8": "u1", "U16": "<u2", "U32": "<u4", "U64": "<u8", "I32": "<i4"}


def unpack_array(blob: bytes, dtype: str, count: int) -> np.ndarray:
    """Inverse of the byte-plane packing of the encoder: one zstd frame of little-endian byte planes."""
    if dtype not in _ARRAY_DTYPES:
        raise ValueError(f"unknown array dtype {dtype!r}")
    dt = np.dtype(_ARRAY_DTYPES[dtype])
    raw = zstandard.ZstdDecompressor().decompress(blob, max_output_size=count * dt.itemsize)
    if len(raw) != count * dt.itemsize:
        raise ValueError(f"array has {len(raw)} bytes, expected {count * dt.itemsize}")
    planes = np.frombuffer(raw, dtype=np.uint8).reshape(dt.itemsize, count)
    return np.ascontiguousarray(planes.T).reshape(-1).view(dt).astype(dt.newbyteorder("="))


def unpack_tables(blob: bytes, nx: int, ng: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(pair_ctx uint16 [32, 16], values int32 [ng + 1], freq int64 [ng + 1], cabs int64 [ng + 1]); last entry = identity."""
    npair = ROW_CLASS_COUNT * COL_CLASS_COUNT
    size = 2 * (npair + nx + 2 * ng)
    raw = zstandard.ZstdDecompressor().decompress(blob, max_output_size=size)
    if len(raw) != size:
        raise ValueError(f"table blob has {len(raw)} bytes, expected {size}")
    pair_ctx = np.frombuffer(raw, dtype="<u2", count=npair).reshape(ROW_CLASS_COUNT, COL_CLASS_COUNT).astype(np.uint16)
    sizes = np.frombuffer(raw, dtype="<u2", count=nx, offset=2 * npair).astype(np.int64)
    if int(sizes.sum()) != ng or (nx and sizes.min() < 1):
        raise ValueError("table blob: context sizes do not add up to the number of entries")
    off = 2 * (npair + nx)
    values = np.append(np.frombuffer(raw, dtype="<i2", count=ng, offset=off).astype(np.int32), 0)
    freq = np.append(np.frombuffer(raw, dtype="<u2", count=ng, offset=off + 2 * ng).astype(np.int64) + 1, _PROB_TOTAL)
    if int(pair_ctx.max()) >= nx:
        raise ValueError("table blob: pair context out of range")
    sizes = np.append(sizes, 1)
    ctx_of = np.repeat(np.arange(nx + 1, dtype=np.int64), sizes)
    start = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    csum = np.cumsum(freq)
    crel = csum - freq - (csum[start] - freq[start])[ctx_of]
    if not np.array_equal(np.add.reduceat(freq, start), np.full(nx + 1, _PROB_TOTAL)):
        raise ValueError("table blob: the frequencies of a context do not sum to 65536")
    return pair_ctx, values, freq, (ctx_of << PROB_BITS) + crel




def _bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> bf16 bit patterns (uint16), rounded to nearest even; a NaN stays a quiet NaN."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32)
    r = ((u + (np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1)))) >> np.uint32(16)).astype(np.uint16)
    nan = np.isnan(x)
    if nan.any():
        r = np.where(nan, ((u >> np.uint32(16)) | np.uint32(0x40)).astype(np.uint16), r)
    return r


class _Segment:
    def __init__(self, index: int, path: Path, header: dict, seg: dict):
        self.index, self.path, self.header, self.seg = index, path, header, seg
        self.nbytes = 2 * sum(math.prod(e["s"]) for e in seg["t"])


def _collect(artifact_dir: Path) -> list[_Segment]:
    """The segments of every container file in the directory (by file name, then header order); segment i is output file i."""
    segments: list[_Segment] = []
    seen: set[str] = set()
    for path in sorted(artifact_dir.glob("*.bin")):
        if not path.is_file() or not _has_magic(path):
            continue
        header = read_header(path)
        for seg in header["seg"]:
            for e in seg["t"]:
                if e["k"] not in ("ll", "rc"):
                    raise ValueError(f"{path.name}: unknown tensor kind {e['k']!r}")
                if e["n"] in seen:
                    raise ValueError(f"tensor {e['n']} appears twice in the artifact")
                seen.add(e["n"])
            segments.append(_Segment(len(segments), path, header, seg))
    if not segments:
        raise ValueError(f"no container file ({MAGIC.decode()}) in {artifact_dir}")
    return segments


class _Tables:
    """Slot tables built on first use; at most two table sets stay alive."""

    def __init__(self):
        self._cache: dict = {}

    def get(self, fd: int, path: Path, header: dict, index: int):
        key = (path, index)
        if key in self._cache:
            self._cache[key] = self._cache.pop(key)  # most recently used last
            return self._cache[key]
        meta = header["ts"][index]
        offset, length = meta["b"]
        pair_ctx, values, freq, cabs = unpack_tables(_read(fd, offset, length), meta["nx"], meta["ng"])
        entry = (pair_ctx, values, freq, cabs, slot_table(freq))
        while len(self._cache) >= _TABLE_SETS_KEPT:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = entry
        return entry


def _scale(fd: int, ref: list, count: int) -> np.ndarray:
    offset, length, dtype = ref
    raw = unpack_array(_read(fd, offset, length), dtype, count)
    if dtype == "BF16":
        return (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if dtype == "F32":
        return raw.astype(np.float32, copy=False)
    raise ValueError(f"unknown scale dtype {dtype!r}")


def _write_lossless(out, fd: int, e: dict) -> None:
    if sum(c[3] for c in e["c"]) != math.prod(e["s"]):
        raise ValueError(f"{e['n']}: chunk elements do not add up to the shape")
    dctx = zstandard.ZstdDecompressor()
    for offset, len_hi, len_lo, n in e["c"]:
        raw = _read(fd, offset, len_hi + len_lo)
        hi = np.frombuffer(dctx.decompress(raw[:len_hi], max_output_size=n), dtype=np.uint8)
        lo = np.frombuffer(dctx.decompress(raw[len_hi:], max_output_size=n), dtype=np.uint8)
        if hi.size != n or lo.size != n:
            raise ValueError("chunk has the wrong number of elements")
        out.write(((hi.astype(np.uint16) << np.uint16(8)) | lo).astype("<u2").tobytes())


def _write_coded(out, fd: int, seg: _Segment, e: dict, stream: StreamDecoder | None, tables: _Tables) -> None:
    if stream is None:
        raise ValueError(f"{e['n']}: segment has no stream")
    rows, cols = e["s"]
    rp = int(e["rp"])
    if rp < 1 or rows < 1 or cols < 1:
        raise ValueError(f"{e['n']}: bad shape or chunk size")
    pair_ctx, values, freq, cabs, slot = tables.get(fd, seg.path, seg.header, e["ts"])
    row_cls = unpack_array(_read(fd, *e["rc"]), "U8", rows).astype(np.intp)
    col_cls = unpack_array(_read(fd, *e["cc"]), "U8", cols).astype(np.intp)
    row_scale = _scale(fd, e["rs"], rows)
    col_scale = None if e["cs"] is None else _scale(fd, e["cs"], cols)
    pos = pval = None
    if e["p"] is not None:
        pos_off, pos_len, pos_dtype, val_off, val_len, count = e["p"]
        pos = np.cumsum(unpack_array(_read(fd, pos_off, pos_len), pos_dtype, count).astype(np.int64))
        pval = unpack_array(_read(fd, val_off, val_len), "I32", count)
    for r0 in range(0, rows, rp):
        r1 = min(rows, r0 + rp)
        ctx = pair_ctx[row_cls[r0:r1, None], col_cls[None, :]]
        levels = values[stream.decode(ctx, freq, cabs, slot)]
        if pos is not None:
            a, b = np.searchsorted(pos, [r0 * cols, r1 * cols])
            levels[pos[a:b] - r0 * cols] = pval[a:b]
        with np.errstate(over="ignore", invalid="ignore"):
            scale = row_scale[r0:r1, None]
            if col_scale is not None:
                scale = scale * col_scale[None, :]
            prod = scale * levels.reshape(r1 - r0, cols).astype(np.float32)
        out.write(_bf16_bits(prod).astype("<u2", copy=False).tobytes())
        del ctx, levels, prod


def _decode_segments(segments: list[_Segment], output_dir: Path) -> None:
    """Decode the given segments in this process, one output file each."""
    fds: dict[Path, int] = {}
    tables = _Tables()
    try:
        for seg in segments:
            if seg.path not in fds:
                fds[seg.path] = os.open(seg.path, os.O_RDONLY)
            fd = fds[seg.path]
            stream = None
            if seg.seg.get("st") is not None:
                states = np.frombuffer(_read(fd, *seg.seg["st"]), dtype="<i8")
                words = np.frombuffer(_read(fd, *seg.seg["w"]), dtype="<u4")
                if len(states) != seg.seg["k"]:
                    raise ValueError("lane states do not match the lane count")
                stream = StreamDecoder(states, words)
            with open(output_dir / f"model-{seg.index:05d}.safetensors", "wb") as out:
                out.write(_shard_header(seg.seg["t"]))
                for e in seg.seg["t"]:
                    if e["k"] == "ll":
                        _write_lossless(out, fd, e)
                    else:
                        _write_coded(out, fd, seg, e, stream, tables)
            if stream is not None and not stream.finished():
                raise ValueError(f"segment {seg.index}: the rANS stream was not consumed exactly")
    finally:
        for fd in fds.values():
            os.close(fd)


def _share(segments: list[_Segment], part: int, parts: int) -> list[_Segment]:
    """Process `part` of `parts`: segments by decoded bytes descending (ties: index ascending), ranks part, part + parts, ..."""
    ranked = sorted(segments, key=lambda s: (-s.nbytes, s.index))
    return ranked[part::parts]


def _run_children(artifact_dir: Path, output_dir: Path, count: int) -> None:
    children = []
    try:
        for j in range(count):
            children.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), str(artifact_dir), str(output_dir),
                                              "--segments", f"{j}/{count}", "--workers", "1"]))
        codes = [c.wait() for c in children]
    finally:
        for c in children:
            if c.poll() is None:
                c.kill()
                c.wait()
    failed = [j for j, code in enumerate(codes) if code != 0]
    if failed:
        raise RuntimeError(f"decode process {failed[0]} of {count} failed with exit code {codes[failed[0]]}")


_SANDBOX_CPUS = 16  # G.O.D/core/constants/quant.py:15 DECODE_CPUS: the sandbox never gives the decoder more
_TABLE_SETS_KEPT = 2  # slot tables a process keeps
_PROCESS_BASE_BYTES = 128 * 1024 * 1024  # interpreter, numpy and zstandard: measured in our codec benchmark log
_CHUNK_BYTES_PER_SYMBOL = 40  # bytes alive per symbol of one coded chunk at its peak: measured in our codec benchmark log
_LOSSLESS_BYTES_PER_ELEMENT = 8  # the same for one lossless chunk: measured in our codec benchmark log
_MEMORY_SHARE = 0.8  # part of the memory limit the processes may plan for; the sandbox limit is G.O.D/core/constants/quant.py (2.5 x decoded bytes, floor 8 GiB)
_CGROUP_ROOT = Path("/sys/fs/cgroup")


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except (OSError, ValueError):
        return None


def _cgroup_cpus(root: Path = _CGROUP_ROOT) -> int | None:
    """CPU quota of the cgroup as a whole number of CPUs (rounded up, at least 1); None when unlimited or unreadable."""
    try:
        text = _read_text(Path(root) / "cpu.max")
        if text is not None:
            quota, period = text.split()[:2]
            return None if quota == "max" else max(1, math.ceil(int(quota) / int(period)))
        quota = _read_text(Path(root) / "cpu" / "cpu.cfs_quota_us")
        period = _read_text(Path(root) / "cpu" / "cpu.cfs_period_us")
        if quota is None or period is None or int(quota) <= 0:
            return None
        return max(1, math.ceil(int(quota) / int(period)))
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _pick_workers(affinity: int, quota: int | None, hint: str | None) -> int:
    limits = [affinity, _SANDBOX_CPUS]
    if quota is not None:
        limits.append(quota)
    try:
        if hint is not None and int(hint) > 0:
            limits.append(int(hint))
    except ValueError:
        pass
    return max(1, min(limits))


def _default_workers() -> int:
    affinity = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return _pick_workers(affinity, _cgroup_cpus(), _THREAD_HINT)


def _memory_limit(root: Path = _CGROUP_ROOT) -> int | None:
    """Memory limit of the cgroup in bytes; None when unlimited or unreadable."""
    text = _read_text(Path(root) / "memory.max")
    if text is None:
        text = _read_text(Path(root) / "memory" / "memory.limit_in_bytes")
    try:
        value = int(text) if text is not None else 0
    except ValueError:
        return None
    return value if 0 < value < 2 ** 60 else None


def _child_bytes(segments: list[_Segment]) -> int:
    """Upper estimate of the memory of one decode process for these segments."""
    slot = chunk = plain = stream = 0
    for s in segments:
        header = s.header
        if s.seg.get("st") is not None:
            stream = max(stream, s.seg["st"][1] + s.seg["w"][1])
        for e in s.seg["t"]:
            if e["k"] == "rc":
                meta = header["ts"][e["ts"]]
                slot = max(slot, (meta["nx"] + 1) * 65536 * 4)
                chunk = max(chunk, min(e["s"][0], e["rp"]) * e["s"][1] * _CHUNK_BYTES_PER_SYMBOL)
            else:
                plain = max([plain] + [c[3] * _LOSSLESS_BYTES_PER_ELEMENT for c in e["c"]])
    return _PROCESS_BASE_BYTES + _TABLE_SETS_KEPT * slot + max(chunk, plain) + 2 * stream


def _fit_workers(workers: int, child_bytes: int, limit: int | None) -> int:
    if limit is None:
        return workers
    return max(1, min(workers, int(_MEMORY_SHARE * limit) // child_bytes))


def decode(artifact_dir: Path, output_dir: Path, workers: int) -> None:
    artifact_dir, output_dir = Path(artifact_dir), Path(output_dir)
    segments = _collect(artifact_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    count = _fit_workers(min(workers, len(segments)), _child_bytes(segments), _memory_limit())
    if count <= 1:
        _decode_segments(segments, output_dir)
    else:
        _run_children(artifact_dir, output_dir, count)


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def main(argv: list[str]) -> int:
    try:
        p = _Parser(add_help=False)
        p.add_argument("artifact_dir")
        p.add_argument("output_dir")
        p.add_argument("--workers", type=int, default=_default_workers())
        p.add_argument("--segments", default=None)
        args = p.parse_args(argv)
        if args.workers < 1:
            raise ValueError("--workers must be positive")
        if args.segments is None:
            decode(Path(args.artifact_dir), Path(args.output_dir), args.workers)
            return 0
        m = re.fullmatch(r"(\d+)/(\d+)", args.segments)
        if not m or not 0 <= int(m.group(1)) < int(m.group(2)):
            raise ValueError("--segments must be I/N with 0 <= I < N")
        segments = _collect(Path(args.artifact_dir))
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        _decode_segments(_share(segments, int(m.group(1)), int(m.group(2))), Path(args.output_dir))
        return 0
    except Exception as e:
        print(f"decode failed: {type(e).__name__}: {e}".replace("\n", " "), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
