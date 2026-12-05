"""Atomic publication of the output directory, and our own copy of the validator's output check.

The rules in verify_output mirror G.O.D/trainer/quant_upload_check.py (_check_quant_output),
G.O.D/core/models/quant_artifact_models.py (QuantManifest) and G.O.D/trainer/quant_decode/job.py
(check_artifact_files). The validator deletes unlisted files before it checks suffixes and modes, so
verify_output looks only at the listed files and the manifest, and never deletes anything.
"""

import contextlib
import errno
import fcntl
import json
import os
import re
import shutil
import time
from pathlib import Path, PurePosixPath

from src.core import state
from src.core.constants import FORBIDDEN_SUFFIXES, MANIFEST_MAX_FILES, MANIFEST_NAME

FIXED_CONFIG_NAME = "config.json"
FIXED_WEIGHTS_NAME = "model.safetensors"
_LOCK_NAME = "publish.lock"
_TMP_SUFFIX = ".tmp"
_EXEC_BITS = 0o111
_FREEFORM_NAME_RE = re.compile(r"w-(\d{4})\.bin(?:\.tmp)?")
_MANIFEST_KEYS = {"version", "task_id", "track", "files"}
_FILE_KEYS = {"name", "bytes"}


# ---------------------------------------------------------------- lock

@contextlib.contextmanager
def publication_lock(scratch_dir: Path, timeout: float | None = None):
    """flock on scratch_dir/publish.lock. timeout None blocks; a number polls and raises TimeoutError."""
    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    with open(scratch_dir / _LOCK_NAME, "a+b") as fh:
        if timeout is None:
            fcntl.flock(fh, fcntl.LOCK_EX)
        else:
            deadline = time.monotonic() + timeout
            while True:
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError as e:
                    if e.errno not in (errno.EAGAIN, errno.EACCES):
                        raise
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"publication lock not acquired within {timeout} s") from None
                    time.sleep(0.02)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# ---------------------------------------------------------------- verification

def _check_name(name) -> str | None:
    """The QuantManifestFile name rules; returns a reason or None."""
    if not isinstance(name, str) or not name:
        return "file name must be a non-empty string"
    path = PurePosixPath(name)
    if name.startswith("/") or path.is_absolute():
        return f"file name {name!r} must be relative"
    if ".." in path.parts:
        return f"file name {name!r} must not contain '..'"
    if path == PurePosixPath(MANIFEST_NAME):
        return f"file name must not be {MANIFEST_NAME}"
    return None


def _parse_manifest(raw: bytes) -> tuple[dict | None, str | None]:
    try:
        m = json.loads(raw)
    except ValueError:
        return None, f"{MANIFEST_NAME} invalid: not JSON"
    if not isinstance(m, dict) or set(m) != _MANIFEST_KEYS:
        return None, f"{MANIFEST_NAME} invalid: keys must be exactly {sorted(_MANIFEST_KEYS)}"
    if m["version"] != 1 or isinstance(m["version"], bool):
        return None, f"{MANIFEST_NAME} invalid: version must be 1"
    if not isinstance(m["task_id"], str):
        return None, f"{MANIFEST_NAME} invalid: task_id must be a string"
    if m["track"] not in ("fixed", "freeform"):
        return None, f"{MANIFEST_NAME} invalid: track must be fixed or freeform"
    files = m["files"]
    if not isinstance(files, list) or not 1 <= len(files) <= MANIFEST_MAX_FILES:
        return None, f"{MANIFEST_NAME} invalid: files must hold 1 to {MANIFEST_MAX_FILES} entries"
    seen = set()
    for entry in files:
        if not isinstance(entry, dict) or set(entry) != _FILE_KEYS:
            return None, f"{MANIFEST_NAME} invalid: file entries need exactly the keys name and bytes"
        reason = _check_name(entry["name"])
        if reason:
            return None, f"{MANIFEST_NAME} invalid: {reason}"
        if not isinstance(entry["bytes"], int) or isinstance(entry["bytes"], bool) or entry["bytes"] < 0:
            return None, f"{MANIFEST_NAME} invalid: bytes must be a non-negative integer"
        key = PurePosixPath(entry["name"])
        if key in seen:
            return None, f"{MANIFEST_NAME} invalid: file names must be unique"
        seen.add(key)
    return m, None


def _check_unsafe(path: Path, label: str) -> str | None:
    if path.is_symlink():
        return f"artifact file {label} is a symlink"
    if not path.is_file():
        return f"artifact file {label} is not a regular file"
    if path.suffix.lower() in FORBIDDEN_SUFFIXES:
        return f"artifact file {label} has forbidden suffix {path.suffix}"
    if path.stat().st_mode & _EXEC_BITS:
        return f"artifact file {label} is executable"
    return None


def _verify(output_dir: Path, task_id: str, track: str, max_bytes: int | None) -> str | None:
    if output_dir.is_symlink():
        return "output dir is a symlink"
    if not output_dir.is_dir():
        return "output dir missing"
    mpath = output_dir / MANIFEST_NAME
    if mpath.is_symlink() or not mpath.exists():
        return f"{MANIFEST_NAME} missing: the pipeline did not finish"
    if not mpath.is_file():
        return f"{MANIFEST_NAME} is not a regular file"
    manifest, reason = _parse_manifest(mpath.read_bytes())
    if reason:
        return reason
    if manifest["task_id"] != task_id:
        return f"manifest task_id {manifest['task_id']!r} is not this task"
    if manifest["track"] != track:
        return f"manifest track {manifest['track']!r} does not match {track!r}"
    root = output_dir.resolve()
    for entry in manifest["files"]:
        name = entry["name"]
        path = output_dir / name
        if not path.exists() and not path.is_symlink():
            return f"listed file {name} is missing"
        if path.is_symlink() or path.resolve() != root / PurePosixPath(name):
            return f"listed file {name} is a symlink or under one"
        if not path.is_file():
            return f"listed file {name} is not a regular file"
        size = path.stat().st_size
        if size != entry["bytes"]:
            return f"listed file {name} is {size} bytes, manifest says {entry['bytes']}"
    total = sum(e["bytes"] for e in manifest["files"]) + mpath.stat().st_size
    if max_bytes is not None and total > max_bytes:
        return f"output is {total} bytes, cap is {max_bytes}"
    for entry in manifest["files"]:
        reason = _check_unsafe(output_dir / entry["name"], entry["name"])
        if reason:
            return reason
    return _check_unsafe(mpath, MANIFEST_NAME)


def verify_output(output_dir: Path, task_id: str, track: str, max_bytes: int | None) -> str | None:
    """None when the output passes the validator's check, otherwise the reason. Never raises, never deletes."""
    try:
        return _verify(Path(output_dir), task_id, track, max_bytes)
    except OSError as e:
        return f"output not accessible: {e}"


# ---------------------------------------------------------------- publisher

def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _take(src: Path, tmp: Path) -> None:
    """Move src to tmp: a rename on the same filesystem, a copy (then unlink of src) otherwise. Then fsync."""
    try:
        os.replace(src, tmp)
        copied = False
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
        shutil.copyfile(src, tmp)
        copied = True
    os.chmod(tmp, 0o644)
    _fsync_file(tmp)
    if copied:
        os.unlink(src)


def _write_synced(path: Path, data: bytes) -> None:
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(path, 0o644)


class Publisher:
    def __init__(self, output_dir: Path, scratch_dir: Path, task_id: str, track: str, max_bytes: int | None):
        self.output_dir = Path(output_dir)
        self.scratch_dir = Path(scratch_dir)
        self.task_id = task_id
        self.track = track
        self.max_bytes = max_bytes

    def _step(self, name: str) -> None:
        """Empty hook called between publication steps; tests replace it to simulate a kill."""

    def best_score(self) -> float | None:
        published = (state.read(self.scratch_dir) or {}).get("published")
        if isinstance(published, dict):
            return published.get("score")
        return None

    def next_freeform_name(self) -> str:
        """w-NNNN.bin with NNNN one above the largest number among the w-NNNN.bin and w-NNNN.bin.tmp files in the
        output directory (w-0001.bin when there are none). The publisher refuses a name the current manifest
        lists, so every version needs a fresh name."""
        try:
            names = [p.name for p in self.output_dir.iterdir()]
        except OSError:
            names = []
        numbers = [int(m.group(1)) for n in names if (m := _FREEFORM_NAME_RE.fullmatch(n))]
        return "w-%04d.bin" % (max(numbers, default=0) + 1)

    # -- helpers

    def _manifest_bytes(self, files: list[dict]) -> bytes:
        manifest = {"version": 1, "task_id": self.task_id, "track": self.track, "files": files}
        return json.dumps(manifest, separators=(",", ":")).encode()

    def _check_cap(self, files: list[dict], manifest_bytes: bytes) -> None:
        total = sum(f["bytes"] for f in files) + len(manifest_bytes)
        if self.max_bytes is not None and total > self.max_bytes:
            raise ValueError(f"output would be {total} bytes, cap is {self.max_bytes}")

    def _commit_manifest(self, manifest_bytes: bytes) -> None:
        out = self.output_dir
        tmp = out / (MANIFEST_NAME + _TMP_SUFFIX)
        _write_synced(tmp, manifest_bytes)
        self._step("manifest-tmp-written")
        os.replace(tmp, out / MANIFEST_NAME)
        _fsync_dir(out)
        self._step("manifest-replaced")

    def _remove_unlisted(self, files: list[dict]) -> None:
        out = self.output_dir
        keep = {PurePosixPath(f["name"]) for f in files} | {PurePosixPath(MANIFEST_NAME)}
        for path in sorted(out.rglob("*"), reverse=True):
            rel = PurePosixPath(path.relative_to(out).as_posix())
            if path.is_dir() and not path.is_symlink():
                if not any(path.iterdir()):
                    path.rmdir()
            elif rel not in keep:
                path.unlink()
        _fsync_dir(out)
        self._step("old-removed")

    def _record(self, score: float | None, note: str) -> None:
        state.write(self.scratch_dir, {"published": {"score": score, "note": note, "time": time.time()}})

    # -- public

    def publish_freeform(self, payloads: dict[str, Path], score: float | None, note: str) -> None:
        """Take ownership of the payload files: after success the source paths no longer exist."""
        if not payloads:
            raise ValueError("no payloads to publish")
        for name in payloads:
            reason = _check_name(name)
            if reason is None and PurePosixPath(name).suffix.lower() in FORBIDDEN_SUFFIXES:
                reason = f"file name {name!r} has a forbidden suffix"
            if reason is None and name.endswith(_TMP_SUFFIX):
                reason = f"file name {name!r} must not end in {_TMP_SUFFIX}"
            if reason:
                raise ValueError(reason)
        if len(payloads) > MANIFEST_MAX_FILES:
            raise ValueError("too many files for the manifest")
        files = [{"name": name, "bytes": Path(p).stat().st_size} for name, p in payloads.items()]
        manifest_bytes = self._manifest_bytes(files)
        self._check_cap(files, manifest_bytes)
        with publication_lock(self.scratch_dir):
            reused = sorted(n for n in payloads if n in self._listed_names())
            if reused:
                raise ValueError(f"names already listed by the current manifest: {reused}; use a new name per version")
            self.output_dir.mkdir(parents=True, exist_ok=True)
            for name, src in payloads.items():
                final = self.output_dir / name
                final.parent.mkdir(parents=True, exist_ok=True)
                tmp = final.with_name(final.name + _TMP_SUFFIX)
                _take(Path(src), tmp)
                os.replace(tmp, final)
            _fsync_dir(self.output_dir)
            self._step("payload-renamed")
            self._commit_manifest(manifest_bytes)
            self._remove_unlisted(files)
            self._record(score, note)

    def _listed_names(self) -> set[str]:
        """Names the current manifest lists; empty when it is missing or does not parse."""
        try:
            manifest, reason = _parse_manifest((self.output_dir / MANIFEST_NAME).read_bytes())
        except OSError:
            return set()
        return set() if reason else {f["name"] for f in manifest["files"]}

    def _previous_fixed(self) -> bool:
        """True when the output already holds a published fixed-track model (manifest lists both files)."""
        try:
            manifest, reason = _parse_manifest((self.output_dir / MANIFEST_NAME).read_bytes())
        except OSError:
            return False
        if reason:
            return False
        names = {f["name"] for f in manifest["files"]}
        return {FIXED_CONFIG_NAME, FIXED_WEIGHTS_NAME} <= names and all(
            (self.output_dir / n).is_file() for n in (FIXED_CONFIG_NAME, FIXED_WEIGHTS_NAME))

    def publish_fixed(self, weights_tmp: Path, config: dict, score: float | None, note: str) -> None:
        """Take ownership of weights_tmp: after success the source path no longer exists."""
        weights_tmp = Path(weights_tmp)
        config_bytes = json.dumps(config, indent=2, sort_keys=True).encode()
        weights_size = weights_tmp.stat().st_size
        files = [{"name": FIXED_CONFIG_NAME, "bytes": len(config_bytes)},
                 {"name": FIXED_WEIGHTS_NAME, "bytes": weights_size}]
        manifest_bytes = self._manifest_bytes(files)
        self._check_cap(files, manifest_bytes)
        out = self.output_dir
        with publication_lock(self.scratch_dir):
            previous = self._previous_fixed()
            if previous:
                if (out / FIXED_WEIGHTS_NAME).stat().st_size != weights_size:
                    raise ValueError("weights size differs from the published weights")
                if (out / FIXED_CONFIG_NAME).read_bytes() != config_bytes:
                    raise ValueError("config differs from the published config")
            out.mkdir(parents=True, exist_ok=True)
            if not previous:
                tmp = out / (FIXED_CONFIG_NAME + _TMP_SUFFIX)
                _write_synced(tmp, config_bytes)
                os.replace(tmp, out / FIXED_CONFIG_NAME)
                _fsync_dir(out)
                self._step("config-written")
            wtmp = out / (FIXED_WEIGHTS_NAME + _TMP_SUFFIX)
            _take(weights_tmp, wtmp)
            os.replace(wtmp, out / FIXED_WEIGHTS_NAME)
            _fsync_dir(out)
            self._step("weights-replaced")
            self._commit_manifest(manifest_bytes)
            self._remove_unlisted(files)
            self._record(score, note)
