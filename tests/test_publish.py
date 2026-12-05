# tests/test_publish.py
import json, os, stat
from pathlib import Path
import pytest
from src.core.publish import Publisher, verify_output

def make(tmp_path, track="freeform", max_bytes=None):
    out, scratch = tmp_path / "out", tmp_path / "scratch"
    return Publisher(out, scratch, "t1", track, max_bytes), out, scratch

def payload(tmp_path, name, n):
    p = tmp_path / name; p.write_bytes(os.urandom(n)); return p

def test_publish_freeform_and_manifest_schema(tmp_path):
    pub, out, _ = make(tmp_path)
    pub.publish_freeform({"w-0001.bin": payload(tmp_path, "a", 1000)}, 5.0, "floor")
    m = json.loads((out / "quant_manifest.json").read_text())
    assert set(m) == {"version", "task_id", "track", "files"}
    assert m["version"] == 1 and m["task_id"] == "t1" and m["track"] == "freeform"
    assert m["files"] == [{"name": "w-0001.bin", "bytes": 1000}]
    assert verify_output(out, "t1", "freeform", None) is None
    assert stat.S_IMODE((out / "w-0001.bin").stat().st_mode) == 0o644
    assert pub.best_score() == 5.0

def test_republish_removes_old_payload(tmp_path):
    pub, out, _ = make(tmp_path)
    pub.publish_freeform({"w-0001.bin": payload(tmp_path, "a", 1000)}, 5.0, "floor")
    pub.publish_freeform({"w-0002.bin": payload(tmp_path, "b", 500)}, 4.0, "coded")
    assert sorted(p.name for p in out.iterdir()) == ["quant_manifest.json", "w-0002.bin"]
    assert verify_output(out, "t1", "freeform", None) is None

STEPS = ["payload-renamed", "manifest-tmp-written", "manifest-replaced", "old-removed"]

@pytest.mark.parametrize("crash_at", STEPS)
def test_crash_at_every_step_leaves_valid_output(tmp_path, crash_at):
    pub, out, _ = make(tmp_path)
    pub.publish_freeform({"w-0001.bin": payload(tmp_path, "a", 1000)}, 5.0, "floor")
    def boom(name):
        if name == crash_at: raise RuntimeError("killed")
    pub._step = boom
    with pytest.raises(RuntimeError):
        pub.publish_freeform({"w-0002.bin": payload(tmp_path, "b", 500)}, 4.0, "coded")
    assert verify_output(out, "t1", "freeform", None) is None
    listed = [f["name"] for f in json.loads((out / "quant_manifest.json").read_text())["files"]]
    assert listed in (["w-0001.bin"], ["w-0002.bin"])

@pytest.mark.parametrize("crash_at", ["payload-renamed", "manifest-tmp-written"])
def test_crash_during_first_publish_leaves_no_manifest(tmp_path, crash_at):
    pub, out, _ = make(tmp_path)
    def boom(name):
        if name == crash_at: raise RuntimeError("killed")
    pub._step = boom
    with pytest.raises(RuntimeError):
        pub.publish_freeform({"w-0001.bin": payload(tmp_path, "a", 10)}, 1.0, "floor")
    assert "missing" in verify_output(out, "t1", "freeform", None)

def test_verify_rejections(tmp_path):
    pub, out, _ = make(tmp_path)
    assert "missing" in verify_output(out, "t1", "freeform", None)
    pub.publish_freeform({"w-0001.bin": payload(tmp_path, "a", 1000)}, 5.0, "floor")
    assert verify_output(out, "other", "freeform", None) is not None
    assert verify_output(out, "t1", "fixed", None) is not None
    manifest_bytes = (out / "quant_manifest.json").stat().st_size
    assert verify_output(out, "t1", "freeform", 1000 + manifest_bytes) is None
    assert verify_output(out, "t1", "freeform", 1000 + manifest_bytes - 1) is not None
    (out / "w-0001.bin").write_bytes(b"x" * 999)
    assert verify_output(out, "t1", "freeform", None) is not None

@pytest.mark.parametrize("bad", ["suffix", "exec", "symlink", "dotdot"])
def test_verify_rejects_unsafe_files(tmp_path, bad):
    out = tmp_path / "out"; out.mkdir()
    name = "w.bin"
    if bad == "suffix": name = "w.py"
    target = out / name; target.write_bytes(b"abc")
    if bad == "exec": target.chmod(0o755)
    if bad == "symlink":
        real = tmp_path / "real"; real.write_bytes(b"abc"); target.unlink(); target.symlink_to(real)
    listed = "../w.bin" if bad == "dotdot" else name
    (out / "quant_manifest.json").write_text(json.dumps(
        {"version": 1, "task_id": "t1", "track": "freeform", "files": [{"name": listed, "bytes": 3}]}))
    assert verify_output(out, "t1", "freeform", None) is not None

def test_publish_fixed_uses_standard_name_and_is_replaceable(tmp_path):
    pub, out, _ = make(tmp_path, track="fixed")
    pub.publish_fixed(payload(tmp_path, "a", 4096), {"model_type": "llama"}, 1.10, "floor")
    pub.publish_fixed(payload(tmp_path, "b", 4096), {"model_type": "llama"}, 1.05, "blockap")
    assert sorted(p.name for p in out.iterdir()) == ["config.json", "model.safetensors", "quant_manifest.json"]
    assert verify_output(out, "t1", "fixed", None) is None
    with pytest.raises(ValueError):
        pub.publish_fixed(payload(tmp_path, "c", 4000), {"model_type": "llama"}, 1.0, "bad size")

def test_state_file_lives_in_scratch(tmp_path):
    pub, out, scratch = make(tmp_path)
    pub.publish_freeform({"w-0001.bin": payload(tmp_path, "a", 10)}, 5.0, "floor")
    assert (scratch / "state.json").exists() and not (out / "state.json").exists()


# ---- fix round 1: tests for the decisions beyond the brief
import errno, time
import numpy as np
from src.core import state
from src.core.publish import publication_lock


def test_reusing_a_listed_name_is_refused(tmp_path):
    pub, out, _ = make(tmp_path)
    pub.publish_freeform({"w-0001.bin": payload(tmp_path, "a", 1000)}, 5.0, "floor")
    with pytest.raises(ValueError):
        pub.publish_freeform({"w-0001.bin": payload(tmp_path, "b", 700)}, 4.0, "again")
    assert verify_output(out, "t1", "freeform", None) is None
    m = json.loads((out / "quant_manifest.json").read_text())
    assert m["files"] == [{"name": "w-0001.bin", "bytes": 1000}]


def test_manifest_is_compact_json(tmp_path):
    pub, out, _ = make(tmp_path)
    pub.publish_freeform({"w-0001.bin": payload(tmp_path, "a", 10)}, 5.0, "floor")
    raw = (out / "quant_manifest.json").read_text()
    assert raw == json.dumps(json.loads(raw), separators=(",", ":"))


def test_copy_fallback_when_rename_crosses_filesystems(tmp_path, monkeypatch):
    pub, out, _ = make(tmp_path)
    src = payload(tmp_path, "a", 3000)
    want = src.read_bytes()
    real = os.replace
    calls = []
    def fake(a, b, *args, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise OSError(errno.EXDEV, "cross-device")
        return real(a, b, *args, **kw)
    monkeypatch.setattr(os, "replace", fake)
    pub.publish_freeform({"w-0001.bin": src}, 5.0, "floor")
    assert (out / "w-0001.bin").read_bytes() == want
    assert not src.exists()
    assert verify_output(out, "t1", "freeform", None) is None


def test_lock_timeout_and_release(tmp_path):
    scratch = tmp_path / "scratch"
    with publication_lock(scratch):
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            with publication_lock(scratch, timeout=0.2):
                pass
        assert time.monotonic() - t0 < 1.5
    with publication_lock(scratch, timeout=0.2):
        pass


def test_state_merge_and_read_failures(tmp_path):
    d = tmp_path / "d"
    assert state.read(d) is None
    state.write(d, {"a": 1})
    state.write(d, {"b": 2})
    assert state.read(d) == {"a": 1, "b": 2}
    state.write(d, {"a": 3})
    assert state.read(d) == {"a": 3, "b": 2}
    (d / "state.json").write_text("{not json")
    assert state.read(d) is None


def test_byte_cap_on_publish(tmp_path):
    pub, out, _ = make(tmp_path)
    src = payload(tmp_path, "a", 1000)
    pub.publish_freeform({"w-0001.bin": src}, 5.0, "floor")
    size = (out / "quant_manifest.json").stat().st_size
    pub2, out2, _ = make(tmp_path / "x", max_bytes=1000 + size - 1)
    src2 = payload(tmp_path, "b", 1000)
    with pytest.raises(ValueError):
        pub2.publish_freeform({"w-0001.bin": src2}, 5.0, "floor")
    assert not (out2 / "quant_manifest.json").exists() and src2.exists()
    pub3, out3, _ = make(tmp_path / "y", max_bytes=1000 + size)
    pub3.publish_freeform({"w-0001.bin": src2}, 5.0, "floor")
    assert verify_output(out3, "t1", "freeform", 1000 + size) is None


def test_publish_takes_ownership_of_sources(tmp_path):
    pub, _, _ = make(tmp_path)
    a = payload(tmp_path, "a", 10)
    pub.publish_freeform({"w-0001.bin": a}, 5.0, "floor")
    assert not a.exists()
    pubf, _, _ = make(tmp_path / "f", track="fixed")
    w = payload(tmp_path, "w", 10)
    pubf.publish_fixed(w, {"k": 1}, 1.0, "floor")
    assert not w.exists()


def test_fixed_republish_with_different_config_is_refused(tmp_path):
    pub, out, _ = make(tmp_path, track="fixed")
    pub.publish_fixed(payload(tmp_path, "a", 64), {"k": 1}, 1.0, "floor")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    w2 = payload(tmp_path, "b", 64)
    with pytest.raises(ValueError):
        pub.publish_fixed(w2, {"k": 2}, 0.9, "other")
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert verify_output(out, "t1", "fixed", None) is None


def test_next_freeform_name(tmp_path):
    pub, out, _ = make(tmp_path)
    assert pub.next_freeform_name() == "w-0001.bin"          # no output directory yet
    out.mkdir()
    for name in ("w-0003.bin", "w-0007.bin.tmp", "other.bin", "w-12.bin", "w-0099.txt", "quant_manifest.json"):
        (out / name).write_bytes(b"x")
    assert pub.next_freeform_name() == "w-0008.bin"          # .tmp counts, odd names do not
    pub.publish_freeform({pub.next_freeform_name(): payload(tmp_path, "a", 10)}, 1.0, "floor")
    assert pub.next_freeform_name() == "w-0009.bin"
