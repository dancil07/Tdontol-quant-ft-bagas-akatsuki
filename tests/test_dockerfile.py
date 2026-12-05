# tests/test_dockerfile.py
import re
from pathlib import Path

TEXT = Path("ops/docker/standalone-text-trainer.dockerfile").read_text()

def test_base_image_is_digest_pinned_and_trusted():
    froms = re.findall(r"^FROM\s+(\S+)", TEXT, flags=re.M)
    assert len(froms) == 1
    assert re.fullmatch(r"pytorch/pytorch@sha256:[0-9a-f]{64}", froms[0]), froms[0]

def test_pip_installs_are_hash_locked_and_nothing_is_fetched_ad_hoc():
    assert "--require-hashes" in TEXT and "requirements/trainer.lock" in TEXT
    assert not re.search(r"\b(curl|wget)\b", TEXT) and not re.search(r"^ADD\s+https?://", TEXT, flags=re.M)

def test_runtime_is_offline_and_entrypoint_is_the_supervisor():
    assert "HF_HUB_OFFLINE=1" in TEXT and "TRANSFORMERS_OFFLINE=1" in TEXT
    assert re.search(r'ENTRYPOINT\s+\["python",\s*"-m",\s*"src\.main"\]', TEXT)
    assert "COPY src" in TEXT and "COPY decoder" in TEXT

def test_lock_has_a_hash_on_every_requirement():
    lock = Path("requirements/trainer.lock").read_text()
    reqs = [l for l in lock.splitlines() if re.match(r"^[A-Za-z0-9_.-]+==", l)]
    assert {r.split("==")[0].lower() for r in reqs} >= {"numpy", "zstandard"}
    assert lock.count("--hash=sha256:") >= len(reqs)
