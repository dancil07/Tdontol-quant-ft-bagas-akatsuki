"""The supervisor gives the worker expandable CUDA segments unless the environment already sets the allocator (S12-F3)."""

import sys

from src import main as supervisor
from tests.test_supervisor import setup

NAME = "PYTORCH_CUDA_ALLOC_CONF"
WRITE_ENV = """
import os, sys
from pathlib import Path
Path(os.environ["ALLOC_OUT"]).write_text(os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "<unset>"))
sys.exit(3)
"""


def _run(tmp_path, capfd, env_extra=None):
    argv, env, cache, ckpt, out = setup(tmp_path, "fixed")
    seen = tmp_path / "alloc.txt"
    env = {**env, "ALLOC_OUT": str(seen), **(env_extra or {})}
    supervisor.run(argv, env, cache, ckpt, worker_cmd=[sys.executable, "-c", WRITE_ENV])
    return seen.read_text(), capfd.readouterr().out


def test_the_worker_gets_expandable_segments_when_nothing_set_the_allocator(tmp_path, monkeypatch, capfd):
    monkeypatch.delenv(NAME, raising=False)
    value, log = _run(tmp_path, capfd)
    assert value == "expandable_segments:True"
    assert "cuda allocator: expandable_segments:True (set by us)" in log


def test_an_existing_allocator_setting_is_kept(tmp_path, monkeypatch, capfd):
    monkeypatch.setenv(NAME, "max_split_size_mb:128")
    value, log = _run(tmp_path, capfd)
    assert value == "max_split_size_mb:128"
    assert "cuda allocator: (kept from the environment: max_split_size_mb:128)" in log


def test_a_setting_passed_in_the_task_environment_is_kept(tmp_path, monkeypatch, capfd):
    monkeypatch.delenv(NAME, raising=False)
    value, _log = _run(tmp_path, capfd, {NAME: "garbage_collection_threshold:0.8"})
    assert value == "garbage_collection_threshold:0.8"
