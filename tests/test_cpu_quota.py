import json
import sys

import pytest

from src import main as supervisor
from src.core import cpu
from tests.test_supervisor import setup

NAMES = ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
         "NUMEXPR_MAX_THREADS", "RAYON_NUM_THREADS"]


def v2(root, text):
    root.mkdir(parents=True, exist_ok=True)
    (root / "cpu.max").write_text(text)


def v1(root, quota, period, sub="cpu"):
    d = root / sub
    d.mkdir(parents=True, exist_ok=True)
    (d / "cpu.cfs_quota_us").write_text(quota)
    (d / "cpu.cfs_period_us").write_text(period)


@pytest.fixture(autouse=True)
def mask96(monkeypatch):
    monkeypatch.setattr(cpu, "_mask_cpus", lambda: 96)


@pytest.mark.parametrize("text, want", [("765000 100000", 8), ("max 100000", 96), ("50000 100000", 1),
                                        ("800000 100000", 8)])
def test_v2(tmp_path, text, want):
    v2(tmp_path, text)
    assert cpu.usable_cpus(tmp_path) == want


def test_v2_quota_value(tmp_path):
    v2(tmp_path, "765000 100000")
    assert cpu.cgroup_cpu_quota(tmp_path) == pytest.approx(7.65)
    v2(tmp_path, "max 100000")
    assert cpu.cgroup_cpu_quota(tmp_path) is None


def test_v1_under_cpu(tmp_path):
    v1(tmp_path, "765000\n", "100000\n")
    assert cpu.usable_cpus(tmp_path) == 8


def test_v1_no_quota(tmp_path):
    v1(tmp_path, "-1", "100000")
    assert cpu.usable_cpus(tmp_path) == 96


def test_v1_only_cpuacct(tmp_path):
    v1(tmp_path, "765000", "100000", sub="cpu,cpuacct")
    assert cpu.usable_cpus(tmp_path) == 8


def test_garbage(tmp_path):
    v1(tmp_path, "lots", "few")
    assert cpu.usable_cpus(tmp_path) == 96
    v2(tmp_path, "what ever")
    assert cpu.usable_cpus(tmp_path) == 96


def test_period_zero(tmp_path):
    v1(tmp_path, "765000", "0")
    assert cpu.usable_cpus(tmp_path) == 96


def test_no_files(tmp_path):
    assert cpu.cgroup_cpu_quota(tmp_path) is None
    assert cpu.usable_cpus(tmp_path) == 96


def test_mask_smaller_than_quota(tmp_path, monkeypatch):
    monkeypatch.setattr(cpu, "_mask_cpus", lambda: 4)
    v2(tmp_path, "1600000 100000")
    assert cpu.usable_cpus(tmp_path) == 4


def test_thread_env_fills_only_missing():
    out = cpu.thread_env({"OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": ""}, 8)
    assert out == {n: "8" for n in NAMES if n != "OMP_NUM_THREADS"}


def test_supervisor_passes_thread_variables_on(tmp_path, monkeypatch):
    for n in NAMES:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    monkeypatch.setattr(supervisor, "usable_cpus", lambda: 5)
    argv, env, cache, ckpt, out = setup(tmp_path, "freeform")
    dump = tmp_path / "env.json"
    code = ("import json, os, sys; json.dump(dict(os.environ), open(sys.argv[1], 'w'))")
    supervisor.run(argv, env, cache, ckpt, worker_cmd=[sys.executable, "-c", code, str(dump), "--"])
    seen = json.loads(dump.read_text())
    assert seen["OMP_NUM_THREADS"] == "3"
    assert all(seen[n] == "5" for n in NAMES if n != "OMP_NUM_THREADS")
