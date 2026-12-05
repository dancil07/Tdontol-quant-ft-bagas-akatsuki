import importlib.util, json, os, subprocess, sys
import numpy as np
import pytest
from src.core import constants
from src.core.modelspec import read_modelspec
from src.freeform.codec import container, sideinfo, tables as T
from tests.synth import laplace_levels, make_model_dir

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "NUMEXPR_MAX_THREADS", "RAYON_NUM_THREADS")

def load_decoder():
    spec = importlib.util.spec_from_file_location("qt_decode_sandbox", "decoder/decode.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

SPY = r'''
import importlib.abc, json, os, runpy, sys
names, report = sys.argv[1].split(","), sys.argv[2]
seen = {}
class Spy(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name == "numpy" and not seen:
            seen.update({k: os.environ.get(k) for k in names})
        return None
sys.meta_path.insert(0, Spy())
sys.argv = ["decode.py"] + sys.argv[3:]
code = None
try:
    runpy.run_path("decoder/decode.py", run_name="__main__")
except SystemExit as e:
    code = e.code
with open(report, "w") as f:
    json.dump({"at_numpy_import": seen, "exit": code}, f)
'''

def lossless_artifact(tmp_path, segment_bytes=100_000):
    ms = read_modelspec(make_model_dir(tmp_path / "m", tied=False, store_head=True))
    art = tmp_path / "art"; art.mkdir()
    container.write_lossless_artifact(ms, art / "w.bin", workers=1, segment_bytes=segment_bytes)
    return ms, art

def coded_artifact(tmp_path):
    """One container: a coded 2048 x 4096 tensor and a lossless one."""
    art = tmp_path / "art"; art.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11); k = laplace_levels(rng, 2048, 4096); rc, cc = sideinfo.classes_from_levels(k)
    ts = T.build_tables([(k, rc, cc)])
    rs = sideinfo.round_bf16(np.full(2048, 0.01, np.float32))
    w = container.ArtifactWriter(art / "w.bin")
    w.add_coded("a.weight", k, rs, None, "BF16", ts, rc, cc)
    w.add_lossless("b.bias", (3000,), rng.integers(0, 2**16, 3000).astype(np.uint16))
    w.close()
    return art

def test_thread_pools_are_single_before_numpy_loads(tmp_path):
    ms, art = lossless_artifact(tmp_path)
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), **{k: "16" for k in THREAD_VARS}}
    report = tmp_path / "report.json"
    r = subprocess.run([sys.executable, "-c", SPY, ",".join(THREAD_VARS), str(report), str(art), str(tmp_path / "out"),
                        "--workers", "3"], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    got = json.loads(report.read_text())
    assert got["exit"] == 0 and got["at_numpy_import"] == {k: "1" for k in THREAD_VARS}
    assert len(list((tmp_path / "out").iterdir())) > 1 and container.check_decoded(tmp_path / "out", ms, lambda t: None) is None

def test_importing_the_decoder_leaves_the_environment_alone(monkeypatch):
    for k in THREAD_VARS: monkeypatch.setenv(k, "7")
    mod = load_decoder()
    assert all(os.environ[k] == "7" for k in THREAD_VARS) and mod._THREAD_HINT == "7"

def test_default_worker_count_follows_the_sandbox_limits(tmp_path):
    d = load_decoder()
    assert d._pick_workers(128, None, None) == 16            # not pinned, nothing readable: never more than the sandbox gives
    assert d._pick_workers(20, 16, "16") == 16               # pinned to a share of 20 cores with a quota of 16
    assert d._pick_workers(4, 4, "4") == 4
    assert d._pick_workers(128, 8, None) == 8 and d._pick_workers(128, None, "6") == 6
    assert d._pick_workers(128, None, "many") == 16 and d._pick_workers(128, None, "0") == 16
    assert d._pick_workers(0, None, None) == 1
    v2 = tmp_path / "v2"; v2.mkdir()
    (v2 / "cpu.max").write_text("1600000 100000\n"); assert d._cgroup_cpus(v2) == 16
    (v2 / "cpu.max").write_text("150000 100000\n"); assert d._cgroup_cpus(v2) == 2
    (v2 / "cpu.max").write_text("max 100000\n"); assert d._cgroup_cpus(v2) is None
    (v2 / "cpu.max").write_text("garbage\n"); assert d._cgroup_cpus(v2) is None
    v1 = tmp_path / "v1"; (v1 / "cpu").mkdir(parents=True)
    (v1 / "cpu" / "cpu.cfs_quota_us").write_text("400000\n"); (v1 / "cpu" / "cpu.cfs_period_us").write_text("100000\n")
    assert d._cgroup_cpus(v1) == 4
    (v1 / "cpu" / "cpu.cfs_quota_us").write_text("-1\n"); assert d._cgroup_cpus(v1) is None
    assert d._cgroup_cpus(tmp_path / "missing") is None

def test_memory_limit_and_fit(tmp_path):
    d = load_decoder(); gib = 1 << 30
    v2 = tmp_path / "v2"; v2.mkdir()
    (v2 / "memory.max").write_text(f"{8 * gib}\n"); assert d._memory_limit(v2) == 8 * gib
    (v2 / "memory.max").write_text("max\n"); assert d._memory_limit(v2) is None
    v1 = tmp_path / "v1"; (v1 / "memory").mkdir(parents=True)
    (v1 / "memory" / "memory.limit_in_bytes").write_text(f"{20 * gib}\n"); assert d._memory_limit(v1) == 20 * gib
    (v1 / "memory" / "memory.limit_in_bytes").write_text("9223372036854771712\n"); assert d._memory_limit(v1) is None
    assert d._memory_limit(tmp_path / "missing") is None
    assert d._fit_workers(16, 300 << 20, 8 * gib) == 16 and d._fit_workers(16, gib, 8 * gib) == 6
    assert d._fit_workers(16, 20 * gib, 8 * gib) == 1 and d._fit_workers(16, gib, None) == 16

def test_child_memory_estimate_follows_the_header(tmp_path):
    d = load_decoder(); art = coded_artifact(tmp_path)
    segs = d._collect(art); h = segs[0].header
    coded = [e for s in h["seg"] for e in s["t"] if e["k"] == "rc"]
    plain = [e for s in h["seg"] for e in s["t"] if e["k"] == "ll"]
    assert coded and plain
    slot = max((h["ts"][e["ts"]]["nx"] + 1) * 65536 * 4 for e in coded)
    chunk = max(min(e["s"][0], e["rp"]) * e["s"][1] for e in coded) * d._CHUNK_BYTES_PER_SYMBOL
    flat = max(c[3] for e in plain for c in e["c"]) * d._LOSSLESS_BYTES_PER_ELEMENT
    stream = max(s["st"][1] + s["w"][1] for s in h["seg"] if s["st"] is not None)
    assert d._child_bytes(segs) == d._PROCESS_BASE_BYTES + d._TABLE_SETS_KEPT * slot + max(chunk, flat) + 2 * stream
    ms, lossless = lossless_artifact(tmp_path / "plain")
    only = d._collect(lossless); biggest = max(c[3] for s in only for e in s.seg["t"] for c in e["c"])
    assert d._child_bytes(only) == d._PROCESS_BASE_BYTES + biggest * d._LOSSLESS_BYTES_PER_ELEMENT

PEAK = ("import resource, subprocess, sys; r = subprocess.run(sys.argv[1:]); "
        "m = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss; "
        "print(m if sys.platform == 'darwin' else m * 1024); sys.exit(r.returncode)")

def test_estimate_is_above_the_measured_peak(tmp_path):
    d = load_decoder(); art = coded_artifact(tmp_path)
    r = subprocess.run([sys.executable, "-c", PEAK, sys.executable, "decoder/decode.py", str(art), str(tmp_path / "out"),
                        "--workers", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    peak, estimate = int(r.stdout.split()[-1]), d._child_bytes(d._collect(art))
    print(f"decoder peak RSS {peak / 2**20:.0f} MiB, estimate {estimate / 2**20:.0f} MiB")
    assert peak <= estimate <= 4 * peak

def test_decode_to_rehearses_the_sandbox_command(tmp_path, monkeypatch):
    ms, art = lossless_artifact(tmp_path)
    calls = []; real = subprocess.Popen
    def spy(cmd, **kw):
        calls.append((list(cmd), kw.get("env"))); return real(cmd, **kw)
    monkeypatch.setattr(container.subprocess, "Popen", spy)
    container.decode_to(art, tmp_path / "o1", None, 60.0); container.decode_to(art, tmp_path / "o2", 2, 60.0)
    (cmd1, env1), (cmd2, env2) = calls
    assert "--workers" not in cmd1 and cmd2[-2:] == ["--workers", "2"]
    assert constants.DECODE_SANDBOX_CPUS == 16 and all(env1[k] == "16" and env2[k] == "16" for k in THREAD_VARS)
    assert container.check_decoded(tmp_path / "o1", ms, lambda t: None) is None
