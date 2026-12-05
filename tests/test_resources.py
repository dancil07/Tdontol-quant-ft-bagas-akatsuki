# tests/test_resources.py
from src.core import resources

def test_cgroup_limits(tmp_path):
    physical = resources.ram_limit_bytes(tmp_path)                 # without cgroup files: physical RAM
    assert physical > 2**30
    (tmp_path / "memory.max").write_text("1073741824\n"); (tmp_path / "memory.current").write_text("4096\n")
    assert resources.ram_limit_bytes(tmp_path) == 2**30 and resources.ram_used_bytes(tmp_path) == 4096
    (tmp_path / "memory.max").write_text("max\n")
    assert resources.ram_limit_bytes(tmp_path) == physical
    v1 = tmp_path / "v1"; (v1 / "memory").mkdir(parents=True); (v1 / "memory" / "memory.limit_in_bytes").write_text("2147483648")
    assert resources.ram_limit_bytes(v1) == 2**31 and resources.ram_used_bytes(v1) is None

def test_gpu_queries_do_not_fail_without_cuda():
    assert resources.gpu_count() >= 0
    if resources.gpu_count() == 0:
        assert resources.gpu_free_bytes(0) is None
        assert resources.gpu_total_bytes(0) is None
