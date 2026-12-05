from src.core import resources


def v1(tmp_path, usage, stat=None):
    d = tmp_path / "memory"
    d.mkdir(parents=True, exist_ok=True)
    (d / "memory.usage_in_bytes").write_text(f"{usage}\n")
    if stat is not None:
        (d / "memory.stat").write_text(stat)


def v2(tmp_path, current, stat=None):
    (tmp_path / "memory.current").write_text(f"{current}\n")
    if stat is not None:
        (tmp_path / "memory.stat").write_text(stat)


V1_STAT = "total_cache 12228038656\ntotal_rss 3875954688\ntotal_inactive_file 3157032960\ntotal_active_file 9000000000\n"


def test_v1_without_page_cache(tmp_path):
    v1(tmp_path, 16230408192, V1_STAT)
    assert resources.ram_used_bytes(tmp_path) == 16230408192 - 9000000000 - 3157032960


def test_v1_without_stat_file(tmp_path):
    v1(tmp_path, 16230408192)
    assert resources.ram_used_bytes(tmp_path) == 16230408192


def test_v1_plain_file_lines_when_no_total(tmp_path):
    v1(tmp_path, 100, "active_file 10\ninactive_file 20\n")
    assert resources.ram_used_bytes(tmp_path) == 70


def test_v2(tmp_path):
    v2(tmp_path, 5000000, "anon 1\ninactive_file 1000000\nactive_file 500000\n")
    assert resources.ram_used_bytes(tmp_path) == 3500000


def test_stat_larger_than_usage(tmp_path):
    v2(tmp_path, 100, "inactive_file 1000\nactive_file 500\n")
    assert resources.ram_used_bytes(tmp_path) == 0


def test_garbage_stat_lines(tmp_path):
    v2(tmp_path, 4242, "inactive_file lots\nactive_file\nnonsense here too\n\n")
    assert resources.ram_used_bytes(tmp_path) == 4242


def test_nothing_readable(tmp_path):
    assert resources.ram_used_bytes(tmp_path) is None
