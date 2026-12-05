# tests/test_constants.py
import ast, pathlib

SOURCE_MARKERS = ("G.O.D/", "docs/recon/", "log ", "paper ", "arXiv")

def test_every_constant_names_its_source():
    path = pathlib.Path("src/core/constants.py")
    lines = path.read_text().splitlines()
    tree = ast.parse(path.read_text())
    names = [n.targets[0].id for n in tree.body
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)]
    assert names, "constants.py is empty"
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)):
            continue
        name = node.targets[0].id
        assert name.isupper(), name
        window = "\n".join(lines[max(0, node.lineno - 4): node.end_lineno])
        assert any(m in window for m in SOURCE_MARKERS), f"{name} has no source"

def test_values_fixed_by_the_contract():
    from src.core import constants as c
    assert c.MANIFEST_NAME == "quant_manifest.json"
    assert c.MANIFEST_MAX_FILES == 2048
    assert c.ARTIFACT_MAX_BYTES_MULTIPLIER == 1.25
    assert c.DECODE_SELF_LIMIT_SECONDS == 450.0
    assert c.CONTAINER_MAGIC == b"QTF1"
    assert set(c.FORBIDDEN_SUFFIXES) == {".py", ".pyc", ".pyo", ".pyw", ".so", ".sh", ".bash", ".exe",
                                         ".dll", ".dylib", ".wasm", ".js", ".jar", ".class", ".dockerfile"}
    assert c.FLOOR_CLIP_GRID[0] == 1.0 and min(c.FLOOR_CLIP_GRID) >= 0.4
