import re
from pathlib import Path

CREATORS = re.compile(r"torch\.(zeros|ones|full|empty|arange|eye|tensor|as_tensor|randn|rand|randint|randperm|linspace)\(")

def torch_sources():
    return [p for p in sorted(Path("src").rglob("*.py")) if re.search(r"^\s*(import torch|from torch)", p.read_text(), re.M)]

def problems_in(text: str, name: str) -> list[str]:
    found = []
    for no, line in enumerate(text.splitlines(), 1):
        if "# device:" in line:
            continue                                  # deliberately on the CPU, with the reason in the comment
        code = line.split("#", 1)[0]
        if CREATORS.search(code) and "device=" not in code:
            found.append(f"{name}:{no}: tensor created without device=: {line.strip()}")
        if ".numpy()" in code and ".cpu()" not in code:
            found.append(f"{name}:{no}: .numpy() without .cpu(): {line.strip()}")
    return found

def test_the_lint_sees_the_two_mistakes_and_accepts_the_marked_line():
    bad = "x = torch.zeros(3)\ny = t.numpy()\nz = torch.zeros(3, device=t.device)\nw = t.cpu().numpy()\nv = torch.tensor([1.0])  # device: cpu result\n"
    assert len(problems_in(bad, "sample")) == 2

def test_tensors_are_created_on_an_explicit_device_and_numpy_goes_through_cpu():
    assert len(torch_sources()) >= 5
    found = [p for path in torch_sources() for p in problems_in(path.read_text(), str(path))]
    assert not found, "\n".join(found)
