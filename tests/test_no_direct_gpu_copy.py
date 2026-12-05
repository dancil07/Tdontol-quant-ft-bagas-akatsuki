"""RUN-F29: on some hosts every direct copy between two GPUs is wrong, so every move between devices goes through
src/core/devices.py. This lint reads every other src file. Set LINT_SRC to lint another tree (a copy of an old commit)."""
import os
import re
from pathlib import Path

ROOT = Path(os.environ.get("LINT_SRC", "src"))
TO_TEACHER = re.compile(r"\.to\([^)]*\b(teacher_device|t_device)\b")
CUDA_INDEX = re.compile(r"""["']cuda:\d""")
DEVICE_MAP = re.compile(r"\bdevice_map\s*=")
SANCTIONED_CALL = 'devices.module_to_device(state.teacher, "cuda:1")'  # src/fixed/e2e.py: the one placement of the teacher
# Not a copy: the default device of the first GPU, chosen when the stage starts.
SANCTIONED_DEFAULT = 'torch.device("cuda:0" if torch.cuda.is_available() else "cpu")'


def problems_in(text: str, name: str) -> list[str]:
    found = []
    for no, line in enumerate(text.splitlines(), 1):
        code = line.split("#", 1)[0]
        where = f"{name}:{no}: {line.strip()}"
        if TO_TEACHER.search(code):
            found.append(f"{where}: .to() with the teacher's device, use devices.to_device")
        if CUDA_INDEX.search(code) and SANCTIONED_CALL not in code and SANCTIONED_DEFAULT not in code:
            found.append(f"{where}: a literal cuda device index, use src/core/devices.py")
        if DEVICE_MAP.search(code):
            found.append(f"{where}: device_map=, use src/core/devices.py")
    return found


def sources() -> list[Path]:
    return [p for p in sorted(ROOT.rglob("*.py")) if p.relative_to(ROOT).as_posix() != "core/devices.py"]


def test_the_lint_sees_each_mistake_and_accepts_the_sanctioned_lines():
    bad = ("ids = x.to(teacher_device)\nstate.teacher.to(\"cuda:1\")\nm = load(device_map='auto')\n"
           "y = z.to(t_device, non_blocking=True)\n")
    assert len(problems_in(bad, "sample")) == 4
    ok = (f"    {SANCTIONED_CALL}\n    d = {SANCTIONED_DEFAULT}\nids = devices.to_device(x, teacher_device)\n"
          "# the model on cuda:1 teaches\nx = a.to(dtype)\n")
    assert problems_in(ok, "sample") == []


def test_no_direct_copy_between_gpus_outside_devices_py():
    files = sources()
    assert len(files) >= 20
    found = [p for path in files for p in problems_in(path.read_text(), path.as_posix())]
    assert not found, "\n".join(found)
