"""Checks on the published output of fixed tasks made by make_tasks.py (CI job contract; the same on a host run).

For each task directory:
1. The validator's own structural check: check_fixed_submission(actual, expected_fixed_tensor_set(base, ...)) is
   None, with validator/evaluation/quant_structure.py imported read-only from the G.O.D checkout given.
2. A comparison decode written here from the validator's packed layout, never with src.fixed.export's unpackers:
   value i of a row is stream bits [i*bits, (i+1)*bits), stream bit k is bit k % 32 of word k // 32, the words are
   int32 two's complement; w = (u - z) * scale, z = 2**(bits-1) for a symmetric format (which must carry no
   weight_zero_point tensor), else the written weight_zero_point, packed along dim 0. Rounded to BF16 it must equal,
   bit for bit, the weight the submission's own loader rebuilds from the same file (checkpoint.load_exported, then
   QuantLinear.quantised_weight) for every quantised Linear.

Run from the repository root:  PYTHONPATH=. python ops/ci/check_fixed.py <god_dir> <task_dir> [<task_dir> ...]
Exit 0 when every task passes both checks, 1 otherwise.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from src.core import stio
from src.core.contract import QuantSpec
from src.core.model import load_model
from src.core.modelspec import read_modelspec
from src.fixed import checkpoint


def quant_structure(god_dir: Path):
    sys.path.insert(0, str(god_dir))
    try:
        from validator.evaluation import quant_structure as qs
    finally:
        sys.path.remove(str(god_dir))
    return qs


def tensor_set(qs, header: dict):
    return qs.TensorSet(tensors={n: qs.TensorSpec(dtype=h["dtype"], shape=list(h["shape"])) for n, h in header.items()})


def layout_values(words, bits: int, n: int) -> np.ndarray:
    raw = np.asarray(words).astype(np.int64) & 0xFFFFFFFF
    values = np.zeros((raw.shape[0], n), dtype=np.int64)
    for i in range(n):
        first, shift = divmod(i * bits, 32)
        v = raw[:, first] >> shift
        if shift + bits > 32:
            v = v | (raw[:, first + 1] << (32 - shift))
        values[:, i] = v & ((1 << bits) - 1)
    return values


def bf16_bits_to_f32(bits) -> np.ndarray:
    return (np.asarray(bits).astype(np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def check(qs, task_dir: Path) -> list[str]:
    task = json.loads((task_dir / "task.json").read_text())
    s = json.loads(task["argv"][task["argv"].index("--quant-spec") + 1])
    bits, group, symmetric = s["weight_bits"], s["group_size"], s["symmetric"]
    model_dir = task_dir / "cache" / "models" / "abc123"
    path = task_dir / "ckpt" / "t1" / "repo-5FakeKey" / "model.safetensors"
    ms = read_modelspec(model_dir)
    header = stio.read_header(path)
    base_header: dict = {}
    for shard in ms.shards:
        base_header.update(stio.read_header(shard))
    vspec = qs.QuantFixedSpec(weight_bits=bits, activation=s["activation"], group_size=group, symmetric=symmetric)
    expected = qs.expected_fixed_tensor_set(tensor_set(qs, base_header),
                                            json.loads((model_dir / "config.json").read_text()), vspec)
    problems = []
    reason = qs.check_fixed_submission(tensor_set(qs, header), expected)
    if reason is not None:
        problems.append(f"structure: {reason}")

    spec = QuantSpec(bits, group, symmetric, s["activation"], s["scale_dtype"], s["kv_cache_dtype"], s["act_order"])
    quant = checkpoint.load_exported(path, load_model(model_dir, "cpu"), ms, spec)
    compared = 0
    for lin in ms.linears:
        if lin.name not in quant:
            continue
        prefix = lin.name[: -len(".weight")]
        out, n, groups = lin.out_features, lin.in_features, lin.in_features // group
        u = layout_values(stio.open_tensor(path, f"{prefix}.weight_packed"), bits, n).astype(np.float32)
        scale = bf16_bits_to_f32(stio.open_tensor(path, f"{prefix}.weight_scale")).reshape(out, groups)
        if symmetric:
            if f"{prefix}.weight_zero_point" in header:
                problems.append(f"{prefix}: a symmetric format carries weight_zero_point")
                continue
            z = np.full((out, groups), 2 ** (bits - 1), dtype=np.float32)
        else:
            zwords = np.asarray(stio.open_tensor(path, f"{prefix}.weight_zero_point"))
            z = layout_values(zwords.T, bits, out).T.astype(np.float32)
        w = (u.reshape(out, groups, group) - z[..., None]) * scale[..., None]
        decoded = torch.from_numpy(np.ascontiguousarray(w.reshape(out, n))).to(torch.bfloat16)
        own = quant[lin.name].quantised_weight().detach().to(torch.bfloat16)
        if not torch.equal(decoded, own):
            problems.append(f"{prefix}: the comparison decode differs from the loader's weight "
                            f"({int((decoded != own).sum())} of {decoded.numel()} values)")
        compared += 1
    if compared == 0:
        problems.append("no quantised Linear compared")
    print(f"{task_dir.name}: W{bits}A16 group {group} {'symmetric' if symmetric else 'asymmetric'}: structure "
          f"{'None' if reason is None else 'FAILED'}, comparison decode {compared} linears, "
          f"{'OK' if not problems else 'PROBLEMS: ' + '; '.join(problems)[:600]}")
    return problems


def main():
    qs = quant_structure(Path(sys.argv[1]).resolve())
    bad = 0
    for task_dir in sys.argv[2:]:
        bad += bool(check(qs, Path(task_dir).resolve()))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
