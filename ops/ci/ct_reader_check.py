"""Conformance check: our exported pack-quantized checkpoint is decompressed by the compressed-tensors library's
own reader (PackedQuantizationCompressor.decompress) and every linear weight is compared, as bf16 bits, with
our QuantLinear.quantised_weight(). Library function used: PackedQuantizationCompressor.decompress(state_dict, scheme). Adapted from the lab's checks/ct_reader_check.py (changes: no lab path, the repo
root is the checkout this file lives in, QuantizationScheme is imported, one result line per case).

Covers the validator's six launch formats (core.models.quant_models.LAUNCH_QUANT_FORMATS @ ab576983): group size
32/64/128 and both symmetric and asymmetric. A symmetric case never builds or reads a weight_zero_point tensor
(the validator's decode assumes the fixed offset 2**(bits-1) instead; see src/fixed/floor.quantise_linear).

Run from the repository root, in an environment with compressed-tensors, torch, transformers, safetensors, numpy:
    python ops/ci/ct_reader_check.py --out <dir>
Exit status 1 when anything differs or nothing was compared."""

import argparse
import shutil
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# (weight_bits, group_size, symmetric), one per QuantFormat in LAUNCH_QUANT_FORMATS (core/models/quant_models.py
# @ab576983): W3A16_ASYM_G128, W3A16_SYM_G128, W2A16_ASYM_G128, W2A16_ASYM_G64, W2A16_SYM_G64, W2A16_ASYM_G32.
LAUNCH_FORMATS: tuple[tuple[int, int, bool], ...] = (
    (3, 128, False), (3, 128, True), (2, 128, False), (2, 64, False), (2, 64, True), (2, 32, False))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bits", default="2,3", help="comma-separated bit widths to run (2 -> g32/g64/g128, 3 -> g128)")
    args = p.parse_args()
    wanted = {int(b) for b in args.bits.split(",")}
    sys.path[:0] = [str(REPO)]

    import compressed_tensors
    import numpy as np
    import torch
    import transformers
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
    from safetensors import safe_open
    from src.core.contract import QuantSpec
    from src.core.model import load_model
    from src.core.modelspec import read_modelspec
    from src.fixed import checkpoint
    from tests.synth_hf import make_hf_model_dir

    print("versions: torch", torch.__version__, "transformers", transformers.__version__,
          "compressed_tensors", compressed_tensors.__version__, flush=True)
    if 3 not in wanted:
        print("3-bit cases (tied-w3g128, untied-w3g128) not run with this library: the validator's contract is the dense "
              "layout, 3-bit as a contiguous bitstream (validator/evaluation/quant_structure.py, packed_layout: "
              "compressed-tensors 0.17.0's own packer pads 3-bit to 10 values a word, but vLLM never calls it on load)",
              flush=True)
    shutil.rmtree(args.out, ignore_errors=True)
    total = 0
    bad = False
    for tied in (True, False):
        for bits, group, symmetric in LAUNCH_FORMATS:
            if bits not in wanted:
                continue
            sym_tag = "sym" if symmetric else "asym"
            case = args.out / f"{'tied' if tied else 'untied'}-w{bits}g{group}-{sym_tag}"
            first_difference = None
            compared = 0
            model_dir = make_hf_model_dir(case / "model", tied=tied, hidden=128)
            ms = read_modelspec(model_dir)
            spec = QuantSpec(bits, group, symmetric, "bf16", "bfloat16", "bfloat16", False)
            model = load_model(model_dir, "cpu")
            quant = checkpoint.quantise_model(model, ms, spec)
            path = case / "model.safetensors"
            checkpoint.export_model(path, model, ms, spec, quant)
            scheme = QuantizationScheme(targets=["Linear"], weights=QuantizationArgs(
                num_bits=bits, type="int", symmetric=symmetric, strategy="group", group_size=group))
            with safe_open(str(path), framework="pt", device="cpu") as f:
                shape_problem = None
                for name, q in quant.items():
                    # Expected layout, from the validator's packed_layout (validator/evaluation/quant_structure.py, docstring
                    # of packed_layout, c63079f6): weight_packed I32 [out, ceil(in*bits/32)], weight_scale BF16 [out, in//group],
                    # weight_shape I64 [2], weight_zero_point I32 [ceil(out*bits/32), in//group] (asymmetric only: a
                    # symmetric checkpoint must never carry one, the validator's structural check rejects it as "extra").
                    out_f, in_f = (int(v) for v in f.get_tensor(f"{name.removesuffix('.weight')}.weight_shape").tolist())
                    expected = {"weight_packed": (torch.int32, (out_f, -(-in_f * bits // 32))),
                                "weight_scale": (torch.bfloat16, (out_f, in_f // group)),
                                "weight_shape": (torch.int64, (2,))}
                    if not symmetric:
                        expected["weight_zero_point"] = (torch.int32, (-(-out_f * bits // 32), in_f // group))
                    for suffix, (dt, shp) in expected.items():
                        t = f.get_tensor(f"{name.removesuffix('.weight')}.{suffix}")
                        if shape_problem is None and (t.dtype != dt or tuple(t.shape) != shp):
                            shape_problem = f"{name}.{suffix} is {t.dtype} {tuple(t.shape)}, expected {dt} {shp}"
                    if shape_problem is None and symmetric and f"{name.removesuffix('.weight')}.weight_zero_point" in f.keys():
                        shape_problem = f"{name}: weight_zero_point present on a symmetric format"
                print(f"{case.name}: shapes as the validator's packed_layout: "
                      f"{'ok' if shape_problem is None else 'MISMATCH ' + shape_problem}", flush=True)
                bad = bad or shape_problem is not None
                for name, q in quant.items():
                    prefix = name.removesuffix(".weight")
                    data = {"weight_packed": f.get_tensor(f"{prefix}.weight_packed"),
                            "weight_scale": f.get_tensor(f"{prefix}.weight_scale"),
                            "weight_shape": f.get_tensor(f"{prefix}.weight_shape")}
                    if not symmetric:
                        data["weight_zero_point"] = f.get_tensor(f"{prefix}.weight_zero_point")
                    try:
                        dense = PackedQuantizationCompressor.decompress(data, scheme)["weight"]
                    except Exception as e:  # the library failing on OUR tensors is a finding
                        compared += 1
                        if first_difference is None:
                            first_difference = f"{name}: the library raised {e!r} on our tensors " + str(
                                {k: (str(v.dtype), tuple(v.shape)) for k, v in data.items()})
                            traceback.print_exc()
                        continue
                    ours = q.quantised_weight().detach().to(torch.bfloat16)
                    theirs = dense.detach().to("cpu").to(torch.bfloat16)
                    compared += 1
                    same = ours.shape == theirs.shape and np.array_equal(
                        ours.contiguous().view(torch.int16).numpy(), theirs.contiguous().view(torch.int16).numpy())
                    if not same and first_difference is None:
                        first_difference = f"{name} (ours {tuple(ours.shape)}, theirs {tuple(theirs.shape)})"
                        if ours.shape == theirs.shape:
                            idx = (ours != theirs).flatten().nonzero()[:5].flatten().tolist()
                            first_difference += " at flat indices " + str(idx) + ": ours " + str(
                                ours.flatten()[idx].float().tolist()) + " theirs " + str(theirs.flatten()[idx].float().tolist())
            verdict = "same" if first_difference is None else f"DIFFERENT: first difference {first_difference}"
            print(f"{case.name}: {compared} linears compared, {verdict}", flush=True)
            total += compared
            bad = bad or first_difference is not None
    shutil.rmtree(args.out, ignore_errors=True)
    return 1 if bad or total == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
