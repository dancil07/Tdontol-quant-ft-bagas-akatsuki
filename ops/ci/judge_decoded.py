"""Judge a decoded directory with the validator's check_decoded_output against the tiny model's tensors.
Usage (PYTHONPATH includes the validator checkout): python ops/ci/judge_decoded.py <decoded_dir> <model_dir>
"""
import sys
from pathlib import Path

from trainer.quant_decode.output_check import ExpectedTensors, check_decoded_output

check = check_decoded_output(Path(sys.argv[1]), ExpectedTensors.from_safetensors_dir(Path(sys.argv[2])))
print(check)
sys.exit(0 if check.ok else 1)
