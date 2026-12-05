"""Parser for the task's command-line arguments and environment. No torch, no transformers."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


class ContractError(Exception):
    """The task description is missing, malformed or of a kind this entry does not handle."""


@dataclass(frozen=True)
class QuantSpec:
    weight_bits: int
    group_size: int
    symmetric: bool
    activation: str
    scale_dtype: str
    kv_cache_dtype: str
    act_order: bool


@dataclass(frozen=True)
class QuantTarget:
    reference_model: str
    reference_loss: float
    reference_sku: str
    knee: float | None
    cap: float | None
    penalty_curvature: float | None
    knee_loss: float | None
    cap_loss: float | None


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    task_type: str
    track: str  # "fixed" | "freeform"
    model_dir: Path
    train_path: Path
    calibration_path: Path
    output_dir: Path
    scratch_dir: Path
    dataset_type: dict
    data_kind: str  # "instruct" | "chat"
    hours: float
    spec: QuantSpec | None
    target: QuantTarget
    baseline_stats: dict | None


_TRACKS = {"QuantFixedTask": "fixed", "QuantFreeformTask": "freeform"}


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse must not call sys.exit
        raise ContractError(message)


def _build_parser() -> argparse.ArgumentParser:
    p = _Parser(add_help=False, allow_abbrev=False)
    p.add_argument("--task-id", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--dataset")
    p.add_argument("--dataset-type", required=True)
    p.add_argument("--task-type", required=True)
    p.add_argument("--file-format")
    p.add_argument("--expected-repo-name", required=True)
    p.add_argument("--hours-to-complete", required=True, type=float)
    p.add_argument("--quant-spec")
    return p


def _json_object(text: str, what: str) -> dict:
    try:
        value = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{what} is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"{what} must be a JSON object")
    return value


def _parse_spec(text: str) -> QuantSpec:
    raw = _json_object(text, "quant spec")
    try:
        return QuantSpec(
            weight_bits=int(raw["weight_bits"]),
            group_size=int(raw["group_size"]),
            symmetric=bool(raw["symmetric"]),
            activation=str(raw["activation"]),
            scale_dtype=str(raw["scale_dtype"]),
            kv_cache_dtype=str(raw["kv_cache_dtype"]),
            act_order=bool(raw["act_order"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError(f"quant spec is incomplete or malformed: {exc!r}") from exc


def _opt_float(raw: dict, key: str) -> float | None:
    value = raw.get(key)
    return None if value is None else float(value)


def _parse_target(text: str | None) -> QuantTarget:
    if not text:
        raise ContractError("QUANT_TARGET is missing")
    raw = _json_object(text, "QUANT_TARGET")
    try:
        knee = _opt_float(raw, "knee")
        if knee is None and raw.get("bar_cap") is not None:
            knee = 1.0 + float(raw["bar_cap"])
        return QuantTarget(
            reference_model=str(raw["reference_model"]),
            reference_loss=float(raw["reference_loss"]),
            reference_sku=str(raw["reference_sku"]),
            knee=knee,
            cap=_opt_float(raw, "cap"),
            penalty_curvature=_opt_float(raw, "penalty_curvature"),
            knee_loss=_opt_float(raw, "knee_loss"),
            cap_loss=_opt_float(raw, "cap_loss"),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError(f"QUANT_TARGET is incomplete or malformed: {exc!r}") from exc


def _load_baseline_stats(path: str | None) -> dict | None:
    if not path:
        return None
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def parse_task(argv: list[str], env: Mapping[str, str],
               cache_root: Path = Path("/cache"),
               checkpoints_root: Path = Path("/app/checkpoints")) -> TaskSpec:
    args, _unknown = _build_parser().parse_known_args(argv)

    track = _TRACKS.get(args.task_type)
    if track is None:
        raise ContractError(f"unsupported task type: {args.task_type!r}")

    dataset_type = _json_object(args.dataset_type, "--dataset-type")
    data_kind = "chat" if ("chat_template" in dataset_type or "chat_column" in dataset_type) else "instruct"

    target = _parse_target(env.get("QUANT_TARGET"))

    calibration = env.get("QUANT_CALIBRATION_PATH")
    if not calibration:
        raise ContractError("QUANT_CALIBRATION_PATH is missing")

    spec: QuantSpec | None = None
    if track == "fixed":
        spec_text = args.quant_spec or env.get("QUANT_SPEC")
        if not spec_text:
            raise ContractError("fixed task without a quant spec (flag or QUANT_SPEC)")
        spec = _parse_spec(spec_text)
    elif target.cap is None:
        raise ContractError("freeform task whose target has no cap")

    return TaskSpec(
        task_id=args.task_id,
        task_type=args.task_type,
        track=track,
        model_dir=cache_root / "models" / args.model.replace("/", "--"),
        train_path=cache_root / "datasets" / f"{args.task_id}_train_data.json",
        calibration_path=Path(calibration),
        output_dir=checkpoints_root / args.task_id / args.expected_repo_name,
        scratch_dir=checkpoints_root / "_scratch" / args.task_id,
        dataset_type=dataset_type,
        data_kind=data_kind,
        hours=args.hours_to_complete,
        spec=spec,
        target=target,
        baseline_stats=_load_baseline_stats(env.get("BASELINE_STATS_PATH")),
    )
