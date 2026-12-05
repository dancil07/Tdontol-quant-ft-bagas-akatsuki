"""Model introspection from config.json and the safetensors headers only (no weights are read)."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from src.core import stio


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class LinearInfo:
    name: str
    layer: int | None
    out_features: int
    in_features: int


@dataclass(frozen=True)
class ModelSpec:
    tensors: tuple[TensorInfo, ...]
    linears: tuple[LinearInfo, ...]
    embed_name: str
    head_name: str | None
    tied_head: bool
    n_layers: int
    vocab: int
    hidden: int
    context_len: int | None
    n_params: int
    bf16_bytes: int
    shards: tuple[Path, ...]
    config: dict


_LAYER_RE = re.compile(r"\.layers\.(\d+)\.")
HEAD_NAME = "lm_head.weight"


def read_modelspec(model_dir: Path) -> ModelSpec:
    """Read config.json and the headers of every top-level *.safetensors file (sorted; a later file wins a
    repeated tensor name, as in the validator's ExpectedTensors.from_safetensors_dir)."""
    model_dir = Path(model_dir)
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise ValueError(f"no config.json in {model_dir}")
    config = json.loads(config_path.read_text())
    shards = tuple(sorted(model_dir.glob("*.safetensors")))
    if not shards:
        raise ValueError(f"no safetensors file in {model_dir}")
    infos: dict[str, TensorInfo] = {}
    for shard in shards:
        for name, h in stio.read_header(shard).items():
            infos[name] = TensorInfo(name, h["dtype"], tuple(h["shape"]))
    embeds = [n for n in infos if "embed_tokens" in n]
    if len(embeds) != 1:
        raise ValueError(f"expected exactly one tensor named like embed_tokens, found {len(embeds)}: {embeds}")
    embed_name = embeds[0]
    if len(infos[embed_name].shape) != 2:
        raise ValueError(f"{embed_name} is not a 2-D matrix")
    vocab, hidden = infos[embed_name].shape

    linears = []
    for t in infos.values():
        if len(t.shape) == 2 and t.name.endswith(".weight") and "embed_tokens" not in t.name and t.name != HEAD_NAME:
            m = _LAYER_RE.search(t.name)
            linears.append(LinearInfo(t.name, int(m.group(1)) if m else None, t.shape[0], t.shape[1]))
    layer_ids = [int(m.group(1)) for n in infos if (m := _LAYER_RE.search(n))]
    tied = config.get("tie_word_embeddings")
    if tied is None:
        tied = HEAD_NAME not in infos
    n_params = sum(math.prod(t.shape) for t in infos.values())
    return ModelSpec(
        tensors=tuple(infos.values()), linears=tuple(linears),
        embed_name=embed_name, head_name=HEAD_NAME if HEAD_NAME in infos else None, tied_head=bool(tied),
        n_layers=max(layer_ids) + 1 if layer_ids else 0, vocab=vocab, hidden=hidden,
        context_len=config.get("max_position_embeddings"),
        n_params=n_params, bf16_bytes=2 * n_params, shards=shards, config=config)


def tensor_files(ms: ModelSpec) -> dict[str, Path]:
    """Tensor name -> the shard file that holds it. Each shard header is read once; a later shard wins a
    repeated name, the same rule read_modelspec uses."""
    files: dict[str, Path] = {}
    for shard in ms.shards:
        for name in stio.read_header(shard):
            files[name] = shard
    return files
