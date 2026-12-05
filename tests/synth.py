"""Synthetic model directories for tests. numpy and src.core.stio only (no torch)."""

import json
from pathlib import Path

import numpy as np

from src.core import stio


def _stored(values: np.ndarray, dtype: str) -> tuple[str, np.ndarray]:
    """Convert float32 values to the stored dtype's array (BF16 and F16 as uint16 bit patterns)."""
    if dtype == "BF16":
        return "BF16", stio.to_bf16_bits(values, "F32")
    if dtype == "F16":
        return "F16", values.astype(np.float16).view(np.uint16)
    if dtype == "F32":
        return "F32", values.astype(np.float32)
    raise ValueError(f"unsupported dtype {dtype!r}")


def make_model_dir(root: Path, *, tied: bool, store_head: bool, bias: bool = False, qk_norm: bool = False,
                   dtype: str = "BF16", shards: int = 1, hidden: int = 128, inter: int = 256, layers: int = 2,
                   vocab: int = 300, seed: int = 0) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    heads, kv_heads = 4, 2
    head_dim = hidden // heads
    q_out, kv_out = heads * head_dim, kv_heads * head_dim

    def normal(*shape):  # real values, std 0.02
        return (rng.standard_normal(shape) * 0.02).astype(np.float32)

    def norm(n):  # 1 plus small noise
        return (1.0 + rng.standard_normal((n,)) * 0.02).astype(np.float32)

    raw: list[tuple[str, np.ndarray]] = []
    embed = normal(vocab, hidden)
    raw.append(("model.embed_tokens.weight", embed))
    for i in range(layers):
        p = f"model.layers.{i}"
        raw += [(f"{p}.self_attn.q_proj.weight", normal(q_out, hidden)),
                (f"{p}.self_attn.k_proj.weight", normal(kv_out, hidden)),
                (f"{p}.self_attn.v_proj.weight", normal(kv_out, hidden)),
                (f"{p}.self_attn.o_proj.weight", normal(hidden, q_out)),
                (f"{p}.mlp.gate_proj.weight", normal(inter, hidden)),
                (f"{p}.mlp.up_proj.weight", normal(inter, hidden)),
                (f"{p}.mlp.down_proj.weight", normal(hidden, inter)),
                (f"{p}.input_layernorm.weight", norm(hidden)),
                (f"{p}.post_attention_layernorm.weight", norm(hidden))]
        if bias:
            raw += [(f"{p}.self_attn.q_proj.bias", normal(q_out)),
                    (f"{p}.self_attn.k_proj.bias", normal(kv_out)),
                    (f"{p}.self_attn.v_proj.bias", normal(kv_out))]
        if qk_norm:
            raw += [(f"{p}.self_attn.q_norm.weight", norm(head_dim)),
                    (f"{p}.self_attn.k_norm.weight", norm(head_dim))]
    raw.append(("model.norm.weight", norm(hidden)))
    if store_head:
        raw.append(("lm_head.weight", embed.copy() if tied else normal(vocab, hidden)))

    entries = []
    for name, values in raw:
        d, arr = _stored(values, dtype)
        entries.append((name, d, tuple(values.shape), arr))

    config = {"model_type": "llama", "hidden_size": hidden, "intermediate_size": inter,
              "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv_heads,
              "vocab_size": vocab, "tie_word_embeddings": tied, "max_position_embeddings": 2048}
    (root / "config.json").write_text(json.dumps(config, indent=2))

    if shards == 1:
        stio.write_safetensors(root / "model.safetensors", entries)
    else:
        groups = [entries[k::shards] for k in range(shards)]
        weight_map = {}
        for k, group in enumerate(groups, start=1):
            fname = f"model-{k:05d}-of-{shards:05d}.safetensors"
            stio.write_safetensors(root / fname, group)
            weight_map.update({e[0]: fname for e in group})
        (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return root


def laplace_levels(rng, rows, cols, base=0.8, row_sigma=1.0, col_sigma=0.3, zero_rows=0, outliers=0) -> np.ndarray:
    """int32 [rows, cols]: rint(Laplace(0, 1) * base * r_i * c_j) with r = exp(N(0, row_sigma)), c = exp(N(0, col_sigma)).

    The first `zero_rows` rows are zero; `outliers` distinct random positions outside them are set to +5000 or -5000.
    """
    r = np.exp(rng.normal(0, row_sigma, rows))
    c = np.exp(rng.normal(0, col_sigma, cols))
    k = np.rint(rng.laplace(0, 1, (rows, cols)) * base * r[:, None] * c[None, :]).astype(np.int32)
    k[:zero_rows] = 0
    if outliers:
        free = (rows - zero_rows) * cols
        pos = rng.choice(free, size=outliers, replace=False) + zero_rows * cols
        k.reshape(-1)[pos] = np.where(rng.random(outliers) < 0.5, -5000, 5000).astype(np.int32)
    return k
