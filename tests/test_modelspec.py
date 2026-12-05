# tests/test_modelspec.py
from src.core.modelspec import read_modelspec
from tests.synth import make_model_dir

def test_plain_untied(tmp_path):
    ms = read_modelspec(make_model_dir(tmp_path, tied=False, store_head=True))
    assert ms.n_layers == 2 and len(ms.linears) == 14 and ms.vocab == 300 and ms.hidden == 128
    assert not ms.tied_head and ms.head_name == "lm_head.weight" and ms.embed_name == "model.embed_tokens.weight"
    assert ms.bf16_bytes == 2 * ms.n_params
    assert {l.name.rsplit(".", 2)[-2] for l in ms.linears} == {
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}

def test_tied_without_head(tmp_path):
    ms = read_modelspec(make_model_dir(tmp_path, tied=True, store_head=False))
    assert ms.tied_head and ms.head_name is None

def test_modelspec_tied_with_stored_head(tmp_path):
    ms = read_modelspec(make_model_dir(tmp_path, tied=True, store_head=True))
    assert ms.tied_head and ms.head_name == "lm_head.weight"
    assert "lm_head.weight" in {t.name for t in ms.tensors}
    assert "lm_head.weight" not in {l.name for l in ms.linears}

def test_bias_and_qk_norm_are_not_linears(tmp_path):
    ms = read_modelspec(make_model_dir(tmp_path, tied=True, store_head=False, bias=True, qk_norm=True))
    assert len(ms.linears) == 14
    names = {t.name for t in ms.tensors}
    assert "model.layers.0.self_attn.q_proj.bias" in names and "model.layers.0.self_attn.q_norm.weight" in names

def test_tie_inferred_when_config_key_absent(tmp_path):
    d = make_model_dir(tmp_path, tied=True, store_head=False)
    import json; cfg = json.loads((d / "config.json").read_text()); cfg.pop("tie_word_embeddings")
    (d / "config.json").write_text(json.dumps(cfg))
    assert read_modelspec(d).tied_head

def test_multi_shard_with_index(tmp_path):
    ms = read_modelspec(make_model_dir(tmp_path, tied=False, store_head=True, shards=2))
    assert len(ms.shards) == 2 and len(ms.linears) == 14

def test_tensor_files_maps_each_name_and_later_shard_wins(tmp_path):
    from src.core.modelspec import tensor_files
    ms = read_modelspec(make_model_dir(tmp_path, tied=False, store_head=True, shards=2))
    files = tensor_files(ms)
    assert set(files) == {t.name for t in ms.tensors} and set(files.values()) == set(ms.shards)
    # a name repeated in the later shard resolves to the later shard
    import numpy as np
    from src.core import stio
    first, second = ms.shards
    name = next(iter(stio.read_header(first)))
    stio.write_safetensors(second, [(n, h["dtype"], tuple(h["shape"]), stio.open_tensor(second, n).copy())
                                    for n, h in stio.read_header(second).items()]
                           + [(name, "F32", (1,), np.zeros(1, dtype=np.float32))])
    assert tensor_files(read_modelspec(tmp_path))[name] == second
