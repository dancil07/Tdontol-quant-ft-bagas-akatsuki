"""C5 liger window and C6 8-bit AdamW (src/core/kernels.py). The model tests need CUDA and the optional packages (the
A40 pod has both); the failure-path tests need neither."""
import copy
import sys
import types

import pytest
import torch

from src.core import ablate, blocks as B, kernels

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs CUDA")

# The six model types of the tournament list; head_dim is pinned where the default is large.
TYPES = {"llama": {}, "qwen2": {}, "mistral": {}, "qwen3": {"head_dim": 16}, "gemma2": {"head_dim": 16}, "granite": {}}
LOCAL_ATTRS = ("extra_repr", "_get_name", "offset", "casting_mode", "in_place", "row_mode")


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.delenv("QT_ABLATE", raising=False)
    ablate.reset()
    kernels.reset()
    yield
    ablate.reset()
    kernels.reset()


def tiny(model_type: str):
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.for_model(model_type, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                               num_key_value_heads=2, vocab_size=300, max_position_embeddings=256, **TYPES[model_type])
    torch.manual_seed(0)
    return AutoModelForCausalLM.from_config(cfg).to("cuda", torch.bfloat16).eval()


def ids_of():
    return torch.from_numpy(__import__("numpy").random.default_rng(0).integers(5, 290, (4, 32))).to("cuda")


def items_of(model, ids):
    layers = list(model.model.layers)
    calls = B.record_calls(model, layers, ids[:1])
    with torch.no_grad():
        hidden = B.first_hidden(model, layers, ids)[:2]
    return [(layers[i], hidden, calls.kwargs[i]) for i in (0, len(layers) // 2)]


def logits(model, ids):
    with torch.no_grad():
        return model(ids).logits.clone()


def clean_of_liger(model):
    """The structural check: no liger leftovers in any module of the model."""
    for name, sub in model.named_modules():
        assert not isinstance(sub.__dict__.get("forward"), types.MethodType), f"{name}: bound forward left"
        assert not any(k in sub.__dict__ for k in LOCAL_ATTRS), f"{name}: {[k for k in LOCAL_ATTRS if k in sub.__dict__]}"
    mod = sys.modules[type(model).__module__]
    assert not any("liger" in getattr(v, "__module__", "") for v in mod.__dict__.values() if callable(v))
    assert not any("liger" in getattr(type(sub).forward, "__module__", "") for sub in model.modules())


def supported(model_type: str) -> bool:
    from liger_kernel.transformers import monkey_patch as mp
    return model_type in mp.MODEL_TYPE_TO_APPLY_LIGER_FN


# ---- (a) install then restore: the logits are the same bits

@needs_cuda
@pytest.mark.parametrize("model_type", list(TYPES))
def test_install_then_restore_gives_back_the_same_logits(model_type):
    model, ids = tiny(model_type), ids_of()
    before = logits(model, ids)
    snap = kernels.snapshot(model)
    kernels.install(model)
    print(f"{model_type}: liger registered={supported(model_type)} changed={kernels.changed(model, snap)}")
    assert kernels.changed(model, snap) == supported(model_type)
    kernels.restore(model, snap)
    assert not kernels.changed(model, snap)
    assert torch.equal(logits(model, ids), before)
    clean_of_liger(model)


# ---- (b) forward and backward with liger

@needs_cuda
@pytest.mark.parametrize("model_type", list(TYPES))
def test_forward_and_backward_with_liger_are_finite_and_close(model_type):
    model, ids = tiny(model_type), ids_of()
    items = items_of(model, ids)
    before = logits(model, ids)
    ok, why = kernels.probe_liger(model, items, amp=True)
    print(f"{model_type}: probe {ok}: {why}")
    assert torch.equal(logits(model, ids), before)                 # the probe leaves nothing behind
    if not supported(model_type):
        assert not ok and "no kernels for model type" in why
        return
    assert ok, why
    with kernels.liger_window([model], True):
        out = model(ids).logits.float()
        assert torch.isfinite(out).all()
        rel = float((out.detach() - before.float()).pow(2).mean() / before.float().pow(2).mean())
        out.pow(2).mean().backward()
    print(f"{model_type}: whole-model relative mse under liger {rel:.2e}")
    assert rel < 1e-2
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads if g is not None) and sum(g is not None for g in grads) > 0


@needs_cuda
def test_the_probe_blocks_with_a_gradient_for_every_parameter_run_on_the_second_probe_block_too():
    model, ids = tiny("llama"), ids_of()
    items = items_of(model, ids)
    assert len(items) == 2 and items[0][0] is not items[1][0]
    ok, why = kernels.probe_liger(model, items, amp=False)
    assert ok, why


# ---- (c) a deep copy made inside the window and put into the model

@needs_cuda
@pytest.mark.parametrize("model_type", list(TYPES))
def test_a_layer_copied_inside_the_window_is_clean_after_it(model_type):
    model, ids = tiny(model_type), ids_of()
    before = logits(model, ids)
    lines = []
    mod = sys.modules[type(model).__module__]
    globals_before = dict(mod.__dict__)
    with kernels.liger_window([model], True, lines.append):
        model.model.layers[1] = copy.deepcopy(model.model.layers[1])
    clean_of_liger(model)
    assert dict(mod.__dict__) == globals_before and all(mod.__dict__[k] is v for k, v in globals_before.items())
    assert torch.equal(logits(model, ids), before)
    if supported(model_type):
        assert any("liger residue scrubbed:" in l and l.endswith(" modules") for l in lines), lines
        n = int(next(l for l in lines if "residue scrubbed" in l).split(": ")[-1].split()[0])
        assert n >= 1
    else:
        assert lines == []


@needs_cuda
def test_a_window_without_a_copy_finds_no_residue_and_logs_nothing():
    model, ids = tiny("llama"), ids_of()
    lines = []
    with kernels.liger_window([model], True, lines.append):
        pass
    assert lines == []
    clean_of_liger(model)


@needs_cuda
def test_two_models_in_one_window_both_come_back():
    a, b, ids = tiny("llama"), tiny("llama"), ids_of()
    la, lb = logits(a, ids), logits(b, ids)
    with kernels.liger_window([a, b], True):
        pass
    assert torch.equal(logits(a, ids), la) and torch.equal(logits(b, ids), lb)
    clean_of_liger(a)
    clean_of_liger(b)


def test_a_residue_that_cannot_be_removed_is_loud():
    from transformers import AutoConfig, AutoModelForCausalLM
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model("llama", hidden_size=32, intermediate_size=64,
                                                                  num_hidden_layers=1, num_attention_heads=2, vocab_size=50))
    snap = kernels.snapshot(model)
    mod = sys.modules[type(model).__module__]
    mod.__dict__["_liger_marker"] = lambda: None
    try:
        with pytest.raises(RuntimeError, match="still differs"):
            kernels.scrub(model, snap)
    finally:
        del mod.__dict__["_liger_marker"]


# ---- (d) an exception inside the window

@needs_cuda
def test_an_exception_inside_the_window_leaves_the_model_restored():
    model, ids = tiny("llama"), ids_of()
    before = logits(model, ids)
    with pytest.raises(RuntimeError, match="boom"):
        with kernels.liger_window([model], True):
            raise RuntimeError("boom")
    assert torch.equal(logits(model, ids), before)
    clean_of_liger(model)


@needs_cuda
def test_an_installer_that_fails_halfway_still_restores(monkeypatch):
    model, ids = tiny("llama"), ids_of()
    before = logits(model, ids)
    from liger_kernel.transformers import monkey_patch as mp
    real = mp._apply_liger_kernel_to_instance

    def partial(**kw):
        real(**kw)
        raise RuntimeError("installer died after patching")
    monkeypatch.setattr(mp, "_apply_liger_kernel_to_instance", partial)
    with pytest.raises(RuntimeError, match="installer died"):
        with kernels.liger_window([model], True):
            pass
    assert torch.equal(logits(model, ids), before)
    clean_of_liger(model)


def test_a_window_that_is_not_on_touches_nothing():
    with kernels.liger_window([object()], False) as active:     # no snapshot is taken of a non-model
        assert active is False


# ---- (e) the failure paths: off with a reason, never an error

def block_packages(monkeypatch, prefix):
    for name in [n for n in sys.modules if n == prefix or n.startswith(prefix + ".")]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, prefix, None)


@needs_cuda
def test_the_package_missing_is_off_with_a_reason(monkeypatch):
    model, ids = tiny("llama"), ids_of()
    items = items_of(model, ids)
    block_packages(monkeypatch, "liger_kernel")
    lines = []
    assert kernels.liger_usable(model, items, True, lines.append) is False
    assert len(lines) == 1 and lines[0].startswith("qc.speed: liger off: liger-kernel not usable: ") 
    assert "Error" in lines[0]
    assert kernels.liger_usable(model, items, True, lines.append) is False and len(lines) == 1    # the verdict is cached: one line per run


@needs_cuda
def test_a_probe_that_raises_is_off_with_a_reason_and_the_model_is_restored(monkeypatch):
    model, ids = tiny("llama"), ids_of()
    items = items_of(model, ids)
    before = logits(model, ids)
    from liger_kernel.transformers import monkey_patch as mp

    def broken(**kw):
        raise RuntimeError("Failed to find C compiler")
    monkeypatch.setattr(mp, "_apply_liger_kernel_to_instance", broken)
    lines = []
    assert kernels.liger_usable(model, items, True, lines.append) is False
    assert len(lines) == 1 and lines[0].startswith("qc.speed: liger off: probe raised RuntimeError: Failed to find C compiler")
    assert torch.equal(logits(model, ids), before)


@needs_cuda
def test_a_probe_with_a_non_finite_output_is_off(monkeypatch):
    model, ids = tiny("llama"), ids_of()
    items = items_of(model, ids)
    from liger_kernel.transformers import monkey_patch as mp
    real = mp._apply_liger_kernel_to_instance

    def poisoned(**kw):
        real(**kw)
        for sub in kw["model"].modules():
            if type(sub).__name__.endswith("RMSNorm"):
                sub.weight.data.fill_(float("nan"))
    monkeypatch.setattr(mp, "_apply_liger_kernel_to_instance", poisoned)
    ok, why = kernels.probe_liger(model, items, amp=True)
    assert not ok and ("non-finite" in why or "relative mse" in why), why


@needs_cuda
def test_a_probe_with_a_large_difference_is_off(monkeypatch):
    model, ids = tiny("llama"), ids_of()
    items = items_of(model, ids)
    monkeypatch.setattr(kernels.constants, "BLOCK_AMP_MAX_REL_MSE", 0.0)
    ok, why = kernels.probe_liger(model, items, amp=True)
    assert not ok and "relative mse" in why, why


@needs_cuda
def test_the_ablation_switch_turns_liger_off_without_a_probe(monkeypatch):
    model, ids = tiny("llama"), ids_of()
    items = items_of(model, ids)
    monkeypatch.setenv("QT_ABLATE", "liger")
    ablate.reset()
    lines = []
    assert kernels.liger_usable(model, items, True, lines.append) is False
    assert lines == ["qc.speed: liger off: ablation"]


@needs_cuda
def test_on_is_logged_once_and_the_verdict_is_kept():
    model, ids = tiny("llama"), ids_of()
    items = items_of(model, ids)
    lines = []
    assert kernels.liger_usable(model, items, True, lines.append) is True
    assert kernels.liger_usable(model, items, True, lines.append) is True
    assert len(lines) == 1 and lines[0].startswith("qc.speed: liger on: forward and backward finite on 2 blocks")
    assert "probe " in lines[0] and lines[0].endswith("s")


def test_liger_is_off_on_a_cpu_tensor():
    lines = []
    blk = torch.nn.Linear(2, 2)
    assert kernels.liger_usable(blk, [(blk, torch.zeros(1, 2), {})], True, lines.append) is False
    assert lines == ["qc.speed: liger off: not a CUDA device"]


@needs_cuda
def test_an_unsupported_model_type_is_off_not_an_error():
    from transformers import AutoConfig, AutoModelForCausalLM
    from liger_kernel.transformers import monkey_patch as mp
    unknown = [t for t in ("opt", "gpt2", "bloom", "gpt_neox") if t not in mp.MODEL_TYPE_TO_APPLY_LIGER_FN]
    if not unknown:
        pytest.skip("every candidate type is registered")
    cfg = AutoConfig.for_model(unknown[0], vocab_size=100)
    model = AutoModelForCausalLM.from_config(cfg).to("cuda", torch.bfloat16).eval()
    snap = kernels.snapshot(model)
    kernels.install(model)
    assert not kernels.changed(model, snap)


# ---- (f) AdamW8bit

@needs_cuda
@pytest.mark.parametrize("n", [100, 4095, 4096, 100000])
def test_adamw8bit_builds_and_steps_finite_for_small_and_large_parameters(n):
    p = torch.nn.Parameter(torch.randn(n, device="cuda"))
    start = p.detach().clone()
    opt, why = kernels.adamw8bit([p], 1e-2)
    assert opt is not None and why == "" and type(opt).__name__ == "AdamW8bit"
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.05 + 0.95 * 0.5 * (1.0 + __import__("math").cos(i / 5)))
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        (p ** 2).sum().backward()
        opt.step()
        sched.step()
        assert torch.isfinite(p).all()
    assert not torch.equal(p.detach(), start)
    assert p.detach().abs().mean() < start.abs().mean()          # it descends on a bowl


@needs_cuda
def test_adamw8bit_runs_on_mixed_sizes_in_one_optimizer():
    ps = [torch.nn.Parameter(torch.randn(k, device="cuda")) for k in (10, 9000, 200000)]
    opt, why = kernels.adamw8bit(ps, 1e-3)
    assert opt is not None, why
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        sum((p ** 2).sum() for p in ps).backward()
        opt.step()
    assert all(torch.isfinite(p).all() for p in ps)


@needs_cuda
def test_adamw8bit_package_missing_is_off_with_a_reason(monkeypatch):
    block_packages(monkeypatch, "bitsandbytes")
    p = torch.nn.Parameter(torch.zeros(10, device="cuda"))
    opt, why = kernels.adamw8bit([p], 1e-3)
    assert opt is None and "Error" in why, why
    lines = []
    assert kernels.log_adamw8bit(torch.device("cuda"), lines.append) is False
    assert len(lines) == 1 and lines[0].startswith("qc.speed: adamw8bit off: ") and "Error" in lines[0]


def test_adamw8bit_is_off_on_the_cpu():
    opt, why = kernels.adamw8bit([torch.nn.Parameter(torch.zeros(10))], 1e-3)
    assert opt is None and why == "not a CUDA device"
    lines = []
    assert kernels.log_adamw8bit(torch.device("cpu"), lines.append) is False
    assert lines == ["qc.speed: adamw8bit off: not a CUDA device"]


def test_adamw8bit_ablation_is_off(monkeypatch):
    monkeypatch.setenv("QT_ABLATE", "adamw8bit")
    ablate.reset()
    opt, why = kernels.adamw8bit([torch.nn.Parameter(torch.zeros(10))], 1e-3)
    assert opt is None and why == "ablation"
    lines = []
    assert kernels.log_adamw8bit(torch.device("cpu"), lines.append) is False
    assert lines == ["qc.speed: adamw8bit off: ablation"]


@needs_cuda
def test_adamw8bit_on_is_logged():
    lines = []
    assert kernels.log_adamw8bit(torch.device("cuda"), lines.append) is True
    assert lines == ["qc.speed: adamw8bit on: bitsandbytes AdamW8bit built and stepped on CUDA"]
