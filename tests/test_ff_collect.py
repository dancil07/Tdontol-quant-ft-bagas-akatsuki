# tests/test_ff_collect.py
import numpy as np, pytest, torch
from src.core import prepare as P
from src.core.clock import Clock
from src.core.contract import parse_task
from src.core.modelspec import read_modelspec
from src.freeform import alloc, measure, route
from src.freeform.codec import container
from tests.test_data import INSTRUCT
from tests.test_prepare import instruct_rows, make_task

@pytest.fixture(scope="module")
def ready(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ff"); argv, env, ckpt = make_task(tmp, INSTRUCT, instruct_rows)
    task = parse_task(argv, env, tmp / "cache", ckpt); ms = read_modelspec(task.model_dir)
    prepared = P.prepare(task, ms, Clock(task.hours), lambda line: None); lines = []
    state, first = route.collect(task, ms, prepared, lines.append, seq_tokens=64)
    return task, ms, prepared, state, first, lines

def invariant(state, ms, summary):
    for name, c in summary.coded.items():
        assert np.array_equal(measure.student_bits(state.student, ms, name),
                              container.reconstruct_bits(c.levels, c.row_scale, c.col_scale)), name

def test_collect_builds_the_factors_and_a_first_candidate(ready):
    task, ms, prepared, state, first, lines = ready
    names = [n for g in state.groups for n in g.names]
    assert sorted(names) == sorted(l.name for l in ms.linears) and len(state.groups) == 4 * ms.n_layers
    assert all(torch.isfinite(g.u).all() and g.u.shape == (g.dead.numel(), g.dead.numel()) for g in state.groups)
    assert set(first.coded) == set(names) | {ms.embed_name} and first.linear_rows == sum(l.out_features for l in ms.linears)
    invariant(state, ms, first)
    assert sum("qc.sequential: layer" in l for l in lines) == ms.n_layers
    assert any("hessians collected in" in l for l in lines) and any("true Fisher (sampled labels, per token) over" in l for l in lines)
    assert any("column steps: (diag H / mean)^-COL_POWER" in l for l in lines) and any("steps at most 0.7 of their RMS" in l for l in lines)
    assert state.c0 > 0 and state.lossless_bytes > 0 and state.student is not state.teacher

def free_c(state, ms):
    c = state.c0
    for _ in range(12):                                                  # random model: c0 can sit entirely at the ceiling
        s = route.quantise_model(state, ms, c, alloc.DEFAULT)
        if s.ceiling_rows <= 0.05 * s.linear_rows: return c
        c /= 10
    raise AssertionError("no c found below the ceiling")

def test_requantising_keeps_the_invariant_and_follows_c(ready):
    task, ms, prepared, state, first, lines = ready; c = free_c(state, ms)
    a = route.quantise_model(state, ms, c, alloc.DEFAULT); invariant(state, ms, a)
    b = route.quantise_model(state, ms, 3 * c, alloc.DEFAULT); invariant(state, ms, b)
    assert b.estimate(state.lossless_bytes)[0] < a.estimate(state.lossless_bytes)[0]
    qkv = sorted(n for n in a.coded if ".layers.0.self_attn." in n and n.split(".")[-2] in ("q_proj", "k_proj", "v_proj"))
    assert len(qkv) == 3 and all(np.array_equal(a.coded[n].col_scale, a.coded[qkv[0]].col_scale) for n in qkv)
    other = route.quantise_model(state, ms, c, alloc.Allocation(0.35, 0.03))
    down = next(n for n in a.coded if n.endswith("down_proj.weight"))
    assert not np.array_equal(other.coded[down].col_scale, a.coded[down].col_scale)

def test_too_few_sequences_skip_the_stage(ready):
    task, ms, prepared, state, first, lines = ready
    with pytest.raises(route.StageSkipped):
        route.collect(task, ms, prepared, lambda line: None, seq_tokens=10 ** 6)
