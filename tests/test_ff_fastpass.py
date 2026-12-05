import pytest, torch
from src.freeform import route, sic
from tests.test_ff_collect import invariant, ready

def test_the_pass_rounds_without_feedback_and_the_first_candidate_is_one_batched_gptq(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready; seen = {"zsic": 0, "round": 0}
    real_z, real_r = sic.zsic, sic.round_only
    def z(*a, **k): seen["zsic"] += 1; return real_z(*a, **k)
    def r(*a, **k): seen["round"] += 1; return real_r(*a, **k)
    monkeypatch.setattr(sic, "zsic", z); monkeypatch.setattr(sic, "round_only", r)
    st, summary = route.collect(task, ms, prepared, lambda l: None, seq_tokens=64)
    buckets = {(sum(int(route._weight(st.teacher, ms, n).shape[0]) for n in g.names), int(g.dead.numel())) for g in st.groups}
    assert seen["zsic"] == len(buckets)                 # one batched GPTQ per shape group, not per layer
    assert seen["round"] >= ms.n_layers + 1             # the embedding and every block in the pass
    invariant(st, ms, summary)
    assert set(summary.coded) == set(first.coded) and summary.linear_rows == first.linear_rows

def test_rounding_without_feedback_uses_the_same_steps(ready):
    task, ms, prepared, state, first, lines = ready
    groups = [g for g in state.groups if g.layer == 0]
    a = route.quantise_groups(state, ms, groups, state.c0, route_alloc(), feedback=False)
    b = route.quantise_groups(state, ms, groups, state.c0, route_alloc())
    for name in a:
        assert torch.equal(a[name].row_scale, b[name].row_scale)                    # same row steps; only the feedback is missing
        assert a[name].levels.shape == b[name].levels.shape

def route_alloc():
    from src.freeform import alloc
    return alloc.DEFAULT

def test_the_pass_builds_no_summary_of_its_own(ready, monkeypatch):
    from src.freeform import measure
    task, ms, prepared, state, first, lines = ready; adds = []
    real = measure.Summary.add
    def counting(self, name, q): adds.append(name); return real(self, name, q)
    monkeypatch.setattr(measure.Summary, "add", counting)
    st, summary = route.collect(task, ms, prepared, lambda l: None, seq_tokens=64)
    aliased = 1 if ms.tied_head and ms.head_name is not None else 0
    assert len(adds) == len(summary.coded) - aliased                      # the one final quantise_model, not the pass as well
    invariant(st, ms, summary)
