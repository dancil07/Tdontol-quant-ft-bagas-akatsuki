import pytest, torch
from src.core import resources
from src.freeform import route, stats
from tests.test_ff_collect import ready

GIB = 2 ** 30

def test_fisher_rows_follow_the_backward_memory():
    assert resources.activation_bytes_per_token_layer(4096, 11008) == 2 * (16 * 4096 + 6 * 11008)
    assert route.fisher_rows_per_call(23437, 1024, 32, 4096, 11008, 18 * GIB) == 1        # 7B, small vocab, 48 GB card: the logits alone give 5
    assert route.fisher_rows_per_call(23437, 1024, 32, 4096, 11008, None) == 5            # CPU: the old rule
    assert route.fisher_rows_per_call(6022, 1024, 26, 2304, 9216, 37 * GIB) == 1          # 2B, large vocab: the logits limit
    assert route.fisher_rows_per_call(32768, 1024, 16, 2048, 8192, 70 * GIB) == 8         # small model, plenty of memory
    assert route.fisher_rows_per_call(100, 1024, 2, 64, 256, 10) == 1                     # never zero

def test_the_student_is_loaded_after_the_fisher_pass(ready):
    task, ms, prepared, state, first, lines = ready
    fisher = next(i for i, l in enumerate(lines) if "true Fisher" in l)
    student = next(i for i, l in enumerate(lines) if "student copy loaded" in l)
    assert fisher < student

def test_fisher_pass_backs_off_on_out_of_memory(ready, monkeypatch):
    task, ms, prepared, state, first, lines = ready; real = stats.collect_fisher; seen = []
    def flaky(model, ms_, sequences, rows_per_call, generator):
        seen.append((rows_per_call, int(sequences.shape[1])))
        if len(seen) <= 2: raise torch.OutOfMemoryError("fake")
        return real(model, ms_, sequences, rows_per_call, generator)
    monkeypatch.setattr(stats, "collect_fisher", flaky)
    monkeypatch.setattr(route, "fisher_rows_per_call", lambda *a, **k: 2)
    out = []
    st, summary = route.collect(task, ms, prepared, out.append, seq_tokens=64)
    assert seen == [(2, 64), (1, 64), (1, 32)]                                            # rows halved, then the length
    assert sum("fisher pass out of memory, retrying" in l for l in out) == 2 and st.fisher.tokens > 0
    def always(*a, **k): raise torch.OutOfMemoryError("fake")
    monkeypatch.setattr(stats, "collect_fisher", always)
    from src.core import constants
    monkeypatch.setattr(constants, "FISHER_MIN_TOKENS", 64)
    with pytest.raises(torch.OutOfMemoryError):
        route.collect(task, ms, prepared, lambda l: None, seq_tokens=64)
