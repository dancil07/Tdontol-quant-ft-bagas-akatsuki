import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.core import constants
from src.freeform import embed, measure, sic

TEXT = ["<s>", "hello", "world", "привет", "мир", "你好", "12", " ", None, "day"]
SPECIAL = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
SEEN = np.array([1, 1, 1, 0, 0, 0, 1, 1, 0, 0], dtype=bool)
CAL = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=bool)
FOREIGN = [3, 4, 5]


def tied_policy():
    return embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL, tied=True, new_type_rate=0.01, calibration_protects=False)


def closed_policy():
    return embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL, tied=False, new_type_rate=0.0003, calibration_protects=False)


# (a) foreign_caps

def test_foreign_caps_run_from_the_ceiling_to_the_held_cap():
    caps = embed.foreign_caps()
    assert len(caps) == 5 and caps[0] == constants.ROW_STEP_KMAX and caps[-1] == pytest.approx(constants.EMBED_HELD_CAP)
    assert all(a > b for a, b in zip(caps, caps[1:]))
    assert caps == pytest.approx([3.0, 2.0851, 1.4491, 1.0072, 0.7], abs=1e-3)
    assert constants.EMBED_FOREIGN_CAP_STEPS == 4


def test_foreign_caps_follow_monkeypatched_constants(monkeypatch):
    monkeypatch.setattr(constants, "EMBED_FOREIGN_CAP_STEPS", 2)
    monkeypatch.setattr(constants, "EMBED_HELD_CAP", 1.0)
    monkeypatch.setattr(constants, "ROW_STEP_KMAX", 4.0)
    assert embed.foreign_caps() == pytest.approx([4.0, 2.0, 1.0])


# (b) the mask of the policy

def test_the_foreign_mask_is_exactly_the_rows_with_a_forced_step():
    p = tied_policy()
    assert p.foreign.dtype == bool and p.foreign.shape == (10,)
    assert np.array_equal(np.flatnonzero(p.foreign), FOREIGN)
    assert np.array_equal(p.foreign, ~np.isnan(p.force))
    protected = embed.embedding_policy(TEXT, SPECIAL, SEEN, CAL, tied=True, new_type_rate=0.01)
    assert np.array_equal(protected.foreign, ~np.isnan(protected.force)) and not protected.foreign[4]


def test_an_untied_policy_has_no_foreign_row():
    p = closed_policy()
    assert not p.foreign.any()


def test_a_policy_built_without_the_mask_still_works():
    p = embed.RowPolicy(cap=np.full(3, np.inf, np.float32), force=np.full(3, np.nan, np.float32),
                        zero=np.zeros(3, bool), counts={})
    assert p.foreign is None
    q = embed.with_foreign_cap(p, 1.4)
    assert np.isinf(q.cap).all() and q is not p


# (c) with_foreign_cap

def test_with_foreign_cap_lands_on_the_foreign_rows_only():
    p = tied_policy()
    cap, force, zero = p.cap.copy(), p.force.copy(), p.zero.copy()
    q = embed.with_foreign_cap(p, 1.4)
    assert q is not p and np.isnan(q.force).all() and (q.cap[FOREIGN] == np.float32(1.4)).all()
    other = ~p.foreign
    assert np.array_equal(q.cap[other], p.cap[other]) and np.array_equal(q.zero, p.zero)
    assert np.array_equal(q.foreign, p.foreign) and q.counts == p.counts
    assert np.array_equal(p.cap, cap) and np.array_equal(p.force, force, equal_nan=True) and np.array_equal(p.zero, zero)
    assert (p.force[FOREIGN] == constants.EMBED_FOREIGN_STEP).all()


def test_apply_policy_gives_min_of_step_and_cap_on_the_foreign_rows():
    w = torch.arange(1, 11).float()[:, None].repeat(1, 4) * 0.1           # row i has RMS 0.1 x (i + 1)
    q = embed.with_foreign_cap(tied_policy(), 1.4)
    rms = 0.1 * torch.tensor([4.0, 5.0, 6.0])
    t = embed.apply_policy(torch.full((10,), 3.0), w, q)
    assert torch.allclose(t[FOREIGN], 1.4 * rms)
    t = embed.apply_policy(torch.full((10,), 0.5), w, q)
    assert torch.allclose(t[FOREIGN], torch.full((3,), 0.5))
    forced = embed.apply_policy(torch.full((10,), 0.5), w, tied_policy())
    assert torch.allclose(forced[FOREIGN], constants.EMBED_FOREIGN_STEP * rms)


# (d) to (h) the choice, with the measurement replaced by a table

def cand(b, priced):
    return SimpleNamespace(bytes=b, priced=priced, ratio=SimpleNamespace(r=priced - 0.01))


def table_of(priceds, first_bytes=700e6, more=1.007):
    return [(first_bytes * more ** k, p) for k, p in enumerate(priceds)]


def run_choice(table, enough=lambda reads: True, policy="tied"):
    from src.freeform import route
    pol = tied_policy() if policy == "tied" else policy
    st = SimpleNamespace(policy=pol)
    base = st.policy
    reads, installed, logs = [], [], []

    def measure_policy(p):
        k = len(reads) + 1
        reads.append(p)
        assert (p.cap[p.foreign] == np.float32(embed.foreign_caps()[k - 1])).all() and np.isnan(p.force).all()
        assert st.policy is base                       # the reading leaves the state as it found it
        return cand(*table[k])

    chosen = route.choose_foreign_cap(st, cand(*table[0]), measure_policy, installed.append,
                                      lambda: enough(reads), logs.append)
    return st, base, chosen, reads, installed, logs


def test_harm_falling_along_the_whole_ladder_reads_every_cap_and_chooses_the_lowest_merit():
    table = table_of([1.09, 1.05, 1.02, 1.012, 1.010, 1.0095])
    st, base, chosen, reads, installed, logs = run_choice(table)
    merits = [b * math.exp(constants.SEARCH_DEFAULT_SLOPE * p) for b, p in table]
    best = min(range(6), key=lambda i: merits[i])
    assert best == 4                                                        # the fifth cap costs more than it gains
    assert chosen is True and len(reads) == 5
    assert st.policy is reads[best - 1] and st.policy is not base
    assert installed == [st.policy]                                         # the student held the last read
    assert (st.policy.cap[st.policy.foreign] == np.float32(embed.foreign_caps()[3])).all()
    assert logs[0].startswith("qc.freeform: foreign embedding rows: step 6 of their RMS: r 1.08000 priced 1.09000 bytes 700.0MB")
    assert sum("at most" in l and "of their RMS: r " in l and "equivalent" in l for l in logs) == 5
    assert logs[4].startswith("qc.freeform: foreign embedding rows: at most 1.00717 of their RMS: r ")
    assert logs[-1] == "qc.freeform: foreign embedding rows: at most 1.00717 of their RMS chosen of 6 read"


def test_harm_falling_to_the_end_chooses_the_last_cap_without_a_second_install():
    table = table_of([1.09, 1.06, 1.03, 1.0, 0.97, 0.94])
    st, base, chosen, reads, installed, logs = run_choice(table)
    assert chosen is True and len(reads) == 5 and st.policy is reads[-1] and installed == []
    assert logs[-1].endswith("at most 0.7 of their RMS chosen of 6 read")


def test_no_harm_keeps_the_forced_step_after_one_cap():
    table = [(700e6, 1.010), (705e6, 1.010)]
    st, base, chosen, reads, installed, logs = run_choice(table)
    assert chosen is False and len(reads) == 1
    assert st.policy is base and installed == [base]
    assert logs[-1] == "qc.freeform: foreign embedding rows: step 6 kept of 2 read"
    assert sum("equivalent" in l for l in logs) == 2


def test_reading_stops_when_the_merit_stops_improving_in_the_middle():
    table = table_of([1.09, 1.05, 1.0495, 1.0, 0.9, 0.8])
    st, base, chosen, reads, installed, logs = run_choice(table)
    assert chosen is True and len(reads) == 2                                # the third cap's reading is not worth it
    assert st.policy is reads[0] and (st.policy.cap[st.policy.foreign] == np.float32(3.0)).all()
    assert installed == [reads[0]]                                           # it was not the last read: put back
    assert logs[-1].endswith("at most 3 of their RMS chosen of 3 read")


def test_a_tie_keeps_the_coarser_policy():
    table = [(700e6, 1.0), (700e6, 1.0)]
    st, base, chosen, reads, installed, logs = run_choice(table)
    assert chosen is False and st.policy is base


def test_reading_stops_when_the_time_runs_out():
    table = table_of([1.09, 1.05, 1.02, 1.012, 1.010, 1.0095])
    st, base, chosen, reads, installed, logs = run_choice(table, enough=lambda reads: len(reads) < 2)
    assert len(reads) == 2 and chosen is True and st.policy is reads[1] and installed == []


def test_no_time_at_the_start_reads_nothing():
    from src.freeform import route
    st = SimpleNamespace(policy=tied_policy())
    base = st.policy
    logs = []
    out = route.choose_foreign_cap(st, cand(700e6, 1.09), lambda p: pytest.fail("measured"),
                                   lambda p: pytest.fail("installed"), lambda: False, logs.append)
    assert out is False and st.policy is base
    assert len(logs) == 2 and logs[0].startswith("qc.freeform: foreign embedding rows: step 6 of their RMS: r ")
    assert logs[1] == "qc.freeform: foreign embedding rows: step 6 kept (not enough time to read another)"


def test_without_foreign_rows_nothing_is_measured_or_logged():
    from src.freeform import route
    for pol in (closed_policy(), embed.RowPolicy(cap=np.full(3, np.inf, np.float32), force=np.full(3, np.nan, np.float32),
                                                zero=np.zeros(3, bool), counts={})):
        st = SimpleNamespace(policy=pol)
        logs = []
        out = route.choose_foreign_cap(st, cand(700e6, 1.09), lambda p: pytest.fail("measured"),
                                       lambda p: pytest.fail("installed"), lambda: pytest.fail("clock"), logs.append)
        assert out is False and st.policy is pol and logs == []


# (i) Summary.with_tensor

def quantise(shape, seed, step=0.004):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(shape, generator=g) * 0.02
    return sic.round_only(w, torch.full((shape[0],), step), torch.ones(shape[1]))


def test_with_tensor_replaces_one_tensor_and_its_aliases_and_leaves_the_summary_alone():
    a, b, b2 = quantise((16, 32), 1), quantise((24, 32), 2), quantise((24, 32), 3, step=0.01)
    s = measure.Summary()
    s.add("a", a)
    s.add("emb", b)
    s.alias("head", "emb")
    s.ceiling_rows, s.linear_rows = 3, 40
    old_emb = s.coded["emb"]
    before = {k: v.copy() for k, v in s._shape_hist.items()}
    t = s.with_tensor("emb", b2, aliases=("head",))
    assert t is not s and s.coded["emb"] is old_emb and s.coded["head"] is old_emb
    assert all(np.array_equal(before[k], s._shape_hist[k]) for k in before)
    assert t.coded["a"] is s.coded["a"] and t.coded["emb"] is not old_emb and t.coded["head"] is t.coded["emb"]
    assert (t.ceiling_rows, t.linear_rows) == (3, 40)
    fresh = measure.Summary()
    fresh.add("a", a)
    fresh.add("emb", b2)
    fresh.alias("head", "emb")
    assert t._shape_hist.keys() == fresh._shape_hist.keys()
    assert all(np.array_equal(t._shape_hist[k], fresh._shape_hist[k]) for k in fresh._shape_hist)
    assert np.array_equal(t.coded["emb"].levels, b2.levels.numpy())


# (i), (j) the measurer's publish keyword and run_stages on the mini fixtures

def run_mini(tmp_path, monkeypatch, capsys, rows):
    from src import worker
    from src.freeform import route
    from tests.test_data import INSTRUCT
    from tests.test_prepare import make_task
    argv, env, ckpt = make_task(tmp_path, INSTRUCT, rows)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    seen = {}
    real_stages = route.run_stages

    def stages(*a, **k):
        seen["st"] = real_stages(*a, **k)
        return seen["st"]
    monkeypatch.setattr(route, "run_stages", stages)
    assert worker.main(argv + ["--attempt", "1"]) == 0
    return seen, capsys.readouterr().out


def test_mini_task_reads_the_foreign_caps_without_publishing_them(tmp_path, monkeypatch, capsys):
    from src.freeform import route
    from tests.test_prepare import instruct_rows
    calls = {"publish": 0, "unpublished": [], "tags": []}
    real_publish, real_call = measure.publish, route._Measurer.__call__

    def publish(*a, **k):
        calls["publish"] += 1
        return real_publish(*a, **k)

    def call(self, summary, c, alloc, seconds, tag="gptq", publish=True):
        before = (len(self.st.candidates), self.st.best, calls["publish"], self.longest["publish"])
        cand = real_call(self, summary, c, alloc, seconds, tag=tag, publish=publish)
        calls["tags"].append((tag, publish))
        if not publish:
            after = (len(self.st.candidates), self.st.best, calls["publish"], self.longest["publish"])
            calls["unpublished"].append((tag, before == after, cand.bytes, cand.ratio.r))
        return cand

    monkeypatch.setattr(measure, "publish", publish)
    monkeypatch.setattr(route._Measurer, "__call__", call)
    real_policy = embed.embedding_policy

    def with_foreign_rows(*a, **k):                    # the mini vocabulary has none: force the unheld rows
        p = real_policy(*a, **k)
        rows = np.flatnonzero(np.isinf(p.cap) & np.isnan(p.force))
        p.force[rows] = np.float32(constants.EMBED_FOREIGN_STEP)
        p.foreign = np.zeros(len(p.cap), dtype=bool)
        p.foreign[rows] = True
        return p
    monkeypatch.setattr(embed, "embedding_policy", with_foreign_rows)
    seen, text = run_mini(tmp_path, monkeypatch, capsys, instruct_rows)
    lines = [l for l in text.splitlines() if "foreign embedding rows" in l]
    assert sum("embedding rows never seen, their token text foreign to the train text: step 6 of their RMS" in l
               for l in text.splitlines()) == 1, text                        # the existing line, word for word
    st = seen["st"]
    assert st.policy.foreign.any()
    steps = [l for l in lines if "step 6 of their RMS: r " in l]
    assert len(steps) == 1 and any("chosen of" in l or "kept" in l for l in lines), text
    assert calls["unpublished"] and all(tag == "foreign" and same and b > 0 and math.isfinite(r)
                                        for tag, same, b, r in calls["unpublished"])
    assert sum(c.note.startswith("foreign") for c in st.candidates) == (1 if any("chosen of" in l for l in lines) else 0)
    chosen = [l for l in lines if "chosen of" in l]
    if chosen:
        cap = float(chosen[0].split("at most ")[1].split(" ")[0])
        assert np.allclose(st.policy.cap[st.policy.foreign], cap, rtol=1e-3) and np.isnan(st.policy.force).all()
        assert ("foreign", True) in calls["tags"]
    else:
        assert (st.policy.force[st.policy.foreign] == constants.EMBED_FOREIGN_STEP).all()
