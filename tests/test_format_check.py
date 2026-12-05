import numpy as np
from src.core.data import Calibration, Example, FormatReport, conform_to_calibration

BOS, EOS = 1, 2

def rows(n, seed, bos=True, eos=True):
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        prompt = rng.integers(10, 50, int(rng.integers(2, 6))).tolist(); completion = rng.integers(10, 50, int(rng.integers(2, 6))).tolist()
        ids = ([BOS] if bos else []) + prompt + completion + ([EOS] if eos else [])
        labels = [-100] * (len(ids) - len(completion) - (1 if eos else 0)) + completion + ([EOS] if eos else [])
        out.append(Example(tuple(ids), tuple(labels)))
    return out

def cal(examples): return Calibration(tuple(examples), tuple(1.0 for _ in examples), 1.0)

def test_conforming_rows_are_left_alone():
    train = rows(50, 0); fixed, report = conform_to_calibration(train, cal(rows(100, 1)), BOS)
    assert fixed == train and report == FormatReport(None, None, 0)

def test_missing_eos_is_added_with_a_label():
    good = rows(50, 0); broken = rows(50, 0, eos=False)
    fixed, report = conform_to_calibration(broken, cal(rows(100, 1)), BOS)
    assert fixed == good and report.last_token == "added" and report.changed_rows == 50

def test_missing_bos_is_added_without_a_label_and_extra_bos_is_removed():
    good = rows(50, 0); fixed, report = conform_to_calibration(rows(50, 0, bos=False), cal(rows(100, 1)), BOS)
    assert fixed == good and report.first_token == "added"
    no_bos = rows(50, 0, bos=False); fixed, report = conform_to_calibration(rows(50, 0), cal(rows(100, 1, bos=False)), BOS)
    assert fixed == no_bos and report.first_token == "removed"

def test_empty_sides_change_nothing():
    assert conform_to_calibration([], cal(rows(10, 1)), BOS) == ([], FormatReport(None, None, 0))
    train = rows(5, 0, eos=False)
    assert conform_to_calibration(train, cal([]), BOS)[0] == train
