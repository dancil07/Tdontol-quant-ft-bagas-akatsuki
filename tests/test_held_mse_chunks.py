"""held_mse works through the held-out rows in slices, so its peak does not grow with the held-out set (S12-F2)."""

import pytest
import torch

from src.core import blocktrain
from src.core.blocktrain import block_dtype, forward
from tests.test_blockap import setup

SLICE = 16


@torch.no_grad()
def _one_call(student_block, teacher_block, fp_in, q_in, rows, kwargs) -> float:
    s_dtype = block_dtype(student_block, q_in.dtype)
    t_dtype = block_dtype(teacher_block, fp_in.dtype)
    out = forward(student_block, q_in[rows], kwargs, s_dtype).float()
    target = forward(teacher_block, fp_in[rows], kwargs, t_dtype).float()
    return float((out - target).pow(2).mean())


@pytest.fixture
def block(tmp_path):
    ms, teacher, student, quant, tb, sb, calls, fp_in, q_in = setup(tmp_path, n_seq=48)
    g = torch.Generator().manual_seed(3)
    q_in = (fp_in.float() + 0.05 * torch.randn(fp_in.shape, generator=g)).to(fp_in.dtype)
    return sb[0], tb[0], fp_in, q_in, calls.kwargs[0]


def test_more_rows_than_one_slice_match_the_one_call_result(block):
    sb, tb, fp_in, q_in, kwargs = block
    rows = torch.arange(0, 37)
    assert blocktrain.held_mse(sb, tb, fp_in, q_in, rows, kwargs) == pytest.approx(
        _one_call(sb, tb, fp_in, q_in, rows, kwargs), rel=1e-6)


def test_no_forward_call_sees_more_than_sixteen_rows(block, monkeypatch):
    sb, tb, fp_in, q_in, kwargs = block
    sizes = []
    real = blocktrain.forward

    def spy(b, hidden, kw, dtype):
        sizes.append(hidden.shape[0])
        return real(b, hidden, kw, dtype)

    monkeypatch.setattr(blocktrain, "forward", spy)
    blocktrain.held_mse(sb, tb, fp_in, q_in, torch.arange(0, 45), kwargs)
    assert sizes and max(sizes) <= SLICE
    assert sum(sizes) == 2 * 45


@pytest.mark.parametrize("n", [1, 16, 32, 48])
def test_one_row_and_exact_multiples_work(block, n):
    sb, tb, fp_in, q_in, kwargs = block
    rows = torch.arange(0, n)
    assert blocktrain.held_mse(sb, tb, fp_in, q_in, rows, kwargs) == pytest.approx(
        _one_call(sb, tb, fp_in, q_in, rows, kwargs), rel=1e-6)
