"""position_losses runs the float32 log-softmax in chunks of LOSS_CHUNK_ELEMENTS // vocabulary positions; the result is
the array it gave when all positions went at once (log `Tried to allocate 4.78 GiB`, from our lab log of a GPU run)."""
import numpy as np
import pytest
import torch

from src.core import constants, loss
from src.core.data import Example
from src.core.model import load_model
from tests.synth_hf import make_hf_model_dir
from tests.test_loss import examples


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    return load_model(make_hf_model_dir(tmp_path_factory.mktemp("m"), dtype=torch.float32), "cpu", torch.float32)


def vocabulary(model) -> int:
    with torch.no_grad():
        return model(input_ids=torch.tensor([[1, 2]]), use_cache=False).logits.shape[-1]


@pytest.mark.parametrize("positions", [1, 3, None])
def test_chunked_losses_equal_all_at_once(model, monkeypatch, positions):
    exs = examples(12, seed=3)
    vocab = vocabulary(model)
    monkeypatch.setattr(constants, "LOSS_CHUNK_ELEMENTS", 10 ** 12 * vocab)          # all positions in one chunk
    whole = loss.position_losses(model, exs, "cpu", token_budget=64)
    monkeypatch.setattr(constants, "LOSS_CHUNK_ELEMENTS", (positions or 10 ** 6) * vocab)
    chunked = loss.position_losses(model, exs, "cpu", token_budget=64)
    assert len(chunked) == len(whole) == len(exs)
    for a, b in zip(chunked, whole):
        assert a.dtype == b.dtype == np.float64
        np.testing.assert_array_equal(a, b)


def test_a_chunk_holds_at_least_one_position(model, monkeypatch):
    exs = examples(4, seed=5)
    whole = loss.position_losses(model, exs, "cpu", token_budget=64)
    monkeypatch.setattr(constants, "LOSS_CHUNK_ELEMENTS", 1)                         # less than one vocabulary row
    for a, b in zip(loss.position_losses(model, exs, "cpu", token_budget=64), whole):
        np.testing.assert_array_equal(a, b)


def test_an_example_without_a_supervised_position_gives_an_empty_array(model, monkeypatch):
    monkeypatch.setattr(constants, "LOSS_CHUNK_ELEMENTS", vocabulary(model))
    blank = Example((5, 6, 7), (-100, -100, -100))
    out = loss.position_losses(model, [blank, Example((5, 6, 7), (-100, 6, 7))], "cpu", 64)
    assert out[0].shape == (0,) and out[0].dtype == np.float64
    assert out[1].shape == (2,)
