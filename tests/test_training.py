"""Learning-rate schedule and label smoothing (both off by default)."""

import pytest
import torch

from freqmat.models import FreqMaT
from freqmat.training.history import lr_factor
from model_helpers import FakeDataset, make_batch, make_config


def test_no_schedule_is_constant():
    assert all(lr_factor(s, 100, 0, "none") == 1.0 for s in range(100))


def test_warmup_is_linear_and_reaches_one():
    assert lr_factor(0, 100, 10, "none") == pytest.approx(0.1)
    assert lr_factor(9, 100, 10, "none") == pytest.approx(1.0)
    assert lr_factor(50, 100, 10, "none") == 1.0


@pytest.mark.parametrize("kind", ["cosine", "linear"])
def test_decay_goes_from_one_to_min_ratio(kind):
    assert lr_factor(10, 110, 10, kind, 0.1) == pytest.approx(1.0)
    assert lr_factor(110, 110, 10, kind, 0.1) == pytest.approx(0.1)
    mid = lr_factor(60, 110, 10, kind, 0.1)
    assert 0.1 < mid < 1.0


def test_unknown_scheduler_is_rejected():
    with pytest.raises(ValueError, match="lr_scheduler"):
        lr_factor(0, 10, 0, "step")


def test_label_smoothing_changes_the_loss_and_still_trains():
    torch.manual_seed(0)
    batch = make_batch()
    plain = FreqMaT(make_config(label_smoothing=0.0), FakeDataset())
    smooth = FreqMaT(make_config(label_smoothing=0.1), FakeDataset())
    smooth.load_state_dict(plain.state_dict())
    plain.eval()
    smooth.eval()
    assert smooth.loss_fct.label_smoothing == 0.1 and plain.loss_fct.label_smoothing == 0.0
    a, b = plain.calculate_loss(batch), smooth.calculate_loss(batch)
    assert torch.isfinite(b) and not torch.isclose(a, b)
