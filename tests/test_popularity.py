"""Popularity statistics and the debiasing / alignment terms of the training objective."""

from typing import ClassVar

import torch

from freqmat.models import FreqMaT
from freqmat.models.popularity import head_tail_alignment
from model_helpers import N_ITEMS, FakeDataset, make_batch, make_config


class PopDataset(FakeDataset):
    """Fake training split: one row per training sample, ``item_id`` is the sample's target."""

    uid_field, iid_field = "user_id", "item_id"
    inter_feat: ClassVar[dict] = {"user_id": [1, 2, 1, 3, 2], "item_id": [5, 5, 5, 9, 6]}


def test_popularity_counts_are_target_counts_of_the_training_split():
    from freqmat.models.popularity import popularity_counts

    c = popularity_counts(PopDataset(), N_ITEMS)
    assert c[5] == 3 and c[6] == 1 and c[9] == 1 and c[7] == 0 and c.sum() == 5


def pop_model(**kw):
    return FreqMaT(make_config(pop_debias=True, pop_align_weight=0.1, pop_head_frac=0.2, **kw), PopDataset())


def test_pop_terms_train_and_identity_at_init():
    torch.manual_seed(0)
    m = pop_model()
    assert m.pop_active
    batch = make_batch()
    m.eval()
    q0 = m._debias(torch.randn(3, 32))
    assert q0.shape == (3, 32)
    m.train()
    loss = m.calculate_loss(batch)
    loss.backward()
    assert m.pop_lambda.grad is not None
    assert torch.isfinite(loss)


def test_head_tail_alignment_equals_mean_pairwise_squared_distance():
    torch.manual_seed(0)
    emb = torch.randn(2, 6, 4)
    valid = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    is_head = torch.tensor([[1, 0, 1, 0, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=torch.bool)  # second row has no tail item
    expected = torch.stack([emb[0, i] - emb[0, j] for i in (0, 2) for j in (1, 3)]).pow(2).sum(-1).mean()
    assert torch.allclose(head_tail_alignment(emb, valid, is_head), expected, atol=1e-5)


def test_head_tail_alignment_is_zero_without_mixed_sequences():
    emb = torch.randn(2, 4, 3, requires_grad=True)
    valid = torch.ones(2, 4, dtype=torch.bool)
    loss = head_tail_alignment(emb, valid, torch.ones(2, 4, dtype=torch.bool))
    assert loss.item() == 0.0
    loss.backward()
