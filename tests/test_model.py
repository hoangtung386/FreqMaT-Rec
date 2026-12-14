"""Whole-model forward / backward on a tiny synthetic batch (no RecBole dataset needed)."""

import pytest
import torch

from freqmat.models import FreqMaT, FreqMaTConfig
from model_helpers import BATCH, N_ITEMS, FakeDataset, make_batch, make_config

VARIANTS = [
    {},
    {"pos_embedding": False},
    {"norm_position": "post", "norm_type": "layernorm", "ffn_act": "gelu", "head_mlp": False},
    {"norm_position": "post", "ffn_act": "swiglu", "moe_shared": False},
    {"ffn_type": "dense", "ffn_act": "swiglu"},
    {"freq_type": "bsa"},
    {"freq_type": "both"},
    {"freq_type": "gft"},
    {"freq_type": "gft", "freq_position": "branch"},
    {"freq_type": "learned", "freq_position": "branch"},
    {"use_freq": False},
    {"use_mamba": False},
    {"use_attn": False},
    {"ffn_type": "dense"},
    {"freq_type": "none"},
    {"freq_type": "osc"},
    {"freq_type": "osc", "osc_hf": False},
    {"freq_type": "osc", "freq_position": "branch"},
    {"freq_type": "osc", "use_local": True},
    {"freq_type": "osc", "use_local": True, "gate_granularity": "branch"},
    {"freq_type": "osc", "mamba_flip": True},
    {
        "freq_type": "osc",
        "freq_position": "branch",
        "use_local": True,
        "mamba_flip": True,
        "gate_granularity": "branch",
    },
    {"freq_type": "osc", "mamba_flip": True, "flip_share_weights": True},
    {"moe_shared": True, "moe_warmup_steps": 5},
    {"deep_sup_weight": 0.1, "n_layers": 3},
    {"extrap": True},
]


@pytest.mark.parametrize("overrides", VARIANTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()) or "default")
def test_loss_is_finite_and_backpropagates(overrides):
    model = FreqMaT(make_config(**overrides), FakeDataset())
    batch = make_batch()
    loss = model.calculate_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.item_embedding.weight.grad is not None
    assert model.full_sort_predict(batch).shape == (BATCH, N_ITEMS)
    assert model.predict(batch).shape == (BATCH,)


def test_padding_positions_are_zeroed():
    model = FreqMaT(make_config(), FakeDataset()).eval()
    batch = make_batch()
    states = model.hidden_states(batch["item_id_list"], batch["timestamp_list"])
    assert len(states) == 3
    assert states[0][batch["item_id_list"] == 0].abs().max() == 0


def test_gft_without_timestamps_raises():
    model = FreqMaT(make_config(freq_type="gft"), FakeDataset())
    with pytest.raises(ValueError, match="timestamp"):
        model.hidden_states(make_batch()["item_id_list"], None)


def test_bpr_requires_negative_sampling():
    with pytest.raises(ValueError, match="train_neg_sample_args"):
        FreqMaT(make_config(loss_type="BPR"), FakeDataset())


@pytest.mark.parametrize(
    "bad",
    [
        {"freq_type": "x"},
        {"mamba_type": "x"},
        {"ffn_type": "x"},
        {"use_mamba": False, "use_attn": False, "use_freq": False, "use_local": False},
    ],
)
def test_invalid_config_rejected(bad):
    with pytest.raises(ValueError):
        FreqMaTConfig(**bad)


NEW_KEYS = ("osc", "local", "flip", "shared", "alpha_raw", "extrap", "pos_embedding", "final_norm", "head.")
OFF = {
    "freq_type": "learned",
    "use_local": False,
    "mamba_flip": False,
    "gate_granularity": "channel",
    "moe_shared": False,
    "moe_warmup_steps": 0,
    "extrap": False,
    "deep_sup_weight": 0.0,
    "pos_embedding": False,
    "norm_position": "post",
    "norm_type": "layernorm",
    "ffn_act": "gelu",
    "head_mlp": False,
}


def test_all_new_switches_off_adds_no_new_parameters():
    keys = FreqMaT(make_config(**OFF), FakeDataset()).state_dict().keys()
    assert not [k for k in keys if any(n in k for n in NEW_KEYS)]


def test_defaults_enable_new_modules():
    keys = FreqMaT(make_config(freq_type="osc"), FakeDataset()).state_dict().keys()
    for name in (
        "freq.m_raw",
        "local.",
        "mamba_flip.",
        "ffn.shared.",
        "extrap_dt",
        "pos_embedding.weight",
        "final_norm.weight",
        "head.net.0.weight",
    ):
        assert any(name in k for k in keys), name


def test_extrap_is_identity_at_init():
    base = FreqMaT(make_config(extrap=False), FakeDataset()).eval()
    ext = FreqMaT(make_config(extrap=True), FakeDataset()).eval()
    ext.load_state_dict(base.state_dict(), strict=False)
    b = make_batch()
    assert torch.allclose(base.full_sort_predict(b), ext.full_sort_predict(b), atol=1e-6)


def test_deep_supervision_changes_loss():
    plain = FreqMaT(make_config(n_layers=3, deep_sup_weight=0.0), FakeDataset()).eval()
    deep = FreqMaT(make_config(n_layers=3, deep_sup_weight=0.5), FakeDataset()).eval()
    deep.load_state_dict(plain.state_dict())
    b = make_batch()
    assert not torch.allclose(deep.calculate_loss(b), plain.calculate_loss(b))


def test_shared_moe_step_counts_only_in_training():
    model = FreqMaT(make_config(moe_shared=True, moe_warmup_steps=10), FakeDataset())
    ffn = model.layers[0].ffn
    model.train()
    model.calculate_loss(make_batch())
    assert ffn.step.item() == 1
    model.eval()
    model.full_sort_predict(make_batch())
    assert ffn.step.item() == 1
    assert ffn.aux_loss.ndim == 0


@pytest.mark.parametrize(
    "bad",
    [{"gate_granularity": "x"}, {"deep_sup_weight": -1.0}, {"osc_beta_init": 0.0}],
)
def test_invalid_new_config_rejected(bad):
    with pytest.raises(ValueError):
        FreqMaTConfig(**bad)


def test_loss_scope_all_rejects_noncausal_and_matches_shape():
    with pytest.raises(ValueError):
        FreqMaT(make_config(loss_scope="all"), FakeDataset())  # learned filter + flip are not causal
    m = FreqMaT(make_config(loss_scope="all", freq_type="osc", mamba_flip=False, use_local=True), FakeDataset())
    loss = m.calculate_loss(make_batch())
    loss.backward()
    assert torch.isfinite(loss)
