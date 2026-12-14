"""Shared fixtures for the whole-model tests: a fake dataset, a RecBole-style config dict and a tiny batch."""

import torch

N_ITEMS, BATCH, LENGTH = 30, 6, 12


class FakeDataset:
    @staticmethod
    def num(_field):
        return N_ITEMS


def make_config(**overrides):
    base = {
        "USER_ID_FIELD": "user_id",
        "ITEM_ID_FIELD": "item_id",
        "LIST_SUFFIX": "_list",
        "ITEM_LIST_LENGTH_FIELD": "item_length",
        "NEG_PREFIX": "neg_",
        "MAX_ITEM_LIST_LENGTH": LENGTH,
        "TIME_FIELD": "timestamp",
        "device": "cpu",
        "train_neg_sample_args": None,
        "hidden_size": 32,
        "inner_size": 64,
        "n_layers": 2,
        "moe_experts": 4,
        "d_state": 8,
        "n_heads": 2,
        "mamba_type": "mamba1",
        "freq_type": "learned",
        "freq_position": "pre",
        "ffn_type": "moe",
        "use_freq": True,
        "use_mamba": True,
        "use_attn": True,
        "loss_type": "CE",
        "moe_aux_weight": 0.01,
        "moe_topk": 2,
        "moe_inner": None,
        "hidden_dropout_prob": 0.1,
        "attn_dropout_prob": 0.1,
        "layer_norm_eps": 1e-12,
        "freq_cutoff": 3,
        "gft_gamma": 0.5,
        "headdim": 32,
        "chunk_size": 64,
        "d_conv": 4,
        "expand": 2,
        "attn_window": 0,
    }
    return {**base, **overrides}


def make_batch():
    torch.manual_seed(0)
    lengths = torch.randint(2, LENGTH + 1, (BATCH,))
    seq = torch.zeros(BATCH, LENGTH, dtype=torch.long)
    for i, n in enumerate(lengths):
        seq[i, :n] = torch.randint(1, N_ITEMS, (n,))
    ts = torch.cumsum(torch.rand(BATCH, LENGTH) * 1e5, 1) + 1.6e9
    return {
        "item_id_list": seq,
        "item_length": lengths,
        "item_id": torch.randint(1, N_ITEMS, (BATCH,)),
        "timestamp_list": ts,
    }
