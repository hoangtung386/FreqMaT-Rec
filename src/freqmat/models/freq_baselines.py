"""Frequency-domain sequential recommenders used as baselines: FMLP-Rec (WWW'22) and BSARec (AAAI'24).

Both reuse RecBole's SASRec embedding, loss and scoring; only the encoder differs.  Re-implemented from the papers'
public descriptions (learnable complex filter; low-pass + scaled high-pass "inductive bias" mixed with self-attention).
"""

import torch
from recbole.model.layers import FeedForward, MultiHeadAttention
from recbole.model.sequential_recommender.sasrec import SASRec
from torch import nn


class FilterLayer(nn.Module):
    """FMLP-Rec: element-wise multiplication by a learnable complex filter in the frequency domain."""

    def __init__(self, seq_len: int, hidden: int, dropout: float, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(1, seq_len // 2 + 1, hidden, 2) * 0.02)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.size(1)
        freq = torch.fft.rfft(x.float(), dim=1, norm="ortho")
        freq = freq * torch.view_as_complex(self.weight)
        y = torch.fft.irfft(freq, n=n, dim=1, norm="ortho").to(x.dtype)
        return self.norm(self.dropout(y) + x)


class BandLayer(nn.Module):
    """BSARec inductive bias: low-pass (first ``cutoff`` bins) plus a learnable-scaled high-pass residual."""

    def __init__(self, hidden: int, cutoff: int, dropout: float, eps: float):
        super().__init__()
        self.cutoff = cutoff
        self.beta = nn.Parameter(torch.randn(1, 1, hidden))
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.size(1)
        freq = torch.fft.rfft(x.float(), dim=1, norm="ortho")
        low = freq.clone()
        low[:, self.cutoff // 2 + 1 :, :] = 0
        low = torch.fft.irfft(low, n=n, dim=1, norm="ortho").to(x.dtype)
        y = low + (self.beta**2) * (x - low)
        return self.norm(self.dropout(y) + x)


class _Block(nn.Module):
    def __init__(self, mixer: nn.Module, ffn: FeedForward, attn: nn.Module | None = None, alpha: float = 0.0):
        super().__init__()
        self.mixer, self.attn, self.ffn, self.alpha = mixer, attn, ffn, alpha

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = self.mixer(x)
        if self.attn is not None:
            y = self.alpha * y + (1 - self.alpha) * self.attn(x, mask)
        return self.ffn(y)


class _Encoder(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, mask, output_all_encoded_layers=True):
        outs = []
        for block in self.blocks:
            x = block(x, mask)
            outs.append(x)
        return outs if output_all_encoded_layers else outs[-1:]


def _ffn(c) -> FeedForward:
    return FeedForward(
        c["hidden_size"], c["inner_size"], c["hidden_dropout_prob"], c["hidden_act"], c["layer_norm_eps"]
    )


class FMLPRec(SASRec):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        h, p, e = config["hidden_size"], config["hidden_dropout_prob"], config["layer_norm_eps"]
        blocks = [_Block(FilterLayer(self.max_seq_length, h, p, e), _ffn(config)) for _ in range(config["n_layers"])]
        self.trm_encoder = _Encoder(blocks)
        self.apply(self._init_weights)


class BSARec(SASRec):
    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        h, p, e = config["hidden_size"], config["hidden_dropout_prob"], config["layer_norm_eps"]
        blocks = [
            _Block(
                BandLayer(h, config["bsa_cutoff"], p, e),
                _ffn(config),
                MultiHeadAttention(config["n_heads"], h, p, config["attn_dropout_prob"], e),
                config["bsa_alpha"],
            )
            for _ in range(config["n_layers"])
        ]
        self.trm_encoder = _Encoder(blocks)
        self.apply(self._init_weights)
