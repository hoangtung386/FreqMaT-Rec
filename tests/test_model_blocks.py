"""Block-level options of FreqMaT: norms, SwiGLU, output head and the YAML defaults."""

import pytest
import torch

from freqmat.models import FreqMaT, FreqMaTConfig
from model_helpers import FakeDataset, make_batch, make_config


def test_rmsnorm_matches_definition_and_swiglu_keeps_parameter_count():
    from freqmat.models.modules import FFN, MoEFFN, RMSNorm

    x = torch.randn(3, 5, 16)
    out = RMSNorm(16, eps=1e-6)(x)
    expected = x / x.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    assert torch.allclose(out, expected, atol=1e-5)
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert abs(count(FFN(64, 256, 0.0, "swiglu")) / count(FFN(64, 256, 0.0, "gelu")) - 1) < 0.05
    assert abs(count(MoEFFN(64, 96, 4, 2, 0.0, "swiglu")) / count(MoEFFN(64, 96, 4, 2, 0.0, "gelu")) - 1) < 0.1
    assert FFN(64, 256, 0.0, "swiglu")(x.new_zeros(2, 3, 64)).shape == (2, 3, 64)


def test_pre_norm_stack_has_final_norm_and_post_norm_does_not():
    pre = FreqMaT(make_config(norm_position="pre"), FakeDataset())
    post = FreqMaT(make_config(norm_position="post"), FakeDataset())
    assert pre.final_norm is not None and post.final_norm is None


def test_output_head_is_residual_and_changes_the_score():
    torch.manual_seed(0)
    with_head = FreqMaT(make_config(head_mlp=True), FakeDataset()).eval()
    without = FreqMaT(make_config(head_mlp=False), FakeDataset()).eval()
    without.load_state_dict(with_head.state_dict(), strict=False)
    batch = make_batch()
    a = with_head.full_sort_predict(batch)
    b = without.full_sort_predict(batch)
    assert a.shape == b.shape and not torch.allclose(a, b)


def test_invalid_block_options_rejected():
    for bad in ({"norm_position": "mid"}, {"norm_type": "batchnorm"}, {"ffn_act": "relu"}):
        with pytest.raises(ValueError):
            FreqMaTConfig(**bad)


def test_yaml_defaults_match_dataclass_and_enable_every_block():
    from dataclasses import fields

    import yaml

    from freqmat import paths

    y = yaml.safe_load((paths.CONFIGS / "model" / "freqmat.yaml").read_text())
    defaults = {f.name: f.default for f in fields(FreqMaTConfig)}
    intended = {"mamba_type", "d_state"}  # the YAML targets the Mamba-3 kernels; the dataclass stays dependency-free
    assert {k: v for k, v in y.items() if k in defaults and k not in intended and v != defaults[k]} == {}
    for name in (
        "pos_embedding",
        "head_mlp",
        "use_attn",
        "use_mamba",
        "use_local",
        "mamba_flip",
        "moe_shared",
        "extrap",
    ):
        assert y[name] is True, name
    assert (y["norm_position"], y["norm_type"], y["ffn_act"], y["freq_type"], y["n_layers"]) == (
        "pre",
        "rmsnorm",
        "swiglu",
        "osc",
        1,  # a single layer: deeper stacks overfit the small training sets
    )
    assert y["pop_debias"]
