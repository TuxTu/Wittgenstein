"""A01 (tutorial/01-addresses.md), rebuild checks: selectors, layers, sites."""
import pytest
import torch

from witt import ir
from witt.core.sites import ModelSpec, SiteError, canonical, check_site

#: 4 layers; MoE at 2 and 3; softmax attention at 0, 1 and 3 (2 is linear attention).
SPEC = ModelSpec(n_layers=4, hidden_size=8, n_heads=2, head_dim=4, intermediate_size=16,
                 n_experts=4, moe_layers=(2, 3), attn_layers=(0, 1, 3), vocab_size=10)


def test_sel_builds_one_selector_per_kind_of_key():
    assert ir.sel(3) == ir.Index(3)
    assert ir.sel(-1) == ir.Index(-1)
    assert ir.sel(slice(2, 5)) == ir.Slice(2, 5)
    assert ir.sel(slice(None, 4)) == ir.Slice(0, 4)
    assert ir.sel(slice(-3, None)) == ir.Slice(-3, None)
    assert ir.sel([4, 1]) == ir.Items([4, 1])                 # in the order given
    assert ir.sel(range(2)) == ir.Items([0, 1])
    assert ir.sel(torch.tensor([[1], [2]])) == ir.Items([1, 2])
    s = ir.Slice(1, 2)
    assert ir.sel(s) is s                                       # already a selector


@pytest.mark.parametrize("bad", [True, 1.5, "x", None, slice(0, 4, 2), torch.tensor([True, False]),
                                 [True, False]])
def test_sel_refuses_what_is_not_a_selector(bad):
    with pytest.raises((TypeError, ValueError)):
        ir.sel(bad)


def test_resolve_layers_counts_from_either_end():
    assert ir.resolve_layers(ir.Index(-1), 6) == (5,)
    assert ir.resolve_layers(ir.Index(2), 6) == (2,)
    assert ir.resolve_layers(ir.Slice(0, None), 4) == (0, 1, 2, 3)
    assert ir.resolve_layers(ir.Slice(-2, None), 6) == (4, 5)
    assert ir.resolve_layers(ir.Slice(1, -1), 6) == (1, 2, 3, 4)
    assert ir.resolve_layers(ir.Items([0, -1]), 6) == (0, 5)


@pytest.mark.parametrize("bad", [ir.Index(6), ir.Index(-7), ir.Slice(2, 9), ir.Slice(4, 2),
                                 ir.Items([1, 6]),
                                 ir.Slice(3, 3),            # no layer
                                 ir.Items([0, -6])])        # layer 0 twice
def test_resolve_layers_refuses_layers_the_model_lacks(bad):
    with pytest.raises(SiteError):
        ir.resolve_layers(bad, 6)


def test_canonical_names_each_point_of_the_computation_once():
    assert canonical(0, "resid_pre") == (0, "embed")
    assert canonical(3, "resid_pre") == (2, "resid_post")
    assert canonical(2, "attn_out") == (2, "attn_out")
    assert canonical(0, "embed") == (0, "embed")


def test_check_site_accepts_sites_the_model_has():
    for layer, module in [(0, "embed"), (3, "logits"), (3, "final_norm"), (2, "router_logits"),
                          (1, "mlp_act"), (3, "attn_z"), (2, "attn_out"), (0, "resid_pre")]:
        check_site(SPEC, layer, module)


@pytest.mark.parametrize("layer,module,why", [
    (1, "embed", "only at layer 0"),
    (2, "logits", "only at the last layer"),
    (0, "final_norm", "only at the last layer"),
    (4, "resid_post", "out of range"),
    (-1, "resid_post", "out of range"),
    (2, "attn_z", "no softmax attention"),
    (2, "attn_pattern", "no softmax attention"),
    (2, "mlp_act", "MoE layer"),
    (0, "router_logits", "dense MLP"),
    (0, "mlp_in", "unknown module"),
])
def test_check_site_says_why_a_site_is_missing(layer, module, why):
    with pytest.raises(SiteError, match=why):
        check_site(SPEC, layer, module)
