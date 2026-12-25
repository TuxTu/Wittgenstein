"""A05 (tutorial/05-edits.md), rebuild checks: each edit against its formula.

Every backend applies ``witt.edits``, so comparing backends cannot catch a
wrong definition: these checks state the definitions themselves.
"""
import pytest
import torch

from witt import edits, lowrank
from witt.sae import SAE

D = 8


def _close(a, b):
    return torch.allclose(a.float(), b.float(), atol=1e-5, rtol=1e-5)


@pytest.fixture
def x():
    return torch.randn(5, D, generator=torch.Generator().manual_seed(0))


def test_set_add_scale(x):
    v, V = torch.randn(D), torch.randn(5, D)
    assert _close(edits.apply("set", x, v), v.expand(5, D))
    assert _close(edits.apply("set", x, V), V)
    assert _close(edits.apply("add", x, v), x + v)
    assert _close(edits.apply("add", x, V), x + V)
    assert _close(edits.apply("scale", x, None, 0.5), 0.5 * x)
    assert _close(edits.apply("scale", x, None, 0.0), torch.zeros_like(x))


def test_mul_has_a_factor_for_every_feature(x):
    v, V = torch.randn(D), torch.randn(5, D)
    assert _close(edits.apply("mul", x, v), x * v) and _close(edits.apply("mul", x, V), x * V)
    assert torch.equal(edits.apply("mul", x, torch.ones(D)), x)


def test_put_sets_where_it_has_a_number(x):
    v = torch.full((D,), float("nan"))
    v[2], v[5] = 7.0, -float("inf")
    for state in (x, x.bfloat16()):
        y = edits.apply("put", state, v)
        named = torch.tensor([i in (2, 5) for i in range(D)])
        assert y.dtype == state.dtype and torch.equal(y[:, ~named], state[:, ~named])      # bit for bit
        assert torch.equal(y[:, named].float(), v[named].expand(5, 2))


def test_arithmetic_is_fp32_and_the_result_keeps_the_dtype(x):
    xb, v = x.bfloat16(), torch.randn(D)
    y = edits.apply("add", xb, v)
    assert y.dtype == torch.bfloat16 and torch.equal(y, (xb.float() + v).bfloat16())


def test_project_out_removes_the_span(x):
    B = torch.linalg.qr(torch.randn(D, 2))[0].T
    y = edits.apply("project_out", x, B)
    assert _close(y, x - (x @ B.T) @ B)
    assert _close(y @ B.T, torch.zeros(5, 2))


def test_clamp_bounds_the_projection_only(x):
    u = torch.randn(1, D)
    u = u / u.norm()
    lo, hi = -0.1, 0.2
    y = edits.apply("clamp", x, torch.cat([u, torch.tensor([[lo, hi]])], dim=1))
    p = x @ u.T
    assert _close(y @ u.T, p.clamp(lo, hi))
    assert _close(y - (y @ u.T) * u, x - p * u)        # the orthogonal part is untouched


def test_add_normed_scales_to_the_state(x):
    v = torch.randn(1, D)
    assert _close(edits.apply("add_normed", x, v), x + x.norm(dim=-1, keepdim=True) * v)


def test_route_turns_experts_on_and_off():
    logits = torch.tensor([[0.5, 2.0, -1.0, 0.0], [3.0, -2.0, 1.0, 0.5]])
    code = torch.tensor([[1.0, -1.0, 0.0, 0.0, 0.01]])        # on, off, untouched, untouched; eps
    y = edits.apply("route", logits, code)
    top, low = logits.max(-1).values, logits.min(-1).values
    assert _close(y[:, 0], top + 0.01) and _close(y[:, 1], low - 0.01)
    assert _close(y[:, 2:], logits[:, 2:])


def test_lowrank_and_sae_edits_follow_their_packs(x):
    a, b, B = torch.randn(D, 2), torch.randn(2), torch.randn(2, D)
    assert _close(edits.apply("lowrank", x, lowrank.pack(a, b, B)), x + (x @ a + b) @ B)
    g = torch.Generator().manual_seed(1)
    sae = SAE(W_enc=torch.randn(D, 6, generator=g), b_enc=torch.zeros(6),
              W_dec=torch.randn(6, D, generator=g), b_dec=torch.zeros(D))
    f = sae.encode(x)[:, [1, 4]]
    want = x + (torch.full_like(f, 0.5) - f) @ sae.W_dec[[1, 4]]
    assert _close(edits.apply("feature_set", x, sae.editor([1, 4], 0.5)), want)
    want = x + (2.0 * f - f) @ sae.W_dec[[1, 4]]
    assert _close(edits.apply("feature_scale", x, sae.editor([1, 4], 2.0)), want)


def test_dependent_edits_are_differentiable(x):
    x = x.clone().requires_grad_(True)
    m = torch.randn(1, D, requires_grad=True)
    edits.apply("add_normed", x, m).sum().backward()
    assert x.grad is not None and m.grad is not None


def test_what_does_not_edit_rows(x):
    for kind in ("block", "feedback", "nonsense"):
        with pytest.raises(ValueError):
            edits.apply(kind, x, torch.zeros(1, D))


@pytest.mark.parametrize("module,kind,cols,why", [
    ("logits", "add", None, "read, not edited"),
    ("attn_pattern", "add", None, "takes only"),
    ("resid_post", "block", None, "attn_pattern"),
    ("attn_pattern", "block", (0, 4), "whole pattern"),
    ("resid_post", "route", None, "router_logits"),
    ("router_logits", "route", (0, 2), "whole router row"),
])
def test_site_problem_says_why(module, kind, cols, why):
    assert why in edits.site_problem(module, kind, cols)


@pytest.mark.parametrize("module,kind,cols", [
    ("resid_post", "add", None), ("attn_z", "set", (0, 4)), ("attn_pattern", "block", None),
    ("router_logits", "route", None), ("router_logits", "add", None), ("mlp_act", "scale", None),
])
def test_site_problem_accepts_what_is_allowed(module, kind, cols):
    assert edits.site_problem(module, kind, cols) is None
