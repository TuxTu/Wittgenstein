"""A06 extension (tutorial/06-transforms.md, part 2): the ``entropy`` reduction.

    entropy        H(softmax(x)) = −Σᵥ pᵥ·log pᵥ      (n, V) -> (n, 1), fp32

A token with probability 0 (logit −inf) adds 0, to the value and to its
gradient (the torch backend differentiates reads). It reads logits, whole: the ``logits`` site, or a residual stream through a
lens (``x.lens().entropy()``), like ``next_logprob``. A vocabulary-sized row
becomes one number before it leaves the device. ``entropy()`` is a readout of
logits or of a lens (``pushdown.of_logits``); its width-1 axis is dropped, so
``p[-1].logits.entropy()`` is a scalar and ``p[-1][:].resid_post.lens().entropy()``
has one value per layer.
"""
import pytest
import torch

import witt
from witt import transforms
from witt.transforms import Transform


def _entropy(z):
    return torch.special.entr(torch.softmax(z.float(), dim=-1)).sum(-1)     # entr(0) = 0


def test_definition():
    z = torch.randn(4, 30)
    z[0, 3] = -float("inf")                       # a token that cannot be sampled adds nothing
    out = transforms.apply(Transform.entropy(), z)
    assert out.shape == (4, 1)
    assert torch.allclose(out[:, 0], _entropy(z), atol=1e-5)
    assert torch.allclose(out[0, 0], _entropy(z[0, torch.arange(30) != 3]), atol=1e-5)
    assert torch.allclose(transforms.apply(Transform.entropy(), torch.zeros(1, 8)), torch.log(torch.tensor([[8.0]])))
    assert Transform.entropy().width(30) == 1 and Transform.lens(then=Transform.entropy()).width(16, 30) == 1


def test_gradients_are_finite_where_tokens_are_masked():
    z = torch.randn(3, 20)
    z[:, :4] = -float("inf")
    z.requires_grad_(True)
    transforms.apply(Transform.entropy(), z).sum().backward()
    assert torch.isfinite(z.grad).all() and (z.grad[:, :4] == 0).all()
    rest = z.detach()[:, 4:].clone().requires_grad_(True)
    _entropy(rest).sum().backward()
    assert torch.allclose(z.grad[:, 4:], rest.grad, atol=1e-5)


def test_entropy_of_the_logits(fm):
    p = fm.prompt("The Eiffel Tower is in the city of")
    H = p[-1].logits.entropy()
    assert H.shape == ()
    h, z = witt.compute(H, p[-1].logits)
    assert torch.allclose(h, _entropy(z), atol=1e-4)


def test_entropy_through_the_lens_at_every_layer(fm):
    p = fm.prompt("The Eiffel Tower is in the city of")
    E = p[-1][:].resid_post.lens().entropy()
    assert E.shape == (fm.spec.n_layers,)
    e, z = witt.compute(E, p[-1][:].resid_post.lens())
    assert torch.allclose(e, _entropy(z), atol=1e-4)


def test_entropy_at_generated_positions_and_in_groups(fm):
    g = fm.prompts(["The Eiffel Tower is in the city of", "The Colosseum is in the city of"])
    gen = g.generate(4)
    H = gen[:][:].logits.entropy()
    assert H.shape == (2, 3)
    h, z = witt.compute(H, gen[:][:].logits)
    assert torch.allclose(h, _entropy(z), atol=1e-4)


def test_entropy_reads_logits_only(fm):
    p = fm.prompt("The Eiffel Tower is in the city of")
    with pytest.raises(ValueError, match="logits"):
        p[-1][1].resid_post.entropy()
    assert "logits" in Transform.entropy().site_problem("mlp_out")
