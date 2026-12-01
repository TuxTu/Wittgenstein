"""A01 extension (tutorial/01-addresses.md, part 2): boolean masks as selectors.

A 1-D boolean mask (a tensor, or a list of bools) as long as the axis it binds
selects the positions where it is True, in ascending order. The token axis is
the root's: a prompt's tokens, or a generation's computed positions; the layer
axis is the model's layers. An all-False mask selects nothing, like p[3:3];
on the layer axis, where selecting no layer is refused (p[0][3:3]), it is
refused the same way. A mask of another length is an error where it is written.
"""
import pytest
import torch

import witt


def _mask(n, on):
    m = torch.zeros(n, dtype=torch.bool)
    m[list(on)] = True
    return m


def test_token_mask_selects_the_true_positions(fm):
    p = fm.prompt("The Eiffel Tower is in the city of")
    mask = _mask(len(p), [1, 4, 5])
    by_mask, by_list = witt.compute(p[mask][2].resid_post, p[[1, 4, 5]][2].resid_post)
    assert by_mask.shape == (3, fm.spec.hidden_size)
    assert torch.equal(by_mask, by_list)
    assert p[mask.tolist()][2].resid_post.shape == (3, fm.spec.hidden_size)    # a list of bools


def test_layer_mask_selects_the_true_layers(fm):
    p = fm.prompt("The Eiffel Tower is in the city of")
    L = fm.spec.n_layers
    mask = _mask(L, [0, L - 1])
    a, b = witt.compute(p[-1][mask].resid_post, p[-1][[0, L - 1]].resid_post)
    assert a.shape == (2, fm.spec.hidden_size) and torch.equal(a, b)


def test_a_mask_writes_too(fm):
    p = fm.prompt("The Eiffel Tower is in the city of")
    q = fm.prompt("The Eiffel Tower is in the city of")
    v = torch.randn(fm.spec.hidden_size)
    p[_mask(len(p), [2, 3])][1].resid_post += v
    q[[2, 3]][1].resid_post += v
    a, b = witt.compute(p[-1][3].resid_post, q[-1][3].resid_post)
    assert torch.allclose(a, b)


def test_generation_mask_counts_generated_positions(fm):
    p = fm.prompt("The Eiffel Tower is in the city of")
    g = p.generate(5)
    mask = _mask(len(g), [0, 2])                 # len(g): the 4 positions with activations
    a, b = witt.compute(g[mask][1].resid_post, g[[0, 2]][1].resid_post)
    assert a.shape == (2, fm.spec.hidden_size) and torch.equal(a, b)


def test_an_all_false_mask_selects_nothing(fm):
    p = fm.prompt("The Eiffel Tower is in the city of")
    empty = p[_mask(len(p), [])][1].resid_post
    assert empty.shape == (0, fm.spec.hidden_size)
    assert witt.compute(empty).shape == (0, fm.spec.hidden_size)
    with pytest.raises(witt.SiteError, match="no layer"):     # as p[0][3:3] is
        p[0][_mask(fm.spec.n_layers, [])]


def test_a_mask_of_the_wrong_length_fails_where_written(fm):
    p = fm.prompt("The Eiffel Tower is in the city of")
    with pytest.raises(ValueError, match="mask"):
        p[_mask(len(p) + 1, [0])]
    with pytest.raises(ValueError, match="mask"):
        p[0][_mask(fm.spec.n_layers - 1, [0])]
    with pytest.raises(ValueError, match="mask"):
        p.generate(3)[[True, False, True]]
    with pytest.raises(TypeError):
        p[True]                                  # a bool is still not a selector
