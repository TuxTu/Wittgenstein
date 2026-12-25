"""A02 (tutorial/02-frontend.md), rebuild checks: binding, places and views,
recording, token selectors."""
import pytest
import torch

import witt
from witt import ir


def test_each_bracket_binds_the_next_axis(fm):
    d, L = fm.d_model, fm.n_layers
    p = fm.prompt("one two three four five six")
    n = len(p)
    assert isinstance(p, witt.ActivationRef) and p.depth == 0     # the prompt is the root ref
    a = p[1:4]                                               # one type at every depth
    assert type(a) is witt.ActivationRef and a.depth == 1 and a._loc is None
    assert (a._prefix.tokens, a._prefix.layers, a._prefix.module) == (ir.Slice(1, 4), None, None)
    b = a[0:2]
    assert type(b) is witt.ActivationRef and b.depth == 2
    assert (b._prefix.tokens, b._prefix.layers) == (ir.Slice(1, 4), ir.Slice(0, 2))
    assert a._prefix.layers is None                          # flat: binding makes a new address
    v = b["resid_post"]
    assert type(v) is witt.ActivationRef and v.depth == 3 and v.shape == (3, 2, d)
    assert (v._loc.tokens, v._loc.layers, v._loc.module) == (ir.Slice(1, 4), ir.Slice(0, 2), "resid_post")
    assert (v * 2).depth is None                             # a value computed from a place
    with pytest.raises(TypeError, match="names no module"):
        b + 1                                                # an address has no value
    assert p[2, 1, "attn_out"].shape == (d,)                 # a tuple binds left to right
    assert p[2, 1].attn_out.shape == (d,)                    # attribute access binds the module
    assert p[-1].logits.shape == p[-1]["logits"].shape == (fm.vocab_size,)   # last-layer sugar
    assert p[:][:].resid_post.shape == (n, L, d)
    assert p[[0, 2]][1].mlp_out.shape == (2, d)
    la = fm.spec.layers_with("attn_z")[0]
    assert p[3][la].attn_z.shape == (fm.spec.n_heads, fm.spec.head_dim)
    if fm.spec.layers_with("mlp_act"):
        lm = fm.spec.layers_with("mlp_act")[:2]
        assert p[3][lm].mlp_act.shape == (len(lm), fm.spec.intermediate_size)


def test_misplaced_keys_fail_where_written(fm):
    p = fm.prompt("one two three four")
    with pytest.raises(KeyError):
        p[1]["resid_post"]                    # the module before the layer
    with pytest.raises(KeyError):
        p[1][2][3]                            # the third axis is the module, by name
    with pytest.raises(KeyError):
        p[1][0]["logits"]                     # logits exist only at the last layer
    with pytest.raises(KeyError):
        p[1][fm.n_layers]                     # a layer the model does not have


def test_an_index_of_an_activation_is_a_place_when_it_names_one(fm):
    d = fm.d_model
    p = fm.prompt("one two three four five six")
    x = p[:, 1:3].resid_post                                  # (T, 2, d)

    def place(t):
        loc = t._loc
        return (loc.tokens, loc.layers, loc.cols, tuple(t.shape))

    assert place(x[2]) == (ir.Index(2), ir.Slice(1, 3), None, (2, d))
    assert place(x[-1]) == (ir.Index(len(p) - 1), ir.Slice(1, 3), None, (2, d))
    assert place(x[1:3]) == (ir.Slice(1, 3), ir.Slice(1, 3), None, (2, 2, d))
    assert place(x[::2]) == (ir.Items([0, 2, 4]), ir.Slice(1, 3), None, (3, 2, d))
    # A list of distinct tokens or layers is still a place: selectors stay symbolic.
    assert place(x[[0, 2]]) == (ir.Items([0, 2]), ir.Slice(1, 3), None, (2, 2, d))
    assert place(x[1:5][[3, 0]]) == (ir.Items([4, 1]), ir.Slice(1, 3), None, (2, 2, d))   # composed
    assert place(x[:, [1, 0]]) == (ir.Slice(0, len(p)), ir.Items([2, 1]), None, (len(p), 2, d))
    assert x[[0, 0]]._loc is None                                 # a repeat is not a selection: a value
    assert place(x[:, 0]) == (ir.Slice(0, len(p)), ir.Index(1), None, (len(p), d))
    assert place(x[..., :8]) == (ir.Slice(0, len(p)), ir.Slice(1, 3), (0, 8), (len(p), 2, 8))
    assert place(x[2, 1, 4:6]) == (ir.Index(2), ir.Index(2), (4, 6), (2,))
    assert place(p[1:4][1].resid_post[1:]) == (ir.Slice(2, 4), ir.Index(1), None, (2, d))   # composed
    la, H, hd = fm.spec.layers_with("attn_z")[0], fm.spec.n_heads, fm.spec.head_dim
    z = p[:, la].attn_z                                        # (T, heads, head_dim)
    assert (z[:, 1]._loc.cols, tuple(z[:, 1].shape)) == ((hd, 2 * hd), (len(p), hd))
    assert (z[:, 1:3]._loc.cols, tuple(z[:, 1:3].shape)) == ((hd, 3 * hd), (len(p), 2, hd))
    assert (z[2, 1, :4]._loc.cols, tuple(z[2, 1, :4].shape)) == ((hd, hd + 4), (4,))
    # Not places: the value is indexed (and the shape is torch's); x[..., 3] and
    # x[None] are views of the activation (they write through), not places.
    assert x[..., 3]._view is not None and x[None]._view is not None and x[[0, 0]]._view is None
    for value, shape in ((x[..., 3], (len(p), 2)), (x[None], (1, len(p), 2, d)),
                         (x[[0, 1], [0, 1]], (2, d)), (z[..., :4], (len(p), H, 4))):
        assert isinstance(value, witt.ActivationRef) and value._loc is None and tuple(value.shape) == shape
    with pytest.raises(IndexError):
        x[len(p)]
    with pytest.raises(IndexError):
        x[0, 0, 0, 0]


def test_a_view_edits_the_prompt_and_the_tensor_it_came_from(fm):
    d = fm.d_model
    p = fm.prompt("one two three four five six")
    x = p[:, 1].resid_post
    before = x.cpu().clone()
    row = x[2]
    row += torch.ones(d)                       # through the view
    x[4, :3] = 0.0                             # through an index of the tensor
    x[[0, 5]].zero_()                          # through a list of tokens: still a place
    want = before.clone()
    want[2] += 1
    want[4, :3] = 0
    want[[0, 5]] = 0
    assert [pt.op for pt in p._ir_prompt.patches] == ["add", "set", "scale"]
    assert p._ir_prompt.patches[-1].region.tokens == ir.Items([0, 5])
    assert torch.allclose(x.cpu(), want, atol=1e-5) and torch.allclose(row.cpu(), want[2], atol=1e-5)
    assert x._loc.version == row._loc.version == p.version == 3


def test_recording_gives_shapes_structures_and_plain_results(fm):
    p = fm.prompt("one two three four")
    h, v = p[:, 1].resid_post, torch.randn(fm.d_model)
    y = torch.cosine_similarity(h, v, dim=-1)
    assert isinstance(y, witt.ActivationRef) and y.shape == (len(p),) and y._value is None
    assert isinstance(y._node, ir.Apply) and y._node.fn is torch.cosine_similarity
    assert y._node.args[0] is h._node and isinstance(y._node.args[1], ir.Const)
    top = (h * 2).topk(3)                                        # several results: the same structure
    assert type(top) is torch.return_types.topk and top.values.shape == top.indices.shape == (len(p), 3)
    assert top.indices.dtype == torch.int64 and top.values._node.fn.__name__ == "getitem"
    assert torch.numel(h) == len(p) * fm.d_model                 # a plain result: returned as it is
    picked = (h + 1)[h > 0]                                      # its shape depends on the numbers: made now
    assert type(picked) is torch.Tensor and picked.dim() == 1
    assert h[h > 0]._value is not None                           # so here; a ref, for h[h > 0] += 1 to edit h
    with pytest.raises(RuntimeError):
        h + torch.zeros(5)                                       # a shape error, on this line
    other = witt.load(fm.path, engine=fm.engine, dtype=fm.dtype, device=fm.device)
    with pytest.raises(ValueError, match="two different models"):
        h + other.prompt("one two three four")[:, 1].resid_post


def test_shapes_unknown_until_the_run(fm):
    d = fm.d_model
    p = fm.prompt("one two three")
    with pytest.raises(witt.CompileError, match="read them in the generation"):
        p[witt.GEN][1].resid_post.shape       # positions only a generation computes
    assert p[witt.ALL][1].resid_post.shape == (len(p), d)   # a prompt's read: its own positions
    g = p.generate(4)
    assert g[:][1].resid_post.shape == (3, d)        # max_new_tokens - 1 positions are computed
    assert g[-1][1].resid_post.shape == (d,)


def test_prompt_token_selectors(fm):
    p = fm.prompt("one two three four five")
    n = len(p)
    assert p._token_selector(witt.GEN) == ir.Slice(n, None)
    assert p._token_selector(witt.ALL) == ir.Slice(0, None)
    assert p._token_selector(slice(-2, None)) == ir.Slice(n - 2, n)
    assert p._token_selector(slice(None, None)) == ir.Slice(0, n)
    assert p._token_selector(slice(3, 1)) == ir.Slice(3, 3)
    assert p._token_selector(-1) == ir.Index(-1)
    assert p._token_selector([0, 2]) == ir.Items([0, 2])
    assert p._token_selector(witt.Span(1, 3)) == ir.Slice(1, 3)
    assert p._token_selector(witt.Span(1, 3)[-1]) == ir.Index(2)
    with pytest.raises(ValueError):
        p._token_selector(slice(0, 4, 2))
