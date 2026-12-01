"""An activation is a tensor: what a PyTorch user can do with one without
knowing the framework (docs/guide.md §2-3). Each test is one promise:

* it is a ``torch.Tensor``, with its shape known before anything runs;
* every torch operation works on it, and gives what it gives on the numbers;
* looking at it computes it, once;
* pure operations never edit; in-place operations edit the prompt, as they
  edit a tensor's memory;
* common reductions run where the activation lives, with the same result.
"""
import copy
import io
import pickle

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import witt
from conftest import at, random_sae


@pytest.fixture()
def p(fm):
    return fm.prompt("The Eiffel Tower is in the city of")


@pytest.fixture()
def calls(fm):
    """Backend calls made during the test."""
    made, real = [], fm.executor.forward.execute

    def counting(reqs, **kw):
        made.append(len(reqs))
        return real(reqs, **kw)

    fm.executor.forward.execute = counting
    yield made
    fm.executor.forward.execute = real


def ops(prompt):
    return [x.op for x in prompt._ir_prompt.patches]


# -- one type at every depth; with its module bound, used as a tensor ---------------------

def test_every_depth_of_the_hierarchy_is_an_activation_ref(fm, p, calls):
    """prompt -> tokens -> layers -> module: each step is the same type, a view
    one axis narrower; the prompt is the root."""
    steps = [p, p[3], p[3][1], p[3][1].resid_post, p[3][1].resid_post[:8]]
    assert all(isinstance(s, witt.ActivationRef) for s in steps)
    assert [s.depth for s in steps] == [0, 1, 2, 3, 3] and (p[3][1].resid_post * 2).depth is None
    assert type(p[3]) is type(p[3][1]) is type(p[3][1].resid_post) is witt.ActivationRef
    assert not isinstance(p[3][1].resid_post, torch.Tensor)         # witt's own type, used as a tensor
    assert p[3, 1].resid_post.shape == p[3][1]["resid_post"].shape == p[3, 1, "resid_post"].shape == (fm.d_model,)
    prefix = p[3][1]                                                # a reusable prefix
    assert prefix.mlp_out.shape == prefix.resid_mid.shape == (fm.d_model,)
    assert len(p) == len(p.token_ids) and len(list(p)) == len(p) and list(p)[2].depth == 1
    g = fm.prompts(["One two three", "Four five six"])
    assert isinstance(g, witt.ActivationRef) and g.depth == -1 and g[0].depth == 0
    assert [g[:].depth, g[:][-1].depth, g[:][-1][1].depth, g[:][-1][1].resid_post.depth] == [0, 1, 2, 3]
    gen = p.generate(3)
    assert isinstance(gen, witt.ActivationRef) and gen.depth == 0 and gen[0][1].resid_post.depth == 3
    edit_only = p[witt.GEN][1].resid_post                           # a place with no value yet
    assert type(edit_only) is witt.ActivationRef and edit_only.depth == 3
    assert calls == []                                              # addressing runs nothing


def test_an_address_has_no_value_until_its_module_is_bound(fm, p):
    for address in (p, p[3], p[3][1], fm.prompts(["a b", "c d"])[:][-1]):
        for use in (lambda a: a + 1, lambda a: torch.add(a, 1), lambda a: a.shape, lambda a: float(a),
                    lambda a: torch.stack([a, a]), lambda a: 1.0 * a, lambda a: p[3][1].resid_post + a):
            with pytest.raises(TypeError, match="names no module"):
                use(address)
        assert address == address and address != p[5] and bool(address) and hash(address)
    with pytest.raises(AttributeError, match="tokens and a layer"):
        p.resid_post
    with pytest.raises(witt.SiteError):
        p[3].resid_post                                             # a layer first
    with pytest.raises(witt.SiteError):
        p[3][1].no_such_module
    with pytest.raises(TypeError, match="names no module"):
        p[-1][1].resid_post = p[3][1]                               # nor is one a value to assign
    assert "resid_post" in dir(p[3][1]) and "norm" in dir(p[3][1].resid_post)
    assert not hasattr(p[3][1], "keys") and getattr(p[3], "keys", None) is None    # a probe, not an error
    assert copy.copy(p[3][1]) is not None and copy.copy(p) is p


def test_operators_are_the_torch_functions_a_tensor_reports(fm):
    """``x + y`` on a ref is recorded as what ``x + y`` on a tensor reports to
    ``__torch_function__``, so one rule covers the operator and the function."""
    from witt.frontend import ref

    class Seen(Exception):
        pass

    class Probe(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            raise Seen(func)

    probe = torch.ones(2, 2).as_subclass(Probe)
    for name, torch_name in ref._OPERATORS.items():
        if name in ref._AUGMENTED:
            continue                                                # in place: handled by name
        unary = name in ("__neg__", "__pos__", "__abs__", "__invert__")
        with pytest.raises(Seen) as seen:
            getattr(torch.Tensor, name)(probe, *(() if unary else (torch.ones(2, 2),)))
        assert seen.value.args[0] is getattr(torch.Tensor, torch_name), name


def test_an_activation_is_used_as_a_tensor_with_its_shape_known(fm, p, calls):
    h = p[:, 1].resid_post
    assert isinstance(h, witt.ActivationRef)
    assert h.shape == (len(p), fm.d_model) and h.size(0) == len(p) and h.size() == h.shape
    assert h.dtype == fm.dtype and h.device == torch.device("cpu") and h.is_floating_point()
    assert (h.ndim, h.dim(), len(h), h.numel()) == (2, 2, len(p), len(p) * fm.d_model)
    assert (h + 1).shape == h.shape and h.norm(dim=-1).shape == (len(p),) and h.T.shape == h.shape[::-1]
    assert h.mean().dim() == 0 and h.float().dtype == torch.float32 and h.to(torch.float64).dtype == torch.float64
    assert torch.zeros_like(h).shape == h.shape and type(torch.zeros_like(h)) is torch.Tensor
    assert [r.shape for r in h] == [(fm.d_model,)] * len(p)        # iterating gives rows
    assert calls == []                                             # none of this ran the model


def test_looking_at_a_value_computes_it_once(fm, calls):
    p = fm.prompt("Looking at a value computes it, in a prompt of its own")   # no captures shared yet
    h = p[-1][1].resid_post
    n = h.norm()
    assert calls == []
    x = float(n)
    assert calls == [1]
    assert n.item() == x and f"{n:.3f}" == f"{x:.3f}" and bool(n > 0) and repr(n) == repr(n.cpu())
    assert calls == [1]                                            # kept: no second run
    value = h.cpu()
    assert type(value) is torch.Tensor and value.shape == (fm.d_model,)
    assert h.tolist() == value.tolist() and np.asarray(h).shape == (fm.d_model,)
    assert torch.equal(h.to("cpu"), value) and h.numpy().shape == (fm.d_model,)
    assert float(value.norm()) == pytest.approx(x, rel=1e-5)
    assert [10, 20, 30][(h.argmax() * 0 + 2)] == 30                # an index, like any 0-d integer tensor
    assert len(calls) <= 3


def test_every_torch_operation_gives_what_it_gives_on_the_numbers(fm, p):
    l = at(fm.spec, 0.5)
    h, d = p[:, l].resid_post, fm.d_model
    x = h.cpu().float()
    g = torch.Generator().manual_seed(0)
    v, W = torch.randn(d, generator=g), torch.randn(4, d, generator=g)
    probe = torch.nn.Linear(d, 3)
    cases = {
        "operators": (lambda t: (t * 2 - 1) / 3 + t ** 2),
        "reflected": (lambda t: 1 - t + v * t),
        "function": (lambda t: torch.cosine_similarity(t, v, dim=-1)),
        "method": (lambda t: t.norm(dim=-1)),
        "nn.functional": (lambda t: F.softmax(t.float(), dim=-1)),
        "module": (lambda t: probe(t.float())),
        "einsum": (lambda t: torch.einsum("td,kd->tk", t.float(), W)),
        "index": (lambda t: t[1:3, ::2]),
        "stack": (lambda t: torch.stack([t[0], t[-1]]).sum(0)),
        "where": (lambda t: torch.where(t > 0, t, torch.zeros(()))),
        "comparison": (lambda t: (t == t.max()).sum()),
        "several results": (lambda t: t.sort(dim=-1).values[:, :3]),
        "property": (lambda t: t.T @ t),
        "data-dependent": (lambda t: t[t > 0].sum()),
    }
    for name, f in cases.items():
        got, want = f(h), f(x)
        assert torch.allclose(torch.as_tensor(got).float().cpu(), want.float(), atol=1e-4, rtol=1e-4), name
    assert isinstance(h[1:3, ::2], witt.ActivationRef) and type(h[h > 0]) is torch.Tensor   # computed at once
    assert (h == 3).dtype == torch.bool                             # elementwise, as in torch


def test_third_party_and_c_level_code_take_a_ref(fm, p):
    h = p[:, 1].resid_post
    x = h.cpu()
    einops = pytest.importorskip("einops")
    assert torch.equal(einops.rearrange(h, "t d -> d t").cpu(), x.T)
    assert torch.equal(torch.tensor(h), x) and torch.equal(torch.as_tensor(h, dtype=torch.float64), x.double())
    assert torch.equal(pickle.loads(pickle.dumps(h)), x) and copy.deepcopy(h) is h
    buffer = io.BytesIO()
    torch.save({"h": h}, buffer)
    buffer.seek(0)
    assert torch.equal(torch.load(buffer)["h"], x)
    assert np.allclose(np.float64(2.0) * h, 2 * x.numpy())
    n = h.norm()
    assert torch.stack([n, n]).tolist() == [float(n)] * 2 and np.array([n, n]).tolist() == [float(n)] * 2
    assert torch.full((2,), float(n))[1] == n.cpu() and torch.from_dlpack(h).shape == h.shape
    assert h.is_leaf and not h.requires_grad and h.grad_fn is None  # as torch: no grad, a leaf
    plain = torch.zeros_like(x)
    plain += h                                                      # a plain tensor, changed in place
    plain[0] = h[1]
    assert torch.equal(plain[1:], x[1:]) and torch.equal(plain[0], x[1])


# -- pure operations never edit; in-place operations do ---------------------------------

def test_pure_operations_never_edit(fm, p):
    h, v = p[-1][1].resid_post, torch.ones(fm.d_model)
    h.add(v), h + v, h.mul(2), h.clamp(min=0), h.sub(v), h.masked_fill(h > 0, 0.0), h.clone().add_(v)
    y = h * 2
    y += 1                                                          # a computed value: its own
    y[0] = 5.0
    assert p.version == 0


def test_in_place_operations_are_edits(fm, p):
    d, l = fm.d_model, at(fm.spec, 0.5)
    v = torch.randn(d, generator=torch.Generator().manual_seed(1))
    before = p[:, l].resid_post.cpu().clone()
    h = p[:, l].resid_post
    h += v                                                          # every form of in-place
    h.add_(v, alpha=2)
    h -= v
    h *= 0.5
    h /= 2
    h.mul_(2.0)
    h[1] = torch.zeros(d)
    h[2].zero_()
    h[3, :4] = 1.0
    h[4].copy_(v)
    h[0].fill_(3.0)
    assert ops(p) == ["add", "add", "add", "scale", "scale", "scale", "set", "scale", "set", "set", "set"]
    want = (before + 2 * v) * 0.5
    want[1] = 0
    want[2] = 0
    want[3, :4] = 1.0
    want[4] = v
    want[0] = 3.0
    assert torch.allclose(h.cpu(), want, atol=1e-4)                 # the handle shows the edited state
    assert torch.allclose(p[:, l].resid_post.cpu(), want, atol=1e-4)
    assert p[:, l].resid_post.add_(v) is not None and p.version == 12


def test_any_in_place_method_is_an_edit_of_the_current_value(fm, p):
    l = at(fm.spec, 0.5)
    before = p[:, l].resid_post.cpu().clone()
    h = p[:, l].resid_post
    h.clamp_(min=-0.05, max=0.05)                                   # x' = f(x): a set reading x
    h[h > 0.04] = 0.0                                               # a computed index
    h.mul_(torch.full((before.shape[-1],), 2.0))                    # by a tensor, not a number
    assert ops(p) == ["set", "set", "set"]
    want = before.clamp(-0.05, 0.05)
    want[want > 0.04] = 0.0
    assert torch.allclose(h.cpu(), want * 2, atol=1e-5)
    q = fm.prompt("Once upon a time")
    x = q[:, l].resid_post
    x.normal_(generator=torch.Generator().manual_seed(0))           # a fill: made once, then set
    assert ops(q) == ["set"] and torch.equal(x.cpu(), q[:, l].resid_post.cpu())
    with pytest.raises(TypeError, match="shape"):
        h.unsqueeze_(0)                                             # a lazy tensor keeps its shape


def test_a_tensor_read_before_an_edit_keeps_its_value(fm, p):
    l = at(fm.spec, 0.5)
    held = p[-1][l].resid_post                                      # as if computed at this line
    doubled = held * 2
    old = held.cpu().clone()
    p[-1][l].resid_post += torch.ones(fm.d_model)
    assert torch.equal(held.cpu(), old) and torch.allclose(doubled.cpu(), old * 2)
    assert torch.allclose(p[-1][l].resid_post.cpu(), old + 1, atol=1e-5)
    p[-1][l].resid_post = held                                      # put the earlier value back
    assert ops(p) == ["add", "set"] and torch.allclose(p[-1][l].resid_post.cpu(), old, atol=1e-5)


def test_positions_a_generation_will_produce_can_only_be_edited(fm, p):
    d, l = fm.d_model, at(fm.spec, 0.5)
    gen = p[witt.GEN][l].resid_post
    gen += torch.ones(d)
    gen *= 0.5
    gen.zero_()
    gen.project_out_(torch.randn(d))
    p[witt.GEN][l].resid_post = torch.zeros(d)
    assert ops(p) == ["add", "scale", "scale", "project_out", "set"]
    with pytest.raises(witt.CompileError, match="through the generation"):
        gen.norm()
    with pytest.raises(TypeError, match="activation's own value"):
        gen.clamp_(max=1.0)
    with pytest.raises(TypeError, match="activation's own value"):
        p[witt.ALL][l].resid_post.clamp_(max=1.0)                   # its prompt part is readable, though
    assert p[witt.ALL][l].resid_post.shape == (len(p), d) and p.version == 5


# -- reductions where the activation lives ------------------------------------------------

def test_reductions_run_on_the_device_and_agree_with_torch(fm, p):
    l, d = at(fm.spec, 0.5), fm.d_model
    g = torch.Generator().manual_seed(2)
    u, B = torch.randn(d, generator=g), torch.randn(3, d, generator=g)
    ids = [5, 17, 300]
    sae = random_sae(d, g)
    h, z = p[:, l].resid_post, p[:].logits
    x, logits = h.cpu().float(), z.cpu().float()
    cases = {                                    # name: (lazy, on the numbers, the reduction planned)
        "matmul 1-D": (h @ u, x @ u, "project"),
        "matmul 2-D": (h @ B.T, x @ B.T, "project"),
        "linear": (F.linear(h, B), F.linear(x, B), "project"),
        "after a cast": (h.float() @ u, x @ u, "project"),
        "gather": (z[..., ids], logits[..., ids], "gather"),
        "one entry": (p[-1].logits[7], logits[-1, 7], "gather"),
        "index_select": (z.index_select(-1, torch.tensor(ids)), logits[..., ids], "gather"),
        "features": (h[..., [3, 9]], x[..., [3, 9]], "gather"),
        "logprob": (z.log_softmax(-1)[..., ids], logits.log_softmax(-1)[..., ids], "logprob"),
        "F.log_softmax": (F.log_softmax(z, dim=-1)[:, ids], logits.log_softmax(-1)[:, ids], "logprob"),
        "softmax": (z.softmax(-1)[..., ids], logits.softmax(-1)[..., ids], "logprob"),
        "topk": (z.topk(4).values, logits.topk(4).values, "topk4"),
        "argmax": (z.argmax(-1), logits.argmax(-1), "topk1"),
        "max": (z.max(dim=-1).values, logits.max(-1).values, "topk1"),
        "lens": (p[:, -1].resid_post.lens().log_softmax(-1)[..., ids],
                 logits.log_softmax(-1)[..., ids], "lens>logprob"),
        "sae": (sae.encode(h)[..., [3, 7]], sae.encode(x)[..., [3, 7]], "features"),
    }
    for name, (lazy, want, planned) in cases.items():
        assert isinstance(lazy, witt.ActivationRef) and lazy.shape == want.shape, name
        got = witt.compute(lazy)
        captures = [k[3].describe() for st in fm.last.plan.states.values() for k in st.captures if k[3]]
        assert captures == [planned], (name, captures)           # only the reduction left the device
        assert got.dtype == want.dtype or name in ("gather", "one entry", "index_select", "features", "topk", "max"), name
        assert torch.allclose(got.float(), want.float(), atol=2e-4, rtol=1e-4), name
    # What no rule covers is still right: computed from the whole activation.
    odd = witt.compute(h[:, ::2] @ u[::2])
    assert torch.allclose(odd, x[:, ::2] @ u[::2], atol=1e-4)
    w = torch.randn(d, requires_grad=True)
    (h @ w).sum().backward()                                        # a trainable probe: on the graph
    assert w.grad is not None and torch.allclose(w.grad, x.sum(0), atol=1e-3)


def test_a_group_is_reduced_member_by_member(fm):
    gr = fm.prompts(["The capital of France is", "The capital of Italy is a city", "Hi"])
    u = torch.randn(fm.d_model, generator=torch.Generator().manual_seed(3))
    last = gr[:][-1][1].resid_post
    x, logits = last.cpu().float(), gr[:][-1].logits.cpu().float()
    cases = {
        "project": (last @ u, x @ u, "project"),
        "logprob": (gr[:][-1].logits.log_softmax(-1)[..., [4, 9]], logits.log_softmax(-1)[..., [4, 9]], "logprob"),
        "gather": (gr[:][-1].logits[:, [4, 9]], logits[:, [4, 9]], "gather"),
        "argmax": (gr[:][-1].logits.argmax(-1), logits.argmax(-1), "topk1"),
    }
    for name, (lazy, want, planned) in cases.items():
        got = witt.compute(lazy)
        captures = {k[3].describe() for st in fm.last.plan.states.values() for k in st.captures if k[3]}
        assert captures == {planned} and len(fm.last.plan.states) == 3, name
        assert torch.allclose(got.float(), want.float(), atol=2e-4), name
    assert isinstance(last[0], witt.ActivationRef) and last[0].shape == (fm.d_model,)   # a member: its own place
    assert torch.allclose((last * 2).cpu(), x * 2, atol=1e-5)                    # any other op: on the stack


def test_a_value_accumulated_in_a_loop_is_computed(fm, p):
    """As with tensors: total = total + x, as many times as the loop runs."""
    x = p[-1][1].resid_post
    total = 0
    for i in range(3000):
        total = total + x[i % 4]
    want = sum(750 * float(v) for v in x.cpu()[:4])
    assert float(total) == pytest.approx(want, rel=1e-4)
    terms = [x[i % 4] * i for i in range(500)]
    assert float(sum(terms)) == pytest.approx(float(torch.stack(terms).sum()), rel=1e-4)
    del total, terms                                                # a deep graph is freed without recursion


def test_tensors_made_in_inference_mode_are_values_too(fm, p):
    """They keep no version counter: used as they are, without the in-place check."""
    with torch.inference_mode():
        v, u = torch.ones(fm.d_model), torch.randn(fm.d_model)
    before = p[-1][1].resid_post.cpu().clone()
    p[-1][1].resid_post += v
    x = p[-1][1].resid_post
    assert torch.allclose(x.cpu(), before + 1, atol=1e-5)
    assert torch.allclose((x @ u).cpu(), (before + 1) @ u, atol=1e-4)
    assert torch.allclose((x * u).sum().cpu(), ((before + 1) * u).sum(), atol=1e-4)


def test_a_tensor_changed_in_place_after_it_was_used_is_reported(fm, p):
    """The code behaves as if each line had run: an edit uses its value as it
    was. witt computes later, so a later in-place change is an error, not a
    silently different result; a parameter (requires grad) is read live."""
    v = torch.ones(fm.d_model)
    p[-1][1].resid_post += v
    v += 1                                                          # after the edit was written
    with pytest.raises(witt.CompileError, match="modified in place"):
        p[-1].logits.cpu()
    q, u = fm.prompt("Once upon a time"), torch.ones(fm.d_model)
    y = q[-1][1].resid_post @ u                                     # a reduction on the device
    u.mul_(2)
    with pytest.raises(witt.CompileError, match="modified in place"):
        y.cpu()
    r, w = fm.prompt("Once upon a time"), torch.zeros(fm.d_model, requires_grad=True)
    r[-1][1].resid_post += w
    a = float(r[-1].logits[3])
    with torch.no_grad():
        w += 1.0                                                    # an optimizer's step
    b = float(r[-1].logits[3])                                      # recomputed with w as it is now
    fresh = fm.prompt("Once upon a time")
    fresh[-1][1].resid_post += torch.ones(fm.d_model)
    assert a != b and b == pytest.approx(float(fresh[-1].logits[3]), abs=1e-4)


def test_a_computed_value_is_the_tensor_it_holds(fm, p):
    """Once computed, a value (not an activation) behaves as the plain tensor
    it holds: in place it changes; made trainable, it is that tensor, which an
    optimizer steps."""
    h = p[-1][1].resid_post
    x = h.clone()
    held = x.cpu()                                                  # the tensor itself, as torch's cpu()
    x.add_(1.0)
    x[0] = 5.0
    assert held[0] == 5.0 and torch.allclose(held[1:], h.cpu()[1:] + 1) and p.version == 0
    y = x * 2                                                       # uses x as it is now
    assert torch.allclose(y.cpu(), held * 2)
    v = h.clone().detach().requires_grad_()                         # a trainable start at h's value
    assert type(v) is torch.Tensor and v.requires_grad and v.is_leaf and v.grad is None
    w = torch.nn.Parameter(p[-1][2].resid_post.cpu())
    assert isinstance(w, torch.nn.Parameter) and w.is_leaf and w.requires_grad
    start = w.detach().cpu().clone()
    opt = torch.optim.SGD([v, w], lr=0.5)
    q = fm.prompt("Once upon a time")
    q[-1][1].resid_post += v
    loss = -q[-1].logits.log_softmax(-1)[3] + (w ** 2).sum()
    loss.backward()
    assert v.grad is not None and v.grad.shape == (fm.d_model,) and torch.allclose(w.grad, 2 * start)
    opt.step()
    assert torch.allclose(w.detach().cpu(), start - 0.5 * 2 * start)  # stepped in place
    (gv,) = torch.autograd.grad(-q[-1].logits.log_softmax(-1)[3], v)   # a leaf input, read live
    assert gv.shape == (fm.d_model,)
    with pytest.raises(RuntimeError, match="not a leaf"):
        h.requires_grad_()                                          # an activation is not one


def test_torch_rules_at_the_line(fm, p):
    """What torch refuses at a line is refused there; what it accepts, accepted."""
    h = p[:, 1].resid_post
    x = h.cpu()
    with pytest.raises(RuntimeError, match="view"):
        h.T.view(-1)                                                # not contiguous: as torch, now
    assert torch.equal(h.T.reshape(-1).cpu(), x.T.reshape(-1)) and not h.T.is_contiguous()
    assert h.T.stride() == x.T.stride()
    for bad in (torch.tensor([0.5]), h.norm()):
        with pytest.raises(IndexError):
            h[bad]                                                  # a float index: IndexError, as torch
    assert torch.equal(h[..., ...].cpu(), x[..., ...])
    out = torch.empty(len(p), fm.d_model)
    torch.add(h, 1.0, out=out)                                      # into a plain tensor: computed now
    assert torch.allclose(out, x + 1)
    q = fm.prompt("The Eiffel Tower is in the city of")
    torch.mul(q[:, 1].resid_post, 0.0, out=q[:, 1].resid_post)      # into an activation: an edit
    assert q.version == 1 and float(q[:, 1].resid_post.abs().max()) == 0.0
    with pytest.warns(UserWarning, match="autocast"):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            h @ torch.randn(fm.d_model, 4)


def test_shapes_are_inferred_once_per_shape(fm, p, monkeypatch):
    """A sweep repeats the same few operations: their shapes are memoized."""
    from witt.frontend import ref as tensor
    h = p[:, 1].resid_post
    v = torch.randn(fm.d_model)
    torch.cosine_similarity(h, v, dim=-1)                           # the first of its kind
    runs = []
    real = torch.cosine_similarity

    def counted(*a, **k):
        runs.append(1)
        return real(*a, **k)

    before = len(tensor._SHAPES)
    for _ in range(50):
        torch.cosine_similarity(fm.prompt("Another prompt of the same size, here")[:, 1].resid_post, v, dim=-1)
    assert len(tensor._SHAPES) <= before + 1                        # one more shape, fifty uses
    with pytest.raises(RuntimeError):
        h + torch.zeros(5)                                          # and errors are still raised here


# -- in place, exactly as torch: views, functional forms, initializers ----------------------

#: In-place statements on x = p[:, 2].resid_post: each must change the prompt (and
#: x) exactly as it changes a plain tensor, or change nothing where torch changes a copy.
IN_PLACE = [
    "x.detach().zero_()", "x.data.zero_()", "x.data += 1.0", "x.narrow(0, 1, 2).zero_()",
    "x.unbind(0)[3].zero_()", "x.T[0] = 0.0", "x.T[:, 3] = 0.0", "x.mT[0] = 1.0",
    "x.transpose(0, 1)[5] = 0.0", "x.view(-1)[:5] = 0.0", "x.reshape(10, 2, -1)[:, 1] = 1.0",
    "x.flatten()[:5] = 0.0", "x[None].zero_()", "x[..., None][3] = 2.0", "x.select(0, 3).fill_(1.0)",
    "x.diagonal().zero_()", "x.split(5)[1].zero_()", "x.chunk(2, dim=1)[0].mul_(0)",
    "x[3].view(16, 16)[0] = 0.0", "x.expand(2, 10, 256)[0, 3] = 0.0", "x.unflatten(1, (16, 16))[:, 0] = 0.0",
    "x.as_strided((5,), (1,)).zero_()", "x.contiguous().zero_()", "x.float().zero_()",
    "x.view(x.shape).zero_()", "x.detach()[3] = 0.0", "for c in x.T[:3]: c.zero_()",
    "[r.zero_() for r in x.unbind()]", "x[3].zero_()", "x[1:3] += 1.0",
    "x[[1, 2]] += 1.0", "x[x > 0] = 0.0", "x[x > 0].zero_()", "x[:, [0, 3]].zero_()",
    "F.relu(x, inplace=True)", "torch.nn.ReLU(inplace=True)(x)", "F.dropout(x, 0.0, True, inplace=True)",
    "F.leaky_relu_(x, 0.1)", "F.hardtanh_(x)", "F.threshold_(x, 0.5, 0.0)", "torch.relu_(x)",
    "torch.add(x, 1.0, out=x)", "torch.clamp(x, -1, 1, out=x)", "torch.nn.init.constant_(x, 0.5)",
    "torch.nn.init.zeros_(x)", "torch.nn.init.eye_(x)", "x.clamp_(-1, 1)", "x *= x", "x -= x.mean()",
    "x.div_(x.norm())", "x.apply_(lambda e: e * 2)", "x.masked_fill_(x < 0, 0.0)", "x.index_fill_(1, torch.tensor([0, 3]), 2.0)",
]


@pytest.mark.parametrize("stmt", IN_PLACE)
def test_in_place_as_torch_does_it(fm, stmt):
    p = fm.prompt("The Eiffel Tower is in the city of")
    x = p[:, 2].resid_post
    y = x.cpu().clone()
    env = {"torch": torch, "F": F}
    exec(stmt, {**env, "x": x})
    exec(stmt, {**env, "x": y})                                     # torch, on the numbers
    assert torch.allclose(p[:, 2].resid_post.cpu(), y, atol=1e-5)   # the prompt
    assert torch.allclose(x.cpu(), y, atol=1e-5)                    # the tensor written through


def test_scaling_by_a_zero_dim_tensor_is_the_native_scale(fm, p, calls):
    p[:, 1].resid_post.mul_(torch.tensor(0.5))
    x = p[:, 2].resid_post
    x *= torch.tensor(2.0)
    x /= torch.tensor(4)
    assert ops(p) == ["scale"] * 3 and calls == []                  # no read of the activation
    x *= torch.tensor(2.0, requires_grad=True)                      # a parameter: read when the model runs
    assert ops(p)[-1] == "set"


def test_a_group_has_its_members_logprobs(fm):
    g = fm.prompts(["One two three four", "Five six seven eight"])
    lp = g.logprob()
    assert lp.shape == (2, len(g[0]) - 1)
    assert torch.allclose(lp.cpu()[1], g[1].logprob().cpu(), atol=1e-5)


def test_witts_own_edits_say_when_they_are_given_a_value(fm, p):
    """An edit is made at a place; a value computed from one has none to edit."""
    value = p[3, 1].resid_post[5]                                   # one feature: a number, not a place
    for edit in (lambda v: v.project_out_(torch.ones(fm.d_model)), lambda v: v.block_(),
                 lambda v: v.route_(on=[0])):
        with pytest.raises(TypeError, match="applies to an activation"):
            edit(value)
    assert p.version == 0


def test_a_list_of_tokens_or_layers_still_names_the_place(fm):
    """Selectors stay symbolic (design record §3): where torch would have to
    copy, a list of distinct tokens or layers is still a view of the
    activation, and an in-place change through it edits the prompt."""
    p = fm.prompt("The Eiffel Tower is in the city of")
    x = p[:, 2].resid_post
    y = x.cpu().clone()
    picked = x[[1, 4]]
    assert picked.depth == 3 and picked.shape == (2, fm.d_model)
    picked.zero_()
    y[[1, 4]] = 0.0
    x[[2, 5]][0] = 5.0
    y[2] = 5.0
    assert torch.allclose(p[:, 2].resid_post.cpu(), y, atol=1e-5) and torch.allclose(x.cpu(), y, atol=1e-5)
    both = p[[1, 3]][[0, 2]].resid_post                             # tokens and layers, each a list
    assert both.shape == (2, 2, fm.d_model)
    both[:, 1] *= 0.0                                               # layer 2 of tokens 1 and 3
    y[[1, 3]] = 0.0
    assert torch.allclose(p[:, 2].resid_post.cpu(), y, atol=1e-5)
    assert x[[1, 1]].depth is None                                  # a token twice: no place, a value


#: Values assigned to x = p[:, 2].resid_post: each gives torch's numbers, and a·x + b
#: of the place as it is now is assigned as the edits x *= a; x += b.
ASSIGNED = {
    "x * 2": ["scale"], "2 * x": ["scale"], "x / 4": ["scale"], "-x": ["scale"],
    "0.5 * x + v": ["scale", "add"], "v + x * 3": ["scale", "add"], "x - v": ["add"],
    "v - x": ["scale", "add"], "2 - x": ["scale", "add"], "x.clone() * 3": ["scale"],
    "torch.add(x, v)": ["add"], "x.detach().float() - 1": ["add"],
    "(x + v) * 2": ["set"], "x * x": ["set"], "x / x.norm()": ["set"],
}


@pytest.mark.parametrize("expr", list(ASSIGNED))
def test_an_assignment_gives_torchs_numbers_and_a_x_plus_b_is_native(fm, expr):
    p = fm.prompt("The Eiffel Tower is in the city of")
    v = torch.randn(fm.d_model, generator=torch.Generator().manual_seed(3))
    y = p[:, 2].resid_post.cpu().clone()
    p[:, 2].resid_post = eval(expr, {"torch": torch, "x": p[:, 2].resid_post, "v": v})
    y[...] = eval(expr, {"torch": torch, "x": y.clone(), "v": v})
    assert ops(p) == ASSIGNED[expr]
    assert torch.allclose(p[:, 2].resid_post.cpu(), y, atol=1e-5)
    assert len(fm.last.plan.stages) == (2 if ASSIGNED[expr] == ["set"] else 1)   # no run to read x first


def test_an_assigned_a_x_plus_b_reaches_the_positions_a_generation_produces(fm, p):
    """x = 0.5 * x + v over every position, generated ones too, as x *= 0.5; x += v."""
    l, v = at(fm.spec, 0.5), torch.randn(fm.d_model, generator=torch.Generator().manual_seed(4))
    q = p.clone()
    p[witt.ALL][l].resid_post = 0.5 * p[witt.ALL][l].resid_post + v
    q[witt.ALL][l].resid_post *= 0.5
    q[witt.ALL][l].resid_post += v
    assert ops(p) == ops(q) == ["scale", "add"]
    assert p.generate(4).token_ids == q.generate(4).token_ids


def test_a_value_of_an_earlier_version_is_set_not_rescaled(fm, p):
    """A handle read before an edit holds the value it had then (as a copy would):
    twice it is a set of that, not a scale of the edited activation."""
    l = at(fm.spec, 0.5)
    held = p[-1][l].resid_post
    old = held.cpu().clone()
    p[-1][l].resid_post += 1.0
    p[-1][l].resid_post = held * 2
    assert ops(p) == ["add", "set"] and torch.allclose(p[-1][l].resid_post.cpu(), old * 2, atol=1e-5)


@pytest.mark.parametrize("change", ["y += v", "y.add_(v)", "y.cpu(); y += v",
                                    "y = y.detach().clone().requires_grad_()"])
def test_a_value_changed_after_it_was_made_is_assigned_as_it_is(fm, change):
    """y = x * 2, then changed (in place, once computed, made trainable): assigning y
    gives y as it is now, never the a·x it was first made as."""
    p = fm.prompt("The Eiffel Tower is in the city of")
    v = torch.randn(fm.d_model, generator=torch.Generator().manual_seed(5))
    x = p[-1][2].resid_post
    want = x.cpu().clone() * 2 + (0 if "requires_grad" in change else v)
    env = {"y": x * 2, "v": v, "torch": torch}
    exec(change, env)
    p[-1][2].resid_post = env["y"]
    assert ops(p) == (["scale", "add"] if change == "y += v" or change == "y.add_(v)" else ["set"])
    assert torch.allclose(p[-1][2].resid_post.detach().cpu(), want, atol=1e-5)


def test_random_initializers_edit_the_activation(fm):
    for init in (torch.nn.init.normal_, torch.nn.init.orthogonal_, torch.nn.init.kaiming_uniform_):
        p = fm.prompt("The Eiffel Tower is in the city of")
        x = p[:, 2].resid_post
        before = x.cpu().clone()
        init(x)
        after = p[:, 2].resid_post.cpu()
        assert p.version >= 1 and not torch.allclose(after, before) and torch.allclose(x.cpu(), after)
    q = fm.prompt("The Eiffel Tower is in the city of")
    torch.nn.init.orthogonal_(q[:, 2].resid_post)
    w = q[:, 2].resid_post.cpu()
    assert torch.allclose(w @ w.T, torch.eye(len(q)), atol=1e-4)


def test_an_in_place_change_reads_the_activation_as_it_is_now(fm, p):
    """x read before another handle's edit: a value-dependent in-place change
    through x applies to the prompt as it is, as through shared memory."""
    x = p[3][2].resid_post
    b = x.cpu().clone()
    p[3][2].resid_post += 1.0
    x.clamp_(-1, 1)
    assert torch.allclose(p[3][2].resid_post.cpu(), (b + 1).clamp(-1, 1), atol=1e-5)
    assert torch.allclose(x.cpu(), (b + 1).clamp(-1, 1), atol=1e-5)


def test_exported_numbers_are_the_callers(fm, p):
    """cpu(), numpy(), np.asarray: the model's numbers; changing them edits nothing."""
    x = p[3][2].resid_post
    before = x.cpu().clone()
    x.cpu().zero_()
    x.numpy()[:] = 0.0
    np.asarray(x)[:] = 0.0
    assert torch.equal(x.cpu(), before) and float(x.norm()) == pytest.approx(float(before.norm()))
    assert p.version == 0


def test_what_torch_refuses_is_refused_at_the_line(fm, p):
    x = p[:, 2].resid_post
    with pytest.raises(TypeError, match="can't assign a list"):
        x[3] = [1.0] * fm.d_model
    with pytest.raises(TypeError, match="numpy"):
        x[3] = np.ones(fm.d_model)
    with pytest.raises(TypeError):
        x += [1.0]
    with pytest.raises(RuntimeError, match="cast"):
        x += 1j
    with pytest.raises(NotImplementedError):
        x &= 1                                                      # bitwise on floats
    with pytest.raises(RuntimeError, match="must match|broadcast"):
        x[3] = torch.zeros(5)
    with pytest.raises(TypeError, match="shape"):
        x.t_()
    assert p.version == 0                                           # nothing was recorded


def test_mistakes_fail_at_the_line_that_makes_them(fm, p):
    with pytest.raises(witt.CompileError, match="generation"):
        p[len(p) + 5][2].resid_post.shape                           # a token past the end: not read here
    p[len(p) + 5][2].resid_post += torch.ones(fm.d_model)           # ... but edited (generated position)
    with pytest.raises(IndexError, match="before the start"):
        p[-len(p) - 1]
    with pytest.raises(TypeError):
        p.generate(8.0)
    with pytest.raises(ValueError, match="no tokens"):
        fm.prompt("")
    with pytest.raises(TypeError, match="text"):
        fm.prompt(123)
    with pytest.raises(TypeError, match="names no module"):
        p[3][2] + 1
    with pytest.raises(TypeError, match="names no module"):
        torch.stack([p[3][2]])
    with pytest.raises(AttributeError, match="tokens and a layer"):
        p.resid_post
    with pytest.raises(TypeError, match="not str"):
        p[3][2].resid_post = "abc"
