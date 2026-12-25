"""
Reductions where the activation lives.

Reading an activation moves every number it names off the device. Most
experiments want less: coordinates along a few directions, the logits of two
tokens, the five largest entries. When torch code asks an activation for one
of these, the reduction runs on the device (``witt.transforms``) and only its
result moves. Nothing new to learn: the torch call is the interface.

    h @ B.T,  F.linear(h, B)              project        coordinates along directions
    h[..., ids],  logits[ids]             gather         chosen features, chosen tokens' logits
    logits.log_softmax(-1)[..., ids]      logprob        chosen tokens' log-probabilities
    logits.softmax(-1)[..., ids]          logprob        ... their probabilities
    h.topk(k),  h.argmax(-1),  h.max(-1)  topk           the largest entries and where they are
    logits.softmax(-1).topk(k)            top_logprob    the likeliest tokens and their probabilities
    h.lens()                              lens           logits a residual stream would give
    logits.next_logprob()                 next_logprob   log-probability of each next token
    sae.encode(h)[..., ids]               features       chosen SAE features

Each rewrite returns what the plain call would (same shape and dtype, the same
numbers up to the reduction's float32 arithmetic); a call that does not fit a
rule is recorded as it is and evaluated from the whole activation. A cast, a
``detach`` or a ``clone`` in between does not hide the activation from a rule.
A prompt group's stacked tensor is reduced member by member.

``plan.describe()`` shows each capture's reduction: the way to see that a
read was rewritten.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from .. import ir
from ..core.sites import STREAM_MODULES
from ..transforms import Transform
from .ref import ActivationRef, meta, record


class Reducible:
    """A tensor that is one site's activation, read through an optional lens
    and (``post``) a softmax or an SAE: what a reduction of it would read."""

    __slots__ = ("loc", "translator", "lens", "post", "dtype")

    def __init__(self, loc, translator=None, lens: bool = False, post=None, dtype=None):
        self.loc, self.translator, self.lens, self.post, self.dtype = loc, translator, lens, post, dtype

    def but(self, **kw) -> "Reducible":
        fields = dict(translator=self.translator, lens=self.lens, post=self.post, dtype=self.dtype)
        fields.update(kw)
        return Reducible(self.loc, **fields)


def _of(t) -> Optional[Reducible]:
    if type(t) is not ActivationRef:
        return None
    if t._red is not None:
        return t._red
    loc = t._loc
    if loc is not None and len(loc.feat) == 1:
        return Reducible(loc)
    return None


def _each(t, rule):
    """A rule applied to every member of a group's stacked tensor, stacked
    again; None unless it applies to all of them."""
    from .address import stacked
    parts = [rule(m) for m in t._group]
    if any(p is None for p in parts):
        return None
    if isinstance(parts[0], tuple):                        # (values, indices): stack each
        return type(parts[0])([stacked(list(col)) for col in zip(*parts)])
    return stacked(parts)


def _read(red: Reducible, t: Transform, dtype: torch.dtype, drop_last: bool = False) -> ActivationRef:
    """The site read through ``t`` on the device: (lead..., width), or (lead...)
    for a width-1 result with ``drop_last``. A reduction that does not fit the
    site fails here, at the line that writes it."""
    loc, model = red.loc, red.loc.root._model
    spec, width = model.spec, loc.feat[0]
    full = Transform.lens(red.translator, t) if red.lens else t
    problem = _problem(full, loc.module, loc.cols, width, spec.vocab_size)
    if problem:
        raise ValueError(f"{t.kind} of {loc.label()}: {problem}")
    node: ir.Value = loc.read(full)
    shape = loc.lead + (() if drop_last else (full.width(width, spec.vocab_size),))
    if drop_last:
        node = ir.Apply(_squeeze_last, (node,))
    return ActivationRef._new(model, node, meta(shape, dtype), (loc.root,))


# A sweep asks for the same few reductions thousands of times (the logits of the
# same two tokens, per variant): each is made and checked once.

@lru_cache(maxsize=4096)
def _problem(t: Transform, module: str, cols, width: int, vocab: int) -> Optional[str]:
    return t.site_problem(module, cols) or t.check(width, vocab)


@lru_cache(maxsize=4096)
def _by_index(kind: str, idx: Tuple[int, ...]) -> Transform:
    return Transform.gather(idx) if kind == "gather" else Transform.logprob(idx)


def _squeeze_last(x: torch.Tensor) -> torch.Tensor:
    return x.squeeze(-1)


def _topk_values(x: torch.Tensor, k: int) -> torch.Tensor:
    return x[..., :k]


def _topk_indices(x: torch.Tensor, k: int) -> torch.Tensor:
    return x[..., k:].long()


def _last_dim(dim, t) -> bool:
    return isinstance(dim, int) and not isinstance(dim, bool) and dim in (-1, t.dim() - 1)


def _constant(c) -> bool:
    return isinstance(c, torch.Tensor) and not c.requires_grad


# ---------------------------------------------------------------------------
# Indexing the last axis: gather, logprob, features
# ---------------------------------------------------------------------------

def _last_axis_ints(key, t) -> Optional[Tuple[List[int], bool]]:
    """(indices, is one index) when ``key`` picks constant entries of the last
    axis and leaves every other axis whole; else None."""
    from .address import _expand, _index
    try:
        key = _expand(key, t.dim())
    except IndexError:
        return None
    if key is None or not key or any(not (type(k) is slice and k == slice(None)) for k in key[:-1]):
        return None
    k, n = key[-1], t.shape[-1]
    one = _index(k)
    if one is not None:
        idx, scalar = [one], True
    elif type(k) is slice:
        a, b, step = k.indices(n)
        if step != 1 or a >= b or (a, b) == (0, n):
            return None
        idx, scalar = list(range(a, b)), False
    elif isinstance(k, (list, tuple, range)) or (_constant(k) and k.dim() == 1
                                                 and k.dtype != torch.bool
                                                 and not k.is_floating_point()):
        idx, scalar = (k.tolist() if isinstance(k, torch.Tensor) else list(k)), False
        if not idx or any(isinstance(i, bool) or not isinstance(i, int) for i in idx):
            return None
    else:
        return None
    idx = [i + n if i < 0 else i for i in idx]
    if not all(0 <= i < n for i in idx):
        raise IndexError(f"index out of range for an axis of size {n}")
    return idx, scalar


def getitem(t: ActivationRef, key) -> Optional[ActivationRef]:
    """``t[key]`` as a reduction on the device, when the key picks constant
    entries of the last axis; None otherwise."""
    if t._group is not None:
        return None                                        # member by member (``address.group_getitem``)
    red = _of(t)
    if red is None:
        return None
    picked = _last_axis_ints(key, t)
    if picked is None:
        return None
    idx, scalar = picked
    if red.post is None:
        return _read(red, _by_index("gather", tuple(idx)), red.dtype or t.dtype, scalar)
    if red.post in ("log_softmax", "softmax"):
        out = _read(red, _by_index("logprob", tuple(idx)), torch.float32, scalar)
        return out.exp() if red.post == "softmax" else out
    return _read(red, Transform.features(red.post.encoder(idx)), torch.float32, scalar)


def _index_select(args, kwargs) -> Optional[ActivationRef]:
    if kwargs or len(args) != 3:
        return None
    t, dim, index = args
    if type(t) is not ActivationRef or not _last_dim(dim, t) or not _constant(index) or index.dim() != 1:
        return None
    out = t[..., index]
    return out if type(out) is ActivationRef and out._view is None else None


# ---------------------------------------------------------------------------
# Projections
# ---------------------------------------------------------------------------

def _project(t, basis: torch.Tensor, dtype: torch.dtype, drop_last: bool) -> Optional[ActivationRef]:
    if t._group is not None:
        return _each(t, lambda m: _project(m, basis, dtype, drop_last))
    red = _of(t)
    if red is None or red.post is not None or red.lens or basis.shape[-1] != red.loc.feat[0]:
        return None
    return _read(red, Transform.project(basis), dtype, drop_last)


def _matmul(args, kwargs) -> Optional[ActivationRef]:
    """``h @ C`` for a constant C of shape (d,) or (d, k)."""
    if kwargs or len(args) != 2:
        return None
    t, c = args
    if type(t) is not ActivationRef or not _constant(c) or c.dim() not in (1, 2) \
            or not c.is_floating_point():
        return None
    return _project(t, c.T if c.dim() == 2 else c[None], torch.promote_types(t.dtype, c.dtype),
                    c.dim() == 1)


def _linear(args, kwargs) -> Optional[ActivationRef]:
    """``F.linear(h, W, b)`` for constant W (k, d) or (d,)."""
    names = ("input", "weight", "bias")
    bound = dict(zip(names, args))
    if len(args) > 3 or set(kwargs) - set(names) or set(kwargs) & set(bound):
        return None
    bound.update(kwargs)
    t, w, b = bound.get("input"), bound.get("weight"), bound.get("bias")
    if type(t) is not ActivationRef or not _constant(w) or w.dim() not in (1, 2) or not w.is_floating_point():
        return None
    if b is not None and not _constant(b):
        return None
    out = _project(t, w if w.dim() == 2 else w[None], torch.promote_types(w.dtype, torch.float32),
                   w.dim() == 1)
    return out if out is None or b is None else out + b


# ---------------------------------------------------------------------------
# The largest entries
# ---------------------------------------------------------------------------

def _top(t, k: int) -> Optional[Tuple[ActivationRef, ActivationRef]]:
    """(values, indices) of the k largest entries of the last axis."""
    red = _of(t)
    if red is None or red.post not in (None, "softmax", "log_softmax"):
        return None
    r = _read(red, (Transform.topk if red.post is None else Transform.top_logprob)(k), torch.float32)
    lead, model, keep = red.loc.lead, red.loc.root._model, (red.loc.root,)
    values = ActivationRef._new(model, ir.Apply(_topk_values, (r._node, k)),
                         meta(lead + (k,), torch.float32 if red.post else red.dtype or t.dtype), keep)
    if red.post == "softmax":
        values = values.exp()
    indices = ActivationRef._new(model, ir.Apply(_topk_indices, (r._node, k)),
                          meta(lead + (k,), torch.int64), keep)
    return values, indices


def _topk(args, kwargs) -> Optional[tuple]:
    names = ("input", "k", "dim", "largest", "sorted")
    bound = dict(zip(names, args))
    if len(args) > 5 or set(kwargs) - set(names) or set(kwargs) & set(bound):
        return None
    bound.update(kwargs)
    t, k = bound.get("input"), bound.get("k")
    if type(t) is not ActivationRef or not isinstance(k, int) or isinstance(k, bool) \
            or not _last_dim(bound.get("dim", -1), t) or bound.get("largest", True) is not True \
            or bound.get("sorted", True) is not True:
        return None
    pair = _each(t, lambda m: _top(m, k)) if t._group is not None else _top(t, k)
    return None if pair is None else torch.return_types.topk(tuple(pair))


def _dim_keepdim(args, kwargs) -> Optional[Tuple[ActivationRef, bool]]:
    """(tensor, keepdim) of a reduction over the last axis; None otherwise."""
    names = ("input", "dim", "keepdim")
    bound = dict(zip(names, args))
    if len(args) > 3 or set(kwargs) - set(names) or set(kwargs) & set(bound):
        return None
    bound.update(kwargs)
    t = bound.get("input")
    if type(t) is not ActivationRef or not _last_dim(bound.get("dim"), t) \
            or not isinstance(bound.get("keepdim", False), bool):
        return None
    return t, bound.get("keepdim", False)


def _argmax(args, kwargs) -> Optional[ActivationRef]:
    got = _dim_keepdim(args, kwargs)
    if got is None:
        return None
    t, keepdim = got
    pair = _each(t, lambda m: _top(m, 1)) if t._group is not None else _top(t, 1)
    return None if pair is None else pair[1] if keepdim else pair[1].squeeze(-1)


def _max(args, kwargs) -> Optional[tuple]:
    got = _dim_keepdim(args, kwargs)
    if got is None:
        return None
    t, keepdim = got
    pair = _each(t, lambda m: _top(m, 1)) if t._group is not None else _top(t, 1)
    if pair is None:
        return None
    return torch.return_types.max(tuple(pair) if keepdim else (pair[0].squeeze(-1), pair[1].squeeze(-1)))


# ---------------------------------------------------------------------------
# Softmax: recorded as it is, and remembered, so that indexing it is a logprob
# ---------------------------------------------------------------------------

def _softmax(kind: str):
    def rule(args, kwargs) -> Optional[ActivationRef]:
        t = args[0] if args else kwargs.get("input")
        dim = args[1] if len(args) > 1 else kwargs.get("dim")
        extra = set(kwargs) - {"input", "dim", "_stacklevel", "dtype"}
        if type(t) is not ActivationRef or len(args) > 2 or extra or kwargs.get("dtype") is not None \
                or not _last_dim(dim, t):
            return None
        if t._group is not None:
            return _each(t, lambda m: rule((m, -1), {}))
        red = _of(t)
        if red is None or red.post is not None:
            return None
        fn = torch.log_softmax if kind == "log_softmax" else torch.softmax
        out = record(fn, (t, -1), {})
        out._red = red.but(post=kind)
        return out
    return rule


def _transparent(func):
    """A cast, a detach or a copy of an activation is still that activation to
    the rules above."""
    def rule(args, kwargs) -> Optional[ActivationRef]:
        t = args[0] if args else None
        if type(t) is not ActivationRef or t._group is not None:
            return None
        red = _of(t)
        if red is None:
            return None
        out = record(func, args, kwargs)
        if type(out) is ActivationRef and tuple(out.shape) == tuple(t.shape):
            out._red = red.but(dtype=out.dtype)
        return out
    return rule


# ---------------------------------------------------------------------------
# witt's own: lens, next_logprob, SAE features
# ---------------------------------------------------------------------------

def lens(t: ActivationRef, translator=None) -> ActivationRef:
    from .address import stacked
    if t._group is not None:
        return stacked([lens(m, translator) for m in t._group])
    loc = t._loc
    if loc is None or loc.module not in STREAM_MODULES or loc.cols is not None:
        what = "a value computed from activations" if loc is None else loc.label()
        raise TypeError(f"a lens reads the whole residual stream ({sorted(STREAM_MODULES)}), "
                        f"not {what}")
    if isinstance(translator, (tuple, list)):
        a, b = translator
        translator = torch.cat([a.float(), b.float()[None]])
    red = Reducible(loc, translator, lens=True)
    model = loc.root._model
    full = Transform.lens(translator)
    problem = full.check(loc.feat[0], model.spec.vocab_size)
    if problem:
        raise ValueError(f"lens of {loc.label()}: {problem}")
    out = ActivationRef._new(model, loc.read(full), meta(loc.lead + (model.spec.vocab_size,), model.dtype),
                      (loc.root,))
    out._red = red
    return out


def of_logits(t: ActivationRef, transform: Transform) -> ActivationRef:
    """A reduction of the next-token distribution (``transforms.OF_LOGITS``):
    of logits or a lens, one number per position. What else it is asked of is
    refused here, at the line that writes it."""
    from .address import stacked
    if t._group is not None:
        return stacked([of_logits(m, transform) for m in t._group])
    red = _of(t)
    if red is None or red.post is not None:
        raise TypeError(f"{transform.kind} reads logits (p[tokens].logits) or a lens (x.lens()), "
                        f"not a value computed from them")
    return _read(red, transform, torch.float32, drop_last=True)


def next_logprob(t: ActivationRef) -> ActivationRef:
    return of_logits(t, Transform.next_logprob())


def features(t: ActivationRef, sae) -> ActivationRef:
    """``sae.encode(t)``: every feature, computed from the whole activation
    unless it is then indexed (``[..., ids]``: only those are encoded, on the device)."""
    if tuple(t.shape[-1:]) != (sae.d,):
        raise ValueError(f"the SAE is for width {sae.d}, the activation has {tuple(t.shape[-1:])}")
    out = ActivationRef._new(t._model, ir.Apply(sae.encode, (t._node,)),
                      meta(tuple(t.shape[:-1]) + (sae.width,), torch.float32), (t,))
    red = _of(t) if t._group is None else None
    if red is not None and red.post is None and not red.lens:
        out._red = red.but(post=sae)
    return out


_RULES = {
    torch.matmul: _matmul, torch.Tensor.matmul: _matmul, torch.Tensor.__matmul__: _matmul,
    F.linear: _linear,
    torch.topk: _topk, torch.Tensor.topk: _topk,
    torch.argmax: _argmax, torch.Tensor.argmax: _argmax,
    torch.max: _max, torch.Tensor.max: _max,
    torch.index_select: _index_select, torch.Tensor.index_select: _index_select,
    torch.log_softmax: _softmax("log_softmax"), torch.Tensor.log_softmax: _softmax("log_softmax"),
    F.log_softmax: _softmax("log_softmax"),
    torch.softmax: _softmax("softmax"), torch.Tensor.softmax: _softmax("softmax"),
    F.softmax: _softmax("softmax"),
}
for _f in (torch.Tensor.float, torch.Tensor.double, torch.Tensor.half, torch.Tensor.bfloat16,
           torch.Tensor.detach, torch.Tensor.clone, torch.Tensor.contiguous, torch.Tensor.to,
           torch.Tensor.type):
    _RULES[_f] = _transparent(_f)
del _f


def rewrite(func, args, kwargs):
    """The call as a reduction on the device, or None when no rule fits."""
    rule = _RULES.get(func)
    return None if rule is None else rule(args, kwargs)
