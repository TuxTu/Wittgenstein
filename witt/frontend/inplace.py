"""
In-place changes: what a line records of an activation, and what it does to a
tensor.

A line changes the entries it names, as it would change those of a plain
tensor, and leaves every other entry to the model:

    x += v   x *= v   x.zero_()     act while the model runs, at each token and
                                    layer as it comes: ``add``, ``mul``, ``scale``
    x[...] = v   x.fill_(0.5)       the entries hold the numbers v has at this
                                    line: ``set``
    x.clamp_(0, 1)                  reads the numbers that are there now, and
                                    its result is set

``x[1:3]``, ``x[..., :8]`` and one attention head are places of their own
(``address.py``): the edit is recorded there. Any other part (one feature, a
list of heads, a mask, ``x.T[0]``, ``x.view(-1)[:5]``) has no address, and an
engine edits whole vectors. So the call is made on a plain tensor of the
activation's shape, and what it does there is the value of one edit:

    add     what it adds, 0 at the entries it does not name
    mul     its factors, 1 there
    put     what it sets, NaN there: those are left alone

The edit is as narrow as the line: the tokens and layers it names; one vector
where that says it for every token (then also for tokens to come); the features
alone, as a ``set``, where they are one run.
"""
from __future__ import annotations

import math
import operator
from typing import List, Optional, Tuple

import torch

from . import address
from . import ref as ref_module
from .ref import TENSORS, ActivationRef, deferred, meta

GETITEM = torch.Tensor.__getitem__

#: What an in-place function does to its entries, whatever numbers they hold.
_EFFECT = {
    **dict.fromkeys(("add_", "sub_", "addcmul_", "addcdiv_", "index_add_", "scatter_add_"), "add"),
    **dict.fromkeys(("mul_", "div_", "neg_", "zero_", "tril_", "triu_"), "mul"),
    **dict.fromkeys(("put", "fill_", "copy_", "masked_fill_", "index_fill_", "index_copy_", "scatter_",
                     "masked_scatter_", "fill_diagonal_"), "put"),
}
#: Those that do it entry by entry, their arguments broadcast; the others name
#: axes or count entries, and need the part in its own shape.
_ENTRYWISE = frozenset({"put", "fill_", "copy_", "masked_fill_", "add_", "sub_", "addcmul_", "addcdiv_",
                        "mul_", "div_", "neg_", "zero_"})
#: What an entry that is not named has in the value of the edit.
_LEFT = {"add": 0.0, "mul": 1.0, "put": math.nan}


def put(part, value) -> None:
    """All of a part set to ``value``, broadcast as in an assignment."""
    part[...] = value


def index(key) -> tuple:
    """``[key]`` as a step of a chain of views (``ActivationRef._view``)."""
    return GETITEM, (key,), {}, None


def effect(fn, args, kwargs) -> Optional[str]:
    """"add", "mul" or "put"; None for a function of the numbers that are there."""
    name = getattr(fn, "__name__", "")
    if name == "index_put_":
        return "add" if (*args[2:], kwargs.get("accumulate", False))[0] else "put"
    if kwargs.get("rounding_mode") is not None or kwargs.get("reduce") is not None:
        return None
    return _EFFECT.get(name)


def change(t: ActivationRef, chain, fn, args, kwargs) -> None:
    """``fn(part, *args, **kwargs)`` in place, ``part`` what ``chain`` (views and
    indices, one after the other) gives of the activation ``t``, ``fn`` a
    function whose ``effect`` is known. All of it is recorded, or nothing."""
    edits = _edits(t, chain, fn, args, kwargs)
    if edits:
        address.write(edits)
        t._advance()


def _edits(t: ActivationRef, chain, fn, args, kwargs) -> List[tuple]:
    """The edits a change is: (place, op, value, scale) each."""
    axes = None                                          # of the features named, when they are all it names
    if t._group is None:
        t, chain, axes = _addressed(t, chain)
    if not chain or _is_run(chain, fn, args, kwargs):
        edit = _whole(t._model, fn, args, kwargs)
        if edit is not None:
            return [(t, *edit)]
    if t._group is not None:
        members = _by_member(t, chain, fn, args, kwargs)
        if members is not None:
            return [e for m, steps, a, k in members for e in _edits(m, steps, fn, a, k)]
    does, call = effect(fn, args, kwargs), (chain, fn, args, kwargs)
    everywhere = (axes is not None and fn.__name__ in _ENTRYWISE
                  and all(a.dim() <= axes for a in _tensors((args, kwargs))))
    if not everywhere:                                   # what it does differs from token to token
        t._needs_value("an assignment by this index" if fn is put else fn.__name__)
    feat = _features(t)
    shape = feat if everywhere else tuple(t.shape)
    value = deferred(t._model, _made, (shape, _LEFT[does], *call), meta(shape))
    if ref_module._lazies(chain, []) or any(not r.is_floating_point()
                                            for r in ref_module._lazies((args, kwargs), [])):
        return [(t, does, value, 1.0)]                   # which entries: the run tells (a computed mask)
    if does != "put":
        named = apply(torch.zeros(shape, dtype=torch.bool), chain, torch.Tensor.fill_, (True,), {})
    else:
        named = ~(value if type(value) is not ActivationRef else
                  _made(shape, math.nan, *_mapped(call, _any_numbers))).isnan()
    if not bool(named.any()):
        return []
    if not everywhere:
        t, named, value = _narrowed(t, named, value, len(feat))
    rows = named.reshape(-1, math.prod(feat))
    if bool((rows == rows[0]).all()):                    # the same features at every token and layer
        at = rows[0].nonzero().flatten()
        a, b = int(at[0]), int(at[-1]) + 1
        if b - a == at.numel():                          # ... in one run: a place
            if b - a < rows.shape[1]:
                t, value = address.features(t, a, b), value.flatten(-len(feat))[..., a:b]
            does = "set" if does == "put" else does
    return [(t, does, _alone(value), 1.0)]


# ---------------------------------------------------------------------------
# All of a place
# ---------------------------------------------------------------------------

def _whole(model, fn, args, kwargs) -> Optional[tuple]:
    """(op, value, scale): the edit that is ``fn`` of all of a place, if one is."""
    name, v = fn.__name__, args[0] if args else None

    def of(f, *more):
        return f(v, *more) if not isinstance(v, TENSORS) else \
            deferred(model, f, (v, *more), meta(v.shape, torch.float32))
    if name in ("put", "fill_", "copy_"):
        return "set", v, 1.0
    if name in ("zero_", "neg_"):
        return "scale", None, 0.0 if name == "zero_" else -1.0
    if name in ("add_", "sub_"):
        alpha = kwargs.get("alpha", 1) * (1 if name == "add_" else -1)
        return "add", v if alpha == 1 else of(operator.mul, alpha), 1.0
    if name in ("mul_", "div_"):
        divides = name == "div_"
        if ref_module._is_scale(v) and not (divides and v == 0):
            return "scale", None, 1.0 / float(v) if divides else float(v)
        return "mul", of(_reciprocal) if divides else v, 1.0
    return None


def _reciprocal(v) -> torch.Tensor:
    return torch.reciprocal(torch.as_tensor(v, dtype=torch.float32))


# ---------------------------------------------------------------------------
# Which entries
# ---------------------------------------------------------------------------

def _addressed(t: ActivationRef, chain) -> Tuple[ActivationRef, tuple, Optional[int]]:
    """A part as far as an address says it: the place, the steps left in it, and
    how many axes the features it names have, when all that is left to say is
    which features (None otherwise, or when a run has to compute them)."""
    if not chain:
        return t, chain, len(t._loc.feat)
    found = address.within(t, chain[0][1][0]) if chain[0][0] is GETITEM else None
    if found is None:
        return t, chain, None
    (t, key), rest = found, chain[1:]
    feat = t._loc.feat
    if key is None:                                      # all the features
        return t, rest, None if rest else len(feat)
    if ref_module._lazies(key, []):                      # one of them, the run tells which
        known = all(ref_module._is_number(k) for k in key if type(k) is ActivationRef) and not rest
        return t, (index(key), *rest), torch.zeros(feat)[tuple(
            [0 if type(k) is ActivationRef else k for k in key])].dim() if known else None
    picked = torch.arange(math.prod(feat)).view(feat)[key]
    a, n = int(picked.flatten()[0]) if picked.numel() else 0, picked.numel()
    if n and torch.equal(picked.flatten(), torch.arange(a, a + n)):      # one run of them: a place
        t = address.features(t, a, a + n)
        steps = () if picked.dim() == 1 else ((_shaped, (tuple(picked.shape),), {}, None),)
    else:
        steps = (index(key),)
    return t, (*steps, *rest), None if rest else picked.dim()


def _shaped(x: torch.Tensor, shape: Tuple[int, ...]) -> torch.Tensor:
    """A run of features in the shape its index gives it: () for one feature."""
    return x.view((*x.shape[:-1], *shape))


def _is_run(chain, fn, args, kwargs) -> bool:
    """Whether the part is all of the place, in another shape that does not
    matter to this call (it is given numbers, no tensor to line up with)."""
    return (len(chain) == 1 and chain[0][0] is _shaped and fn.__name__ in _ENTRYWISE
            and all(not a.dim() for a in _tensors((args, kwargs))))


def _by_member(t: ActivationRef, chain, fn, args, kwargs) -> Optional[List[tuple]]:
    """The change of a part of a group, as one of each member's part: (member,
    steps, args, kwargs) each, row i of a value with a member axis for member
    i. None when the line does not say it member by member."""
    if fn.__name__ not in _ENTRYWISE or len(chain) > 1 or (chain and chain[0][0] is not GETITEM):
        return None
    members, key = address.pick(t._group, chain[0][1][0] if chain else ()) or (None, None)
    if members is None or ref_module._lazies(key, []):
        return None
    steps = (index(key),) if key else ()
    if type(members) is ActivationRef:
        return [(members, steps, args, kwargs)]
    loc = members[0]._loc
    if loc is None:
        return None
    try:                                                 # the axes of one member's part
        axes = torch.zeros(()).expand([n or 1 for _, n in loc.axes()])[key or ...].dim()
    except IndexError:
        return None
    if any(a.dim() > axes + 1 for a in _tensors((args, kwargs))):
        return None

    def row(i: int):
        return lambda a: a if a.dim() <= axes else a[i if a.shape[0] == len(members) else 0]
    return [(m, steps, *_mapped((args, kwargs), row(i))) for i, m in enumerate(members)]


def _narrowed(t: ActivationRef, named: torch.Tensor, value, n_feat: int):
    """The tokens and the layers (of a group, the members) that have an entry
    named, and their rows."""
    for axis in range(named.dim() - n_feat):
        hit = named.movedim(axis, 0).flatten(1).any(1)
        if not bool(hit.all()):
            at = hit.nonzero().flatten().tolist()
            run = at[-1] - at[0] + 1 == len(at)
            some = (slice(None),) * axis + (slice(at[0], at[-1] + 1) if run else at,)
            t, named, value = t[some], named[some], value[some]
    return t, named, value


def _alone(value):
    """A value without the larger tensor it was cut from: a prompt keeps its edits."""
    if type(value) is ActivationRef or value.untyped_storage().nbytes() <= value.numel() * value.itemsize:
        return value
    return value.clone()


def _features(t: ActivationRef) -> Tuple[int, ...]:
    while t._group is not None:
        t = t._group[0]
    return t._loc.feat


# ---------------------------------------------------------------------------
# The call, on a plain tensor
# ---------------------------------------------------------------------------

def _made(shape, left: float, chain, fn, args, kwargs) -> torch.Tensor:
    """What the call makes of a tensor full of ``left``."""
    given = _tensors((args, kwargs))
    if math.isnan(left) and (any(isinstance(a, float) and math.isnan(a) for a in args)
                             or any(a.is_floating_point() and bool(a.isnan().any()) for a in given)):
        raise ValueError("NaN cannot be assigned to some of an activation's features: it marks the "
                         "ones an edit leaves alone")
    device = next((a.device for a in (*given, *_tensors(chain)) if a.device.type != "cpu"), None)

    def meet(a):                                         # operands meet where the numbers are, in fp32
        return a.to(device=device or a.device, dtype=torch.float32 if a.is_floating_point() else a.dtype)
    chain, args, kwargs = _mapped((chain, args, kwargs), meet)
    return apply(torch.full(shape, left, device=device), chain, fn, args, kwargs)


def changed(t: torch.Tensor, chain, fn, args, kwargs) -> torch.Tensor:
    """``apply``, out of place."""
    return apply(t.clone(), chain, fn, args, kwargs)


def apply(t: torch.Tensor, chain, fn, args, kwargs) -> torch.Tensor:
    """``fn`` in place on the part of the plain tensor ``t`` that ``chain`` gives; ``t``."""
    if not chain:
        fn(t, *args, **kwargs)
        return t
    (func, a, k, i), rest = chain[0], chain[1:]
    part = func(t, *a, **k)
    if i is not None:
        part = part[i]
    apply(part, rest, fn, args, kwargs)
    if part.untyped_storage()._cdata != t.untyped_storage()._cdata:      # torch copies a list, a mask, a cast
        if func is GETITEM:
            t[a[0]] = part
        else:
            t.copy_(part)
    return t


def frozen(x):
    """(Nested) arguments as they are now, whatever is done to them later (but
    a parameter: it is read when the model runs)."""
    def now(a):
        if type(a) is not ActivationRef:
            return a if a.requires_grad else a.clone()
        return ActivationRef._new(a._model, ref_module._lower(a), a._m, (a,))
    return _mapped(x, now)


def _mapped(x, f):
    """(Nested) arguments with ``f`` applied to every tensor in them, plain or lazy."""
    if isinstance(x, TENSORS):
        return f(x)
    if isinstance(x, (list, tuple)) and not isinstance(x, torch.Size):
        return type(x)([_mapped(a, f) for a in x])
    if type(x) is dict:
        return {k: _mapped(v, f) for k, v in x.items()}
    return x


def _tensors(x) -> list:
    out: list = []
    _mapped(x, out.append)
    return out


def _any_numbers(a):
    """A computed operand as any tensor of its shape: its numbers do not say
    which entries a call writes."""
    return torch.zeros(a.shape, dtype=a.dtype) if type(a) is ActivationRef else a


__all__ = ["apply", "change", "changed", "effect", "frozen", "index", "put"]
