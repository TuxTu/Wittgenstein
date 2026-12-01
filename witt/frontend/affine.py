"""
Assignments that are edits where the activation lives.

In torch, ``x[...] = x * a + b`` and ``x.mul_(a).add_(b)`` change memory the
same way. At an activation the in-place form is a native edit per step
(``scale``, ``add``), applied inside the run that edits it. The assignment,
recorded as a ``set``, would need the activation's value first: one more run,
and no value at all for positions a generation will produce. So a value
recorded as a·x + b, where x is the very place it is assigned to, as it is
now, is assigned as those edits. The numbers are the same: each step rounds
to the activation's dtype, as torch rounds each operation's result.

    x = p[3][5].resid_post
    p[3][5].resid_post = x * 2            # scale 2
    p[3][5].resid_post = 0.5 * x + v      # scale 0.5, then add v
    p[3][5].resid_post = v - x            # scale -1, then add v
    p[witt.ALL][5].resid_post = p[witt.ALL][5].resid_post / 4    # generated positions too

The form is tracked through ``*``, ``/`` and unary ``-`` by a number, ``+``
and ``-`` of any value, and copies and same-dtype casts. Anything else (``x *
x``, a scale after an add, a cast that rounds) stays a ``set`` of the value.
"""
from __future__ import annotations

from typing import Optional

import torch

from .ref import ActivationRef


class Affine:
    """A value that is ``a * x + b``, x the activation at ``loc`` (the place a
    handle names, as of ``loc.version``); ``b`` a number, a tensor or None."""

    __slots__ = ("loc", "a", "b")

    def __init__(self, loc, a: float, b=None):
        self.loc, self.a, self.b = loc, a, b


def of(t) -> Optional[Affine]:
    if type(t) is not ActivationRef:
        return None
    if t._affine is not None:
        return t._affine
    if t._loc is None or t._group is not None:
        return None
    return Affine(t._loc, 1.0, None)


def steps(place: ActivationRef, value) -> Optional[list]:
    """The native edits that assign ``value`` to ``place``: (op, value, scale)
    per step, [] for none; None when the value is no affine form of the
    place as it is now."""
    f = value._affine if type(value) is ActivationRef else None
    loc = place._loc
    if f is None or loc is None or f.loc.version != loc.root.version or not f.loc.same_place(loc):
        return None
    out = [] if f.a == 1.0 else [("scale", None, f.a)]
    return out + ([] if f.b is None else [("add", f.b, 1.0)])


def _real(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _scaled(f: Optional[Affine], s: float) -> Optional[Affine]:
    """``f * s``: a scale of x alone (after an add, the rounding would differ)."""
    return None if f is None or f.b is not None else Affine(f.loc, f.a * s)


def _mul(args, kwargs, out):
    if len(args) != 2 or kwargs:
        return None
    x, y = args
    return _scaled(of(x), float(y)) if _real(y) else _scaled(of(y), float(x)) if _real(x) else None


def _div(args, kwargs, out):
    if len(args) != 2 or kwargs.get("rounding_mode") is not None or set(kwargs) - {"rounding_mode"}:
        return None
    x, y = args
    return _scaled(of(x), 1.0 / y) if _real(y) and y != 0 else None


def _neg(args, kwargs, out):
    return _scaled(of(args[0]), -1.0) if len(args) == 1 and not kwargs else None


def _sum(sign: float):
    """``x + y`` (sign 1) or ``x - y`` (sign -1), either side the place."""
    def rule(args, kwargs, out):
        if len(args) != 2 or set(kwargs) - {"alpha"} or kwargs.get("alpha", 1) != 1:
            return None
        x, y = args
        f = of(x)
        if f is not None and f.b is None:
            return Affine(f.loc, f.a, y if sign > 0 else -y)
        g = of(y)
        if g is not None and g.b is None:
            return Affine(g.loc, g.a * sign, x)
        return None
    return rule


def _rsub(args, kwargs, out):
    """``other - x`` (``ActivationRef.__rsub__(x, other)``)."""
    if len(args) != 2 or kwargs:
        return None
    f = of(args[0])
    return None if f is None or f.b is not None else Affine(f.loc, -f.a, args[1])


def _same(args, kwargs, out):
    """A copy, or a cast that keeps the dtype: the same numbers."""
    t = args[0] if args else None
    return of(t) if type(t) is ActivationRef and out.dtype == t.dtype and out.shape == t.shape else None


RULES = {
    torch.mul: _mul, torch.Tensor.mul: _mul, torch.multiply: _mul, torch.Tensor.multiply: _mul,
    torch.div: _div, torch.Tensor.div: _div, torch.true_divide: _div, torch.Tensor.true_divide: _div,
    torch.neg: _neg, torch.Tensor.neg: _neg, torch.negative: _neg, torch.Tensor.negative: _neg,
    torch.add: _sum(1.0), torch.Tensor.add: _sum(1.0),
    torch.sub: _sum(-1.0), torch.Tensor.sub: _sum(-1.0),
    torch.subtract: _sum(-1.0), torch.Tensor.subtract: _sum(-1.0),
    torch.Tensor.__rsub__: _rsub,
}
for _f in (torch.Tensor.clone, torch.Tensor.detach, torch.Tensor.contiguous, torch.Tensor.to,
           torch.Tensor.float, torch.Tensor.double, torch.Tensor.half, torch.Tensor.bfloat16,
           torch.Tensor.type):
    RULES[_f] = _same
del _f
