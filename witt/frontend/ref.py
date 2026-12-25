"""
The ActivationRef: one type for the whole hierarchy of a model's hidden states.

The hidden states of a run are one large tensor, addressed
``prompt -> tokens -> layers -> module`` (design record §1-§3). An
``ActivationRef`` is a view into it at any depth; it holds no numbers:

    p = m.prompt("The Eiffel Tower is in")    # depth 0: the root (``roots.py``)
    p[-1]                                     # depth 1: tokens bound
    p[-1][20]                                 # depth 2: layers bound; a reusable prefix
    h = p[-1][20].resid_post                  # depth 3: the module bound: used as a tensor

Each ``[]`` binds the next axis (``address.py``). With the module bound, the
ref is used like a ``torch.Tensor``: it has a shape and a dtype, takes every
torch function, method and operator, and gives another ref:

    d = (h - q[-1][20].resid_post).norm()
    print(d)                          # looking at a value computes it
    float(d), d.item(), h.cpu()       # ... as does asking for its numbers

The code behaves as if every line ran at once, as in PyTorch; what is deferred is
only the work. Every torch operation on a ref records a node of the lazy
graph (``witt.ir``), with its shape checked at the line that writes it. A value
is computed when it is observed (``print``, ``item``, ``tolist``, ``numpy``,
``cpu``, ``float``, ``bool``, ...), once, and kept; what comes out is a plain
``torch.Tensor``. ``witt.compute(a, b, ...)`` computes several in one batched plan.

A ref with its module bound is also a *place*: in-place operations on it edit
the prompt it belongs to, as they would edit a tensor's memory:

    h += v;  h *= 0.5;  h[3] = x;  h.zero_()        # recorded as patches
    y = h + v                                       # a new value: edits nothing

How it works. An ``ActivationRef`` is not a ``torch.Tensor``: it is witt's own
type, and torch treats it as a tensor through ``__torch_function__``, which
sees every torch call it is passed to. Its operators and methods are torch's,
forwarded to that one entry point. Shapes come from running the same call on
meta tensors (memoized: a sweep repeats the same few shapes). A call whose
result's shape depends on the data (``h[h > 0]``, ``nonzero``) is computed at
once. Code that needs a real tensor (``isinstance`` checks, an optimizer's
parameters) takes the computed value: ``h.cpu()``.
"""
from __future__ import annotations

import inspect
import numbers
import operator
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from .. import ir
from ..core.sites import MODULES
from ..errors import EditError
from ..packing import version

_CPU = torch.device("cpu")
address: Any = None                              # the address module, which imports this one, sets it


# ---------------------------------------------------------------------------
# Shapes: every operation runs once on meta tensors, at the line that writes it
# ---------------------------------------------------------------------------

_METAS: Dict[Tuple, torch.Tensor] = {}


def meta(shape, dtype: Optional[torch.dtype] = None, stride=None) -> torch.Tensor:
    """A shared meta tensor: a shape, a dtype and (when not contiguous) the
    strides, no data. Never written to. Strides are kept because some
    operations depend on them (``x.T.view(-1)`` fails, as in torch)."""
    key = (tuple(shape), dtype or torch.float32, None if stride is None else tuple(stride))
    m = _METAS.get(key)
    if m is None:
        if len(_METAS) >= 1 << 16:
            _METAS.clear()
        m = (torch.empty(key[0], dtype=key[1], device="meta") if key[2] is None else
             torch.empty_strided(key[0], key[2], dtype=key[1], device="meta"))
        m._witt_strides = key[2]
        _METAS[key] = m
    return m


def _strides(t: torch.Tensor):
    """A tensor's strides when they are not the contiguous ones, else None."""
    return None if t.is_contiguous() else t.stride()


def meta_of(t: torch.Tensor) -> torch.Tensor:
    """The shared meta tensor of a tensor's shape, dtype and strides."""
    return meta(t.shape, t.dtype, _strides(t))


class _DataDependent(Exception):
    """The result's shape depends on the operands' numbers: compute it now."""


class _NoKey(Exception):
    """An argument that cannot key the shape memo."""


#: Indexing: its index errors are IndexErrors on data, RuntimeErrors on meta tensors.
_INDEXING = frozenset({torch.Tensor.__getitem__, torch.Tensor.__setitem__})


def _about_indices(e: Exception) -> bool:
    """An indexing error about the index (torch: IndexError), not the value
    assigned (torch: RuntimeError)."""
    text = str(e)
    return "ind" in text and "expanded size" not in text

#: (function, argument signature) -> what the call returns, by shape alone.
_SHAPES: Dict[Any, Any] = {}
_PLAIN = (int, float, bool, str, type(None), type(Ellipsis), torch.dtype, torch.device,
          torch.memory_format, torch.layout, complex)


def _sig(a):
    """An argument as far as shapes go: a tensor is its shape and dtype."""
    t = type(a)
    if t is ActivationRef:
        m = a._meta
        return (0, m.shape, m.dtype, m._witt_strides)
    if isinstance(a, torch.Tensor):
        if a.dim() == 0 and not a.is_floating_point() and not a.is_complex():
            return (int, a.item())                       # an index or a size: by value
        return (0, a.shape, a.dtype, _strides(a))
    if t in _PLAIN:
        return (t, a)                                    # True, 1 and 1.0 differ
    if t is slice:
        return (slice, _sig(a.start), _sig(a.stop), _sig(a.step))
    if isinstance(a, (list, tuple)):
        return (t, tuple([_sig(x) for x in a]))
    raise _NoKey


def _to_meta(a):
    t = type(a)
    if t is ActivationRef:
        return a._meta
    if isinstance(a, torch.Tensor):
        if a.dim() == 0 and not a.is_floating_point() and not a.is_complex():
            return a.item()
        return meta_of(a)
    if isinstance(a, (list, tuple)):
        items = [_to_meta(x) for x in a]
        return t(items) if t in (list, tuple) else t(*items) if hasattr(a, "_fields") else t(items)
    if t is dict:
        return {k: _to_meta(v) for k, v in a.items()}
    if t is slice:
        return slice(_to_meta(a.start), _to_meta(a.stop), _to_meta(a.step))
    return a


def infer(func: Callable, args, kwargs):
    """What ``func(*args, **kwargs)`` returns, from shapes alone, and whether it
    is a view of the first argument (shares its memory, as ``x.T`` or ``x[3]``
    does). The result: a meta tensor, a list of them (several results, with the
    structure's type first), or ``("value", x)`` for a plain result
    (``x.dim()``, ``x.size()``); views: a bool, or one per result. Raises the
    operation's own error for shapes that do not fit, and ``_DataDependent``
    when only the numbers can tell."""
    try:
        key = (func, tuple([_sig(a) for a in args]),
               tuple([(k, _sig(v)) for k, v in kwargs.items()]) if kwargs else ())
        hit = _SHAPES.get(key)
        if hit is not None:
            return hit
    except _NoKey:
        key = None
    margs, mkwargs = _to_meta(args), _to_meta(kwargs)
    if margs and isinstance(margs[0], torch.Tensor) and any(
            t is margs[0] for t in _metas_in(list(margs[1:]) + list(mkwargs.values()))):
        # Another argument has the same shape, dtype and strides, so the same
        # shared meta tensor: the first gets its own, so that a result can be
        # told to share its memory (``x.view_as(q)``) or not.
        m0 = margs[0]
        margs = (torch.empty_strided(m0.shape, m0.stride(), dtype=m0.dtype, device="meta"),
                 *margs[1:])
    try:
        out = func(*margs, **mkwargs)
    except NotImplementedError:
        raise _DataDependent from None
    except RuntimeError as e:
        if "meta" in str(e):                         # "item() cannot be called on meta tensors"
            raise _DataDependent from None
        if func in _INDEXING and _about_indices(e):  # what torch raises for the same index on data
            raise IndexError(str(e)) from None
        raise
    aliases = _aliasing(margs, mkwargs)
    if isinstance(out, torch.Tensor):
        res: Any = (meta_of(out), aliases(out))
    elif isinstance(out, (tuple, list)) and any(isinstance(o, torch.Tensor) for o in out):
        res = ((type(out), [meta_of(o) if isinstance(o, torch.Tensor) else ("value", o)
                            for o in out]), [aliases(o) for o in out])
    elif isinstance(out, dict) and any(isinstance(o, torch.Tensor) for o in out.values()):
        raise _DataDependent                             # an unusual structure: computed at once
    else:
        res = (("value", out), False)
    if key is not None:
        if len(_SHAPES) >= 1 << 16:
            _SHAPES.clear()
        _SHAPES[key] = res
    return res


def _aliasing(margs, mkwargs) -> Callable[[Any], bool]:
    """Whether a result shares the memory of the first argument (``infer``
    gives that argument a meta tensor of its own)."""
    m0 = margs[0] if margs and isinstance(margs[0], torch.Tensor) else None
    if m0 is None:
        return lambda o: False
    sid = m0.untyped_storage()._cdata
    return lambda o: isinstance(o, torch.Tensor) and o.untyped_storage()._cdata == sid


def _metas_in(x) -> List[torch.Tensor]:
    if isinstance(x, torch.Tensor):
        return [x]
    if isinstance(x, (list, tuple)):
        return [t for a in x for t in _metas_in(a)]
    if isinstance(x, dict):
        return [t for a in x.values() for t in _metas_in(a)]
    return []


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

def _lazies(x, out: List["ActivationRef"]) -> List["ActivationRef"]:
    """Every ref among (nested) arguments. One that has no value (an address
    still missing its module, an edit-only place) cannot be an operand."""
    if isinstance(x, ActivationRef):
        if x._meta is None:
            raise x._no_value()
        out.append(x)
    elif isinstance(x, (list, tuple)):
        for a in x:
            _lazies(a, out)
    elif type(x) is dict:
        for a in x.values():
            _lazies(a, out)
    elif type(x) is slice:
        for a in (x.start, x.stop, x.step):
            _lazies(a, out)
    return out


def _lower(x):
    """Arguments as the lazy graph holds them: tensors as IR values. A computed
    value that is not an activation is the plain tensor it holds, as it is now
    (an activation stays a read: gradients and dependencies follow it)."""
    t = type(x)
    if t is ActivationRef:
        v = x._value
        if v is not None and not x._is_place:
            return ir.Const(v, version(v))
        return x._node
    if isinstance(x, torch.Tensor):
        return ir.Const(x, version(x))
    if isinstance(x, (list, tuple)):
        items = [_lower(a) for a in x]
        return t(items) if t in (list, tuple) else t(*items) if hasattr(x, "_fields") else t(items)
    if t is dict:
        return {k: _lower(v) for k, v in x.items()}
    return x


def _model_of(lazies: List["ActivationRef"]):
    model = lazies[0]._model
    for t in lazies:
        if t._model is not model:
            raise ValueError("values from two different models cannot be combined")
    return model


def force(x):
    """``x`` with every lazy tensor in it computed, all of them in one plan."""
    lazies = list({id(t): t for t in _lazies(x, []) if t._value is None}.values())
    got = {}
    if lazies:
        got = {id(t): v for t, v in zip(lazies, _model_of(lazies).compute(lazies))}

    def real(a):
        t = type(a)
        if t is ActivationRef:
            v = a._value                                 # an activation keeps none: it was just read
            return v if v is not None else got[id(a)]
        if isinstance(a, (list, tuple)) and not isinstance(a, torch.Size):
            items = [real(b) for b in a]
            return t(items) if t in (list, tuple) else t(*items) if hasattr(a, "_fields") else t(items)
        if t is dict:
            return {k: real(v) for k, v in a.items()}
        if t is slice:
            return slice(real(a.start), real(a.stop), real(a.step))
        return a
    return real(x)


def record(func: Callable, args, kwargs, *, known: Optional[torch.Tensor] = None):
    """A torch operation over lazy tensors, recorded: an ``ActivationRef`` (or the
    structure of them an operation with several results gives, so
    ``values, indices = x.topk(3)`` unpacks as in torch). One that shares the
    memory of the first argument is a view of it (``_make_view``). A result that
    is plain (``x.dim()``) is returned as it is; one whose shape depends on the
    data is computed now. ``known``: the result's shape when the caller knows it
    and the data cannot change it."""
    lazies = _lazies(kwargs, _lazies(args, []))
    if not lazies:
        return func(*args, **kwargs)                     # nothing lazy: torch's own
    model = _model_of(lazies)
    try:
        res, views = infer(func, args, kwargs)
    except _DataDependent:
        if known is None:
            return func(*force(args), **force(kwargs))
        res, views = known, False
    src = args[0] if args and type(args[0]) is ActivationRef else None
    if type(res) is tuple:
        if res[0] == "value":
            return res[1]
        kind, metas = res
        whole = ir.Apply(func, _lower(args), _lower(kwargs))
        keep = tuple(lazies)
        parts = []
        for i, m in enumerate(metas):
            if type(m) is tuple:
                parts.append(m[1])
                continue
            t = ActivationRef._new(model, ir.Apply(operator.getitem, (whole, i)), m, keep)
            if src is not None and views[i]:
                _make_view(t, src, (func, args[1:], kwargs, i))
            parts.append(t)
        return kind(parts) if kind in (tuple, list) else kind(*parts) if hasattr(kind, "_fields") \
            else kind(parts)
    t = ActivationRef._new(model, ir.Apply(func, _lower(args), _lower(kwargs)), res, tuple(lazies))
    if src is not None and views:
        _make_view(t, src, (func, args[1:], kwargs, None))
    return t


def deferred(model, func: Callable, args, known: torch.Tensor):
    """``func(*args)``, a function of witt's own: made now when its arguments
    are plain; recorded when a ref is among them, or a tensor that requires grad
    (a parameter: read when the model runs, as an optimizer left it).
    ``known``: the result's shape."""
    lazies = _lazies(args, [])
    if not lazies and not _any_requires_grad(args):
        return func(*args)
    return ActivationRef._new(_model_of(lazies) if lazies else model, ir.Apply(func, _lower(args)),
                              known, tuple(lazies))


def _any_requires_grad(x) -> bool:
    if isinstance(x, torch.Tensor):
        return x.requires_grad
    if isinstance(x, (list, tuple)):
        return any(_any_requires_grad(a) for a in x)
    return type(x) is dict and any(_any_requires_grad(a) for a in x.values())


def _make_view(t: "ActivationRef", src: "ActivationRef", step) -> None:
    """``t`` shares the memory of ``src``, an activation, a computed value or a
    view of one: an in-place change of ``t`` is a change of that part of it, and
    what changes it shows in ``t``."""
    root, chain = src._view if src._view is not None else (src, ())
    known = t._view is not None and t._view[0] is root
    t._view = (root, chain + (step,))
    if not known:
        address._join(t, root)


def _replay(root: "ActivationRef", chain) -> "ActivationRef":
    """The view ``chain`` of ``root``, recorded anew (after an edit of the root)."""
    cur = root
    for func, args, kwargs, index in chain:
        cur = call(func, cur, *args, **kwargs)
        if index is not None:
            cur = cur[index]
    return cur


_AUTOCAST_WARNED = False


def _autocast_on() -> bool:
    return torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda")


def _warn_autocast() -> None:
    global _AUTOCAST_WARNED
    _AUTOCAST_WARNED = True
    warnings.warn("torch.autocast does not apply to lazy tensors (witt computes them later, "
                  "outside the block): they compute in the dtypes they were written with. "
                  "Look at the value inside the block (x.cpu()) to compute it there.",
                  stacklevel=5)


def constant(model, value: torch.Tensor) -> "ActivationRef":
    """A plain tensor as a lazy one (a value some handle is set to)."""
    t = ActivationRef._new(model, ir.Const(value, version(value)), meta_of(value))
    t._value = value
    return t


# ---------------------------------------------------------------------------
# What a torch call on an ActivationRef means
# ---------------------------------------------------------------------------

#: Asking for a tensor's numbers computes it; the call then runs on the result.
_OBSERVE = frozenset({
    "item", "tolist", "numpy", "cpu", "cuda", "__array__", "__float__", "__int__", "__bool__",
    "__index__", "__complex__", "__repr__", "__str__", "__format__", "__reduce_ex__", "__reduce__",
    "__contains__", "__dlpack__", "__dlpack_device__", "storage", "untyped_storage", "data_ptr",
    "register_hook", "pin_memory", "is_shared", "share_memory_", "backward", "tobytes"})
#: Augmented assignment: the in-place method it is.
_AUGMENTED = {"__iadd__": "add_", "__isub__": "sub_", "__imul__": "mul_", "__itruediv__": "div_",
              "__ifloordiv__": "floor_divide_", "__imod__": "remainder_", "__ipow__": "pow_",
              "__iand__": "bitwise_and_", "__ior__": "bitwise_or_", "__ixor__": "bitwise_xor_",
              "__ilshift__": "bitwise_left_shift_", "__irshift__": "bitwise_right_shift_",
              "__imatmul__": "matmul_"}
#: Properties recorded like operations; the rest follow from the shape and dtype,
#: but for where the value is delivered.
_LAZY_PROPERTIES = frozenset({"T", "mT", "H", "mH", "real", "imag"})
_OF_A_REF = {"is_meta": False, "is_cpu": True}
#: Results that depend on a tensor's shape and dtype only: made at once, from a stand-in.
_LIKE = frozenset({"zeros_like", "ones_like", "full_like", "empty_like", "rand_like", "randn_like",
                   "randint_like", "new_zeros", "new_ones", "new_full", "new_empty", "new_tensor"})


def _stand_in(x):
    """Arguments with each lazy tensor replaced by an empty real one of its shape."""
    t = type(x)
    if t is ActivationRef:
        return torch.empty(x.shape, dtype=x.dtype)
    if isinstance(x, (list, tuple)) and not isinstance(x, torch.Size):
        return t([_stand_in(a) for a in x])
    return x


def _names_device(args, kwargs) -> bool:
    """Whether a ``to(...)`` call moves the tensor (and so asks for its numbers)."""
    if kwargs.get("device") is not None or "other" in kwargs:
        return True
    return any(isinstance(a, (str, torch.device, torch.Tensor, ActivationRef)) for a in args)


class ActivationRef:
    """A view into a model's hidden states at any depth of
    ``prompt -> tokens -> layers -> module``, or a value computed from such
    views: see this module's docstring. Made by a model (``m.prompt(...)``, the
    root), by addressing (``p[tokens][layers].module``) and by torch
    operations on other refs."""

    # What every ref has (the instance holds the ones that differ).
    _model = None
    _prefix = None                             # address.Location of depth 1-2: an address missing its module
    _loc = None                                # address.Location of depth 3: a place in a prompt
    _why: Optional[Tuple[str, type]] = None    # a place that can be edited but not read: (reason, error)
    _meta: Optional[torch.Tensor] = None       # its shape and dtype; None: it has no value (an address, or _why)
    _node: Optional[ir.Value] = None           # how its value is computed
    _value: Optional[torch.Tensor] = None      # its numbers, once computed
    _keep: Tuple = ()                          # what its graph reads, kept alive
    _group: Optional[List["ActivationRef"]] = None    # a prompt group's members: addresses, or stacked
    _places = False                            # ... and every member is a place
    _family = None                             # handles showing the same memory (address.view)
    _red = None                                # pushdown.Reducible: how to reduce it where it lives
    _view = None                               # (activation or value, steps): a view of it (``_make_view``)
    _picked = None                             # it is x[key]: (x, key, x's versions, the calls on it if a copy)
    _wrote = None                              # its prompts' versions after the last in-place change through it
    _grad: Optional[torch.Tensor] = None

    __array_priority__ = 1000                  # numpy's operators defer to a ref, as to a tensor

    @staticmethod
    def _new(model, node: Optional[ir.Value], m: Optional[torch.Tensor],
             keep: Tuple = ()) -> "ActivationRef":
        t = object.__new__(ActivationRef)
        d = t.__dict__
        d["_model"], d["_node"], d["_meta"] = model, node, m
        if keep:
            d["_keep"] = keep
        return t

    # -- the hierarchy: [] binds the next axis, then indexes the value --------------------
    @property
    def _is_address(self) -> bool:
        """Still missing its module: ``[]`` binds the next axis."""
        return self._meta is None and self._why is None

    @property
    def depth(self) -> Optional[int]:
        """How many of (tokens, layers, module) are bound: 0 for a prompt, 3 for
        an activation; None for a value computed from activations."""
        if self._loc is not None:
            return 3
        if self._prefix is not None:
            return self._prefix.depth
        return self._group[0].depth if self._group else None

    def _bind(self, key) -> "ActivationRef":
        """This address with its next axis bound (a root binds tokens: ``roots.py``)."""
        if self._group is not None:
            return address.each(self._group, lambda m: m._bind(key))
        return address.bind_next(self._prefix, key)

    def __getitem__(self, key):
        if self._meta is None and self._why is None:
            return address.bind(self, key)
        return self._getitem(key)

    def __setitem__(self, key, value) -> None:
        if self._meta is None and self._why is None:
            ref, rest = address.bound(self, key)
            if rest:                                             # p[3, 5, "resid_post", 7] = v
                ref._setitem(rest, value)
            else:                                                # p[3, 5, "resid_post"] = v
                address.assign(ref, value)
        else:
            self._setitem(key, value)

    def __getattr__(self, name: str):
        """What the instance and the class do not have: an address's module
        (``p[3][5].resid_post``); with a value, a tensor's method or property,
        torch's own, forwarded to ``__torch_function__``."""
        if name[:1] == "_":
            raise AttributeError(name)
        if self._meta is None and self._why is None:
            return address.module(self, name)
        attr = getattr(torch.Tensor, name, None)
        if attr is None:
            raise AttributeError(f"'ActivationRef' object has no attribute {name!r}", name=name, obj=self)
        if not callable(attr):                           # a property: x.T, x.is_sparse
            return call(attr.__get__, self)
        method = _forward(attr)
        setattr(ActivationRef, name, method)             # found on the class from now on
        return method.__get__(self)

    def __setattr__(self, name: str, value) -> None:
        if name[:1] != "_" and name in MODULES:          # p[3][5].resid_post = v
            if not self._is_address:
                raise AttributeError(f"cannot set {name!r} of a value")
            address.assign(address.module(self, name), value)
        elif name[:1] != "_" and self._is_address and (self.depth or 0) > 0 and not hasattr(type(self), name):
            address.module(self, name)                   # p[3][5].resid_pots = v: says what is wrong
        else:
            object.__setattr__(self, name, value)

    def __dir__(self):
        own = set(object.__dir__(self))
        if self._is_address:
            return sorted(own | set(MODULES))
        return sorted(own | {n for n in dir(torch.Tensor) if n[:1] != "_"})

    def _no_value(self) -> Exception:
        """The error of using as a tensor a ref that has no value."""
        if self._why is not None:
            why, error = self._why
            return error(why)
        text = ", and its text is .text" if self.depth == 0 else ""
        return TypeError(f"{self!r} names no module yet, so it has no value: "
                         f"{address.completed(self)} has one{text}")

    # -- shape and type: known without computing ----------------------------------
    @property
    def _m(self) -> torch.Tensor:
        m = self._meta
        if m is None:
            raise self._no_value()
        return m

    @property
    def shape(self) -> torch.Size:
        return self._m.shape

    def size(self, dim: Optional[int] = None):
        return self._m.shape if dim is None else self._m.shape[dim]

    def dim(self) -> int:
        return self._m.dim()

    ndim = property(dim)
    ndimension = dim

    def numel(self) -> int:
        return self._m.numel()

    nelement = numel

    @property
    def dtype(self) -> torch.dtype:
        return self._m.dtype

    @property
    def device(self) -> torch.device:
        """Computed values are delivered on the CPU."""
        self._m
        return _CPU

    def __len__(self) -> int:
        if not self._m.dim():
            raise TypeError("len() of a 0-d tensor")
        return self._meta.shape[0]

    def is_floating_point(self) -> bool:
        return self._m.is_floating_point()

    def type(self, dtype=None, **kwargs):
        if dtype is None:
            return torch.empty(0, dtype=self.dtype).type()
        return _op(torch.Tensor.type, (self, dtype), kwargs)

    # -- the trace: what was done to an activation ----------------------------------------
    @property
    def edits(self) -> tuple:
        """The edits that wrote this activation, in the order written, as of
        the edits it saw: its trace. ``p.edits`` (of a prompt) is every edit
        made to the prompt. They are records, kept exactly as written: what a
        run makes of them changes none (``witt.sheet``, ``witt.resolve``)."""
        return address.trace(self)

    # -- observing: looking at the numbers computes them ---------------------------------
    @property
    def _owns(self) -> bool:
        """Whether this ref keeps its numbers once they are computed. A value
        computed from hidden states does: it is that tensor from then on. An
        activation, and a view of one, never do: hidden states are kept in the
        store (``witt.store``), and a reference holds only their address."""
        return not self._root._is_place

    def _take(self, value: torch.Tensor) -> torch.Tensor:
        """The value just computed for this ref: kept if it keeps one."""
        if self._owns:
            self._value = value
        return value

    def _force(self) -> torch.Tensor:
        """The numbers: a computed value's own tensor (computed once); of an
        activation, read from the store now, as a tensor that is the caller's."""
        v = self._value
        if v is None:
            if self._meta is None:
                raise self._no_value()
            v = self._model.compute(self)
        return v

    def _export(self) -> torch.Tensor:
        """The computed value, for the caller to keep: a computed value is
        itself (as torch's ``cpu()`` of a CPU tensor), an activation's (or a
        view of one) a copy of what the store keeps, since changing it would
        not change the model."""
        return self._force()

    def item(self):
        return self._force().item()

    def tolist(self):
        return self._force().tolist()

    def numpy(self, *, force: bool = False):
        return _numpy_ready(self._export()).numpy(force=force)

    def cpu(self, *args, **kwargs) -> torch.Tensor:
        """The computed value: a plain tensor (of an activation, a copy: it is
        the model's numbers, and changing them does not edit the model)."""
        return self._export()

    def cuda(self, *args, **kwargs) -> torch.Tensor:
        return self._force().cuda(*args, **kwargs)

    def to(self, *args, **kwargs):
        """A dtype alone converts lazily; a device (or another tensor) asks for
        the computed value there."""
        if _names_device(args, kwargs):
            return self._export().to(*force(args), **force(kwargs))
        return _op(torch.Tensor.to, (self, *args), kwargs)

    def __array__(self, dtype=None, copy=None):
        a = _numpy_ready(self._export().detach()).numpy()
        return a if dtype is None else a.astype(dtype, copy=False)

    def __dlpack__(self, **kwargs):
        """How ``torch.tensor(x)``, ``torch.as_tensor(x)`` and other array
        libraries take the computed value."""
        return self._export().detach().__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self._force().__dlpack_device__()

    def __bool__(self) -> bool:
        return True if self._meta is None else bool(self._force())      # an address is an object

    def __float__(self) -> float:
        return float(self._force())

    def __int__(self) -> int:
        return int(self._force())

    def __index__(self) -> int:
        return self._force().__index__()

    def __complex__(self) -> complex:
        return complex(self._force())

    def __contains__(self, item) -> bool:
        return force(item) in self._force()

    def __repr__(self) -> str:
        if self._meta is None:
            return address.describe(self)
        return repr(self._force())

    def __str__(self) -> str:
        return self.__repr__()

    def __format__(self, spec: str) -> str:
        return format(str(self) if self._meta is None else self._force(), spec)

    def __reduce_ex__(self, protocol):
        return self._force().__reduce_ex__(protocol)       # pickled, saved: as its value

    def __copy__(self):
        return self                                      # a view: there is nothing of its own to copy

    def __deepcopy__(self, memo):
        return self

    def __eq__(self, other):
        """Elementwise, as for tensors; of an address, whether it is the same object."""
        if self._meta is None:
            return self is other
        return call(torch.Tensor.__eq__, self, other)

    def __ne__(self, other):
        if self._meta is None:
            return self is not other
        return call(torch.Tensor.ne, self, other)

    __hash__ = object.__hash__                             # identity, as for any tensor

    def __iter__(self):
        if not self._m.dim():
            raise TypeError("iteration over a 0-d tensor")
        return iter([self[i] for i in range(self._meta.shape[0])])

    # -- gradients: PyTorch's own interface --------------------------------------------
    @property
    def requires_grad(self) -> bool:
        if self._value is not None:
            return self._value.requires_grad
        return self._model._differentiable(self)

    @requires_grad.setter
    def requires_grad(self, value) -> None:
        self.requires_grad_(value)

    def requires_grad_(self, requires_grad: bool = True):
        """Of a value (not an activation): computes it and gives the plain
        tensor it is, made to require grad, as torch makes a leaf:
        ``v = h.detach().clone().requires_grad_()`` starts a trainable vector at
        an activation's value (what an optimizer takes). This ref is that
        tensor from then on."""
        if self._is_place:
            raise RuntimeError(
                "an activation is computed by the model, not a leaf: for gradients with respect "
                "to it, x.retain_grad() before f.backward() (then x.grad), or "
                "torch.autograd.grad(f, x); for a trainable copy of its value, "
                "x.detach().clone().requires_grad_()")
        v = self._force()
        v.requires_grad_(requires_grad)                  # torch's own checks (leaf variables only)
        # A trainable tensor of its own: no longer a view of an activation (a
        # step of an optimizer must not edit the model).
        self._node, self._red, self._view, self._picked = ir.Const(v, version(v)), None, None, None
        return v

    @property
    def is_leaf(self) -> bool:
        """As in torch: a tensor that does not require grad is a leaf; a value
        made trainable (``requires_grad_``) is one too."""
        if self._value is not None:
            return self._value.is_leaf
        return not self.requires_grad

    @property
    def grad_fn(self):
        return None if self._value is None else self._value.grad_fn

    @property
    def grad(self) -> Optional[torch.Tensor]:
        """d f / d this activation, after ``retain_grad()`` and ``f.backward()``;
        of a value made trainable, its gradient, as for any leaf."""
        held = self._held
        if held is not None and held.requires_grad:
            return held.grad
        return self._grad

    @grad.setter
    def grad(self, value) -> None:
        held = self._held
        if held is not None and held.requires_grad:
            held.grad = value
        else:
            self._grad = value

    @property
    def data(self):
        """As ``.data`` is: the same numbers without autograd history, sharing
        memory: a computed value's own tensor; of an activation, a view of it
        (changing it edits the activation)."""
        held = self._held if self._view is None else None
        return held.detach() if held is not None else self.detach()

    @data.setter
    def data(self, value) -> None:
        if _is_view_of(value, self, None):               # x.data += v handing x.data back
            return
        held = self._held
        if held is not None:
            held.data = force(value)
            self._change((), lambda v: None, (), {})     # its meta and node follow the tensor
        else:
            self.copy_(value)

    def retain_grad(self) -> None:
        """Keep the gradient of this activation: a later ``f.backward()`` of a
        value that depends on it fills ``.grad`` (as for any non-leaf tensor)."""
        if not self._is_place:
            raise RuntimeError("gradients are kept at activations (p[tokens][layers].module); "
                               "this is a value computed from them")
        self._model._retain(self)

    def backward(self, gradient=None, retain_graph=None, create_graph=False, inputs=None) -> None:
        self._model._backward(self, gradient, retain_graph, create_graph, inputs)

    # -- indexing: tokens, layers, heads, a run of features narrow the place; ------------
    # -- anything else indexes the value ------------------------------------------------
    def _getitem(self, key):
        from . import inplace, pushdown
        out = None
        if self._meta is None:
            out = address.narrower(self, key)                # it can be edited, not read
        elif self._group is not None:
            out = address.group_getitem(self, key)
            out = None if out is NotImplemented else out
        elif self._loc is not None:
            out = address.view(self, key)                    # selectors stay symbolic: still a place
        if out is None:
            at = address.indices(self, key)
            out = pushdown.getitem(self, at)
            if out is None:
                out = record(torch.Tensor.__getitem__, (self, at), {}, known=_shape_at(self, at))
        of_a_place = self._root._is_place
        if type(out) is not ActivationRef:                   # x[x > 0]: computed at once
            if not of_a_place:
                return out
            out = constant(self._model, out)
        if not out._is_place:
            if _is_basic(key):                               # x[..., 5]: a view, as in torch
                _make_view(out, self, inplace.index(key))
            else:                                            # a list of features, a mask: a copy
                out._view = None
                if of_a_place:
                    out._picked = (self, key, self._now(), ())
        return out

    def _setitem(self, key, value) -> None:
        from . import inplace
        sub = address.view(self, key) if self._is_place else None      # a place of its own
        if self._meta is None and sub is not None:
            return address.assign(sub, value)
        if not (isinstance(value, TENSORS) or type(value) in (bool, int, float, complex)):
            raise TypeError(f"can't assign a {_type_name(value)} to "
                            f"{'an activation' if self._meta is None else 'a ' + self.type()}")
        root, chain = self._view or (self, ())
        self._validate(torch.Tensor.__setitem__,
                       (address.indices(self, key) if root._is_place else key, value), {})
        if not root._is_place:
            if not _is_view_of(value, self, key):            # y[0] += v changed y by now
                root._change(chain, torch.Tensor.__setitem__, (key, value), {})
            return
        for fn, args, kwargs in self._assigned(key, value, sub):
            if sub is not None:
                sub.copy_(value)
            else:
                inplace.change(root, (*chain, inplace.index(key)), fn, args, kwargs)

    def _assigned(self, key, value, sub) -> list:
        """The in-place calls on ``self[key]`` that ``self[key] = value`` stands
        for: one that sets it. But ``self[key] += v`` ends in such an assignment
        too, after the ``+=``. A place or a view was changed by then: none is
        left. A copy (a list of features) was not: the calls made on it."""
        from . import inplace
        if type(value) is ActivationRef:
            if (address.handed_back(value, sub) if sub is not None else _is_view_of(value, self, key)):
                return []
            src, picked, versions, calls = value._picked or (None, None, None, ())
            if picked is key and _same_memory(src, self):
                if value._is_place or value._view is not None:
                    if value._wrote == value._now():
                        return []
                elif calls and versions == self._now():
                    return list(calls)
        return [(inplace.put, (value,), {})]

    def _now(self) -> tuple:
        """The versions of the prompts whose activation this is, or is a view of."""
        return address.versions(self._root) if self._root._is_place else ()

    # -- in place: an edit of an activation, a change of a value ---------------------------
    @property
    def _is_place(self) -> bool:
        return self._loc is not None or self._places

    @property
    def _root(self) -> "ActivationRef":
        """The activation, or the computed value, whose memory this is."""
        return self if self._view is None else self._view[0]

    @property
    def _held(self) -> Optional[torch.Tensor]:
        """The plain tensor a computed value is (None for an activation, a view
        of one, or a value not computed yet). Such a value behaves as that
        tensor: in-place operations change it, later operations use it as it is."""
        v = self._value
        return v if v is not None and self._owns else None

    def _apply_inplace(self, fn, args, kwargs, *, pure) -> "ActivationRef":
        """One in-place operation ``fn(self, *args, **kwargs)``, checked as torch
        checks it, wherever this tensor lives:

        * an activation, or a view of one (``x.T``, ``x[..., 5]``,
          ``x.detach()``): an edit of the entries it is (``inplace.py``), which
          acts while the model runs; of a function that depends on the numbers
          there (``clamp_``), a ``set`` of its result on them as they are now;
        * a computed value, or a view of one: that tensor, changed in place;
        * a value not computed yet: its handle holds ``pure(self)``, the
          out-of-place result, from now on."""
        from . import inplace
        self._validate(fn, args, kwargs)
        name, does = getattr(fn, "__name__", "an in-place operation"), inplace.effect(fn, args, kwargs)
        root, chain = self._view or (self, ())
        if root._is_place:
            if does is None:
                root._needs_value(name)
                fn, args, kwargs = inplace.put, (pure(_replay(address.current(root), chain)),), {}
            inplace.change(root, chain, fn, args, kwargs)    # advances every view of it: this one too
            self._wrote = self._now()
            return self
        picked = self._picked
        if self._why is not None:                        # a copy of what cannot be read: the call is all there is
            if does is None:
                raise self._why[1](f"{name} needs the activation's own value: {self._why[0]}")
        else:
            root._change(chain, fn, args, kwargs, pure)
            self._wrote = ()
        if picked is not None and does is not None:      # x[key] += v assigns this copy back
            call = (fn, *inplace.frozen((args, kwargs)))
            self._picked = (*picked[:3], (*picked[3], call))
        return self

    def _validate(self, fn, args, kwargs) -> None:
        """Raise what torch raises for this in-place call (a value that does not
        broadcast to the tensor, a dtype it cannot hold, an argument of the
        wrong type), at this line: run it on a meta tensor of this one's shape.
        Positions not computed yet have no shape to check against: the edit's
        value is checked when it is written (``address.value_for``)."""
        if self._meta is None:
            return
        edit = self._root._is_place
        try:
            key = (fn, edit, _sig(self), tuple([_sig(a) for a in args]),
                   tuple([(k, _sig(v)) for k, v in kwargs.items()]))
            if key in _VALID:
                return
        except _NoKey:
            key = None
        m = self._meta
        target = torch.empty_strided(m.shape, m.stride(), dtype=m.dtype, device="meta")
        try:
            fn(target, *_to_meta(args), **_to_meta(kwargs))
        except NotImplementedError:
            return                                       # no meta kernel: checked when computed
        except RuntimeError as e:
            if "meta" in str(e):
                return
            if fn in _INDEXING and _about_indices(e):
                raise IndexError(str(e)) from None
            where = self._loc.label() if self._loc is not None else f"a tensor of shape {tuple(m.shape)}"
            raise EditError(f"{getattr(fn, '__name__', 'an in-place operation')} on {where}: {e}") from None
        _probe_dtypes(fn, m.dtype, args, kwargs, edit)
        if key is not None:
            if len(_VALID) >= 1 << 16:
                _VALID.clear()
            _VALID.add(key)

    def _change(self, chain, fn, args, kwargs, pure=None) -> None:
        """``fn`` in place on this computed value, or on the part of it that
        ``chain`` gives (a view of it): on the tensor it holds; or, not computed
        yet, on what this handle is from now on. Its views show the change."""
        from . import inplace
        if self._held is not None:
            v = self._value
            inplace.apply(v, *force((chain, fn, args, kwargs)))
            self._node, self._red, self._keep, self._picked = ir.Const(v, version(v)), None, (), None
            self._meta, self._group = meta_of(v), None
        elif pure is not None and not chain:
            self._become(pure(self))
        else:
            self._become(deferred(self._model, inplace.changed, (self, chain, fn, args, kwargs), self._meta))
        if self._family is not None:
            address.advance(self)

    def _become(self, new) -> "ActivationRef":
        """This handle now holds ``new`` (in-place on a value not computed yet)."""
        if not isinstance(new, ActivationRef):
            new = constant(self._model, torch.as_tensor(new))
        if tuple(new.shape) != tuple(self.shape):
            raise RuntimeError(f"an in-place operation cannot change a tensor's shape "
                               f"({tuple(self.shape)} to {tuple(new.shape)})")
        if new.dtype != self.dtype:
            new = record(torch.Tensor.to, (new, self.dtype), {})
        # What the new value reads stays alive with this handle (and so does
        # what the old one read: values recorded from it before still do).
        self._keep = tuple(k for k in new._keep if k is not self) + self._keep
        self._node, self._value, self._red, self._group = new._node, new._value, None, None
        self._picked = None                              # no longer (only) what x[key] gave
        return self

    def _edit(self, op: str, value=None, scale: float = 1.0) -> "ActivationRef":
        if not self._is_place:
            raise TypeError("this edit applies to an activation (p[tokens][layers].module), "
                            "not to a value computed from one")
        address.edit(self, op, value, scale)
        self._wrote = self._now()
        return self

    def _advance(self) -> None:
        address.advance(self)

    def _needs_value(self, what: str) -> None:
        """Before an edit made from the numbers that are there: there must be some."""
        address.require_closed(self, what)
        if self._why is not None:
            why, error = self._why
            raise error(f"{what} needs the activation's own value: {why}")

    def _inplace(self, func, name: Optional[str], args, kwargs) -> "ActivationRef":
        """Any other in-place torch function: a method (``clamp_``), a function
        (``F.leaky_relu_``, ``torch.nn.init.normal_``), or a call with
        ``inplace=True`` (``F.relu(x, inplace=True)``, ``name`` None). One
        that reads the tensor is x' = f(x), f its out-of-place form; a fill
        (``normal_``, ``nn.init.*``) is made now and copied in."""
        kwargs = dict(kwargs)
        by_keyword = kwargs.pop("__target__", False)     # it was given as tensor=x
        if name in _RESHAPING:
            if self._held is not None and name == "detach_":
                self._change((), func, args, kwargs)
                return self
            raise TypeError(f"{name} changes a tensor's shape, strides or autograd state in "
                            f"place, which a lazy tensor cannot: write x = x.{name[:-1]}(...)")
        if name == "requires_grad_":
            return self.requires_grad_(*args, **kwargs)
        if name in _FILLS or getattr(func, "__module__", "") == "torch.nn.init":
            new = torch.empty(self.shape, dtype=self.dtype)
            with torch.no_grad():
                _call_on(func, new, args, kwargs, by_keyword)
            return self._apply_inplace(torch.Tensor.copy_, (new,), {},
                                       pure=lambda t: constant(self._model, new))
        pure = _pure_of(func, name)
        if pure is None:
            raise TypeError(f"{name}: witt knows no out-of-place form of it to edit with")
        return self._apply_inplace(func, args, kwargs, pure=lambda t: pure(t, *args, **kwargs))

    def add_(self, other, *, alpha=1):
        """x += other: at an activation, an ``add`` (steering)."""
        return self._apply_inplace(torch.Tensor.add_, (other,), {"alpha": alpha},
                                   pure=lambda t: torch.add(t, other, alpha=alpha))

    def sub_(self, other, *, alpha=1):
        return self._apply_inplace(torch.Tensor.sub_, (other,), {"alpha": alpha},
                                   pure=lambda t: torch.sub(t, other, alpha=alpha))

    def mul_(self, other):
        """x *= other: at an activation, a ``scale`` by a number, a ``mul`` by a tensor."""
        return self._apply_inplace(torch.Tensor.mul_, (other,), {}, pure=lambda t: torch.mul(t, other))

    def div_(self, other, *, rounding_mode=None):
        kwargs = {} if rounding_mode is None else {"rounding_mode": rounding_mode}
        return self._apply_inplace(torch.Tensor.div_, (other,), kwargs,
                                   pure=lambda t: torch.div(t, other, **kwargs))

    def neg_(self):
        return self._apply_inplace(torch.Tensor.neg_, (), {}, pure=torch.neg)

    def zero_(self):
        """Zero-ablation at an activation (a ``scale`` by 0)."""
        return self._apply_inplace(torch.Tensor.zero_, (), {},
                                   pure=lambda t: torch.zeros(t.shape, dtype=t.dtype))

    def fill_(self, value):
        return self._apply_inplace(torch.Tensor.fill_, (value,), {}, pure=lambda t: _filled(t, value))

    def copy_(self, src, non_blocking: bool = False):
        """x[...] = src (broadcast): at an activation, a ``set``."""
        return self._apply_inplace(torch.Tensor.copy_, (src,), {"non_blocking": non_blocking},
                                   pure=lambda t: _filled(t, src))

    # Python's augmented assignment: what torch takes, else Python's own fallback.
    def __iadd__(self, other):
        return self.add_(other) if self._takes(other) else NotImplemented

    def __isub__(self, other):
        return self.sub_(other) if self._takes(other) else NotImplemented

    def __imul__(self, other):
        return self.mul_(other) if self._takes(other) else NotImplemented

    def __itruediv__(self, other):
        return self.div_(other) if self._takes(other) else NotImplemented

    def _takes(self, other) -> bool:
        """What torch's in-place operators take: a tensor or a number."""
        if isinstance(other, str) and self._is_place:
            raise TypeError(address.of_text(other, ir.fmt(address.locations(self)[0].layers)))
        return isinstance(other, (torch.Tensor, ActivationRef, numbers.Number))

    # -- witt's own edits and reductions (see address.py and pushdown.py) ------------------
    def project_out_(self, directions):
        """x' = x − Σᵢ (x·uᵢ)uᵢ: remove the span of ``directions`` ((k, d) or (d,);
        orthonormalized for you), e.g. a refusal direction."""
        return self._edit("project_out", directions)

    def clamp_along_(self, directions, min=None, max=None):
        """Bound the projection on each direction: x' = x + Σᵢ (clamp(x·uᵢ, min,
        max) − x·uᵢ)·uᵢ, u the directions normalized (several must be
        orthogonal). Activation capping (Lu et al. 2026) keeps x·u ≥ τ:
        ``x.clamp_along_(axis, min=tau)``. ``min``/``max``: a number or one per
        direction. (``x.clamp_(min, max)`` is torch's: every entry.)"""
        return self._edit("clamp", address.clamp_value(directions, min, max))

    def add_normed_(self, v, coef: float = 1.0):
        """x' = x + coef·‖x‖·v/‖v‖: a direction added at the state's own scale (the
        injection of activation oracles, Karvonen et al. 2025)."""
        v = v.reshape(1, -1) if isinstance(v, ActivationRef) else \
            torch.as_tensor(v, dtype=torch.float32).reshape(1, -1)
        return self._edit("add_normed", coef * v / v.norm())

    def add_lowrank_(self, a: torch.Tensor, b: torch.Tensor, B: torch.Tensor):
        """x' = x + (x·A + b)·B: an activation-dependent intervention through rank r
        (``witt.lowrank``). Differentiable in A, b and B."""
        from .. import lowrank
        return self._edit("lowrank", lowrank.pack(a, b, B))

    def set_features_(self, sae, features, value):
        """Make SAE features read ``value`` (one per feature, or one for all); the
        rest of the activation, reconstruction error included, is kept."""
        return self._edit("feature_set", sae.editor(features, value))

    def scale_features_(self, sae, features, factor):
        """Multiply SAE feature activations by ``factor`` (0 ablates them)."""
        return self._edit("feature_scale", sae.editor(features, factor))

    def route_(self, on=(), off=(), eps: float = 1e-2):
        """Expert steering on ``router_logits`` (Fayyaz et al. 2025): experts in
        ``on`` get the row's largest logit + eps, those in ``off`` its smallest −
        eps, before the router's top-k; the rest are untouched."""
        return address.route(self, on, off, eps)

    def block_(self, keys=None):
        """Attention knockout on ``attn_pattern``: the selected queries (the
        token axis) cannot attend to the given key positions (default: every
        key) in the selected heads; their attention renormalizes over the rest.
        ``p[5:, 9].attn_pattern[:, 3].block_([0, 1])`` is head 3."""
        return address.block(self, keys)

    def lens(self, translator=None) -> "ActivationRef":
        """The logits this residual stream would give if it were the last layer's
        (logit lens): final norm and unembedding, where the activation lives.
        ``translator`` makes it a tuned lens: (A, b), or packed [A; b] of shape
        (d + 1, d), applied as x + x·A + b first."""
        from . import pushdown
        return pushdown.lens(self, translator)

    def next_logprob(self) -> "ActivationRef":
        """Of logits (or a lens): the log-probability of the token that follows
        each position, one number per position."""
        from . import pushdown
        return pushdown.next_logprob(self)

    def words(self, k: int = 5) -> list:
        """The ``k`` most likely next tokens, as text, each with its probability,
        most likely first: ``p[-1].logits.words()``. Of a residual stream
        (``p[-1][12].resid_post.words()``): what the model would say if this
        were its last layer (``lens``). Several tokens or layers give a list for
        each. Looking for them runs the model, as looking at a number does."""
        from . import words
        return words.likely(self, k)

    # -- every other torch call ------------------------------------------------------
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        """Every torch function a ref is passed to, and (forwarded by this
        class) every operator, method and property used on one."""
        kwargs = kwargs or {}
        handler = _SPECIAL.get(func)
        if handler is not None:
            return handler(*args, **kwargs)
        name = getattr(func, "__name__", "")
        if name == "__get__":
            return _get(func, args[0])
        target = args[0] if args else None
        lazy_target = type(target) is ActivationRef
        if lazy_target and target._meta is None and target._why is None:
            raise target._no_value()                     # an address: no tensor yet
        if name in _OBSERVE:
            return func(*force(args), **force(kwargs))
        if name in _AUGMENTED or (name.endswith("_") and not name.endswith("__")):
            if not args:                                 # nn.init.*(tensor=x, ...)
                target = next((v for k, v in kwargs.items() if k in ("tensor", "input", "self")),
                              None)
                rest = {k: v for k, v in kwargs.items() if v is not target}
                if type(target) is ActivationRef:
                    return target._inplace(func, name, (), {**rest, "__target__": True})
                return func(*force(args), **force(kwargs))
            if not lazy_target:                          # a plain tensor changed in place
                if isinstance(target, (list, tuple)) and _lazies(target, []):
                    raise TypeError(f"{name} changes a list of tensors in place, which witt does not "
                                    f"record: change each of them, x += v")
                return func(*force(args), **force(kwargs))
            name = _AUGMENTED.get(name, name)
            method = _NATIVE.get(name)
            if method is not None:
                return method(target, *args[1:], **kwargs)
            return target._inplace(func, name, args[1:], kwargs)
        if lazy_target and kwargs.get("inplace") is True:  # F.relu(x, inplace=True)
            return target._inplace(func, None, args[1:], kwargs)
        if name == "__getitem__" and lazy_target:
            return target._getitem(args[1])
        if name == "__setitem__":
            if lazy_target:
                return target._setitem(args[1], args[2])
            return func(*force(args), **force(kwargs))       # plain[key] = lazy
        if kwargs.get("out") is not None:
            return _into(func, args, kwargs)
        if name in _LIKE:
            return func(*_stand_in(args), **kwargs)
        return _op(func, args, kwargs)


#: What is used as a tensor: torch's, and witt's refs.
TENSORS = (torch.Tensor, ActivationRef)
_TYPES = (ActivationRef,)


def call(func, *args, **kwargs):
    """A torch function, method (``torch.Tensor.sum``) or property getter on
    refs: what torch itself does when it is passed one."""
    return ActivationRef.__torch_function__(func, _TYPES, args, kwargs)


def _forward(func):
    """A tensor method as a method of the ref."""
    def method(self, *args, **kwargs):
        return ActivationRef.__torch_function__(func, _TYPES, (self, *args), kwargs)
    method.__name__ = getattr(func, "__name__", "method")
    method.__qualname__ = f"ActivationRef.{method.__name__}"
    method.__doc__ = getattr(func, "__doc__", None)
    return method


#: The in-place methods with an edit of their own at an activation, and torch's other names for them.
_NATIVE = {name: getattr(ActivationRef, name)
           for name in ("add_", "sub_", "mul_", "div_", "neg_", "zero_", "fill_", "copy_", "requires_grad_")}
_NATIVE.update(subtract_=ActivationRef.sub_, multiply_=ActivationRef.mul_, divide_=ActivationRef.div_,
               true_divide_=ActivationRef.div_, negative_=ActivationRef.neg_)

#: Python's operators: each is the torch function a tensor's operator reports
#: (``x + y`` is ``torch.Tensor.add``), so that one rule covers both spellings.
_OPERATORS = {
    "__add__": "add", "__radd__": "add", "__sub__": "sub", "__mul__": "mul", "__rmul__": "mul",
    "__truediv__": "div", "__mod__": "remainder", "__matmul__": "matmul",
    "__rand__": "bitwise_and", "__ror__": "bitwise_or", "__rxor__": "bitwise_xor",
    "__lt__": "lt", "__le__": "le", "__gt__": "gt", "__ge__": "ge",
    "__neg__": "neg", "__pos__": "positive", "__abs__": "abs",
    **{n: n for n in (
        "__rsub__", "__rtruediv__", "__floordiv__", "__rfloordiv__", "__rmod__", "__pow__",
        "__rpow__", "__rmatmul__", "__and__", "__or__", "__xor__", "__lshift__", "__rlshift__",
        "__rshift__", "__rrshift__", "__invert__")},
    # In place: handled by name (``_AUGMENTED``), whatever torch reports for each.
    **{n: n for n in _AUGMENTED if n not in ActivationRef.__dict__ and hasattr(torch.Tensor, n)},
}
for _name, _torch_name in _OPERATORS.items():
    setattr(ActivationRef, _name, _forward(getattr(torch.Tensor, _torch_name)))
    getattr(ActivationRef, _name).__name__ = _name
del _name, _torch_name


def _into(func, args, kwargs):
    """``func(..., out=o)``: into plain tensors, computed now; into lazy ones,
    as an in-place copy of the lazy result (an edit, at an activation)."""
    out = kwargs["out"]
    outs = tuple(out) if isinstance(out, (tuple, list)) else (out,)
    if not any(type(o) is ActivationRef for o in outs):
        return func(*force(args), **force(kwargs))
    rest = {k: v for k, v in kwargs.items() if k != "out"}
    # Into a lazy tensor: the result, lazy or (``torch.eye(..., out=x)``) plain.
    res = _op(func, args, rest) if _lazies((args, rest), []) else func(*args, **rest)
    for o, r in zip(outs, res if isinstance(res, (tuple, list)) else (res,)):
        o.copy_(r)
    return out


def _op(func, args, kwargs):
    """A torch call on lazy tensors: a reduction where the activation lives when
    one fits (``pushdown``), else recorded as it is."""
    from . import pushdown
    if _AUTOCAST_WARNED is False and _autocast_on():
        _warn_autocast()
    out = pushdown.rewrite(func, args, kwargs)
    return record(func, args, kwargs) if out is None else out


#: In-place calls already checked on meta tensors, by argument signature.
_VALID: set = set()
#: In-place methods that change a tensor's shape, strides or autograd state.
_RESHAPING = frozenset({"t_", "transpose_", "unsqueeze_", "squeeze_", "swapdims_", "swapaxes_",
                        "as_strided_", "resize_", "resize_as_", "set_", "rename_", "share_memory_",
                        "detach_", "retain_grad_"})
#: In-place methods that fill a tensor with new numbers, whatever it held.
_FILLS = frozenset({"normal_", "uniform_", "random_", "exponential_", "geometric_",
                    "log_normal_", "cauchy_", "bernoulli_"})


def _probe_dtypes(fn, dtype: torch.dtype, args, kwargs, edit: bool = False) -> None:
    """What meta tensors do not check: whether the operation is implemented
    for these dtypes and its result can be held (``x &= 1`` of floats,
    ``x += 1j``). Run on one-element tensors of the same dtypes; an error of
    any other kind (one element is not a shape the call accepts) is no answer.
    ``x[[1, 2]] = v`` wants v in x's dtype, unless x is an activation
    (``edit``): the engine casts what is written there."""
    if fn is torch.Tensor.__setitem__:
        if not edit:
            _probe_picked(dtype, *args)
        return

    def small(a):
        if isinstance(a, TENSORS):
            return torch.zeros((), dtype=a.dtype)
        if isinstance(a, (list, tuple)):
            return type(a)(small(b) for b in a) if type(a) in (list, tuple) else a
        return a
    try:
        fn(torch.zeros((), dtype=dtype), *small(args), **{k: small(v) for k, v in kwargs.items()})
    except NotImplementedError as e:
        raise NotImplementedError(str(e)) from None
    except RuntimeError as e:
        if "can't be cast" in str(e) or "not implemented for" in str(e):
            raise EditError(str(e)) from None
    except Exception:  # noqa: BLE001 — a shape this probe cannot stand in for
        pass


def _probe_picked(dtype: torch.dtype, key, value) -> None:
    parts = [k for k in (key if isinstance(key, tuple) else (key,)) if isinstance(k, (list, *TENSORS))]
    picked = [k for k in parts if isinstance(k, list) or k.dim()]
    if picked and isinstance(value, TENSORS):
        mask = isinstance(picked[0], TENSORS) and picked[0].dtype == torch.bool
        try:
            torch.zeros(2, dtype=dtype)[torch.ones(2, dtype=torch.bool) if mask else [0, 1]] = \
                torch.zeros(2 if value.numel() > 1 else (), dtype=value.dtype)
        except RuntimeError as e:
            raise EditError(str(e)) from None


def _call_on(func, target: torch.Tensor, args, kwargs, by_keyword: bool = False) -> None:
    """``func`` applied in place to ``target``: as its first argument, or as
    the keyword it was given by (``nn.init.constant_(tensor=x, val=1)``)."""
    if by_keyword:
        first = next(iter(inspect.signature(func).parameters))
        func(**{first: target}, **force(kwargs))
    else:
        func(target, *force(args), **force(kwargs))


def _pure_of(func, name: Optional[str]):
    """The out-of-place form of an in-place function: ``clamp`` of ``clamp_``,
    ``F.leaky_relu`` of ``F.leaky_relu_``; of a call with ``inplace=True``,
    the same call with ``inplace=False``."""
    if name is None:
        return lambda t, *a, **k: func(t, *a, **{**k, "inplace": False})
    if name == "matmul_":
        return torch.matmul
    if name == "apply_":                               # a Python function, element by element
        return lambda t, fn: record(_applied, (t, fn), {}, known=t._meta)
    base = name[:-1]
    f = getattr(torch.Tensor, base, None)
    if callable(f):                                      # a method: called as torch calls it on a ref
        return lambda t, *a, **k: call(f, t, *a, **k)
    for owner in (torch.nn.functional, torch):
        f = getattr(owner, base, None)
        if callable(f):
            return f
    return None


def _applied(x: torch.Tensor, fn) -> torch.Tensor:
    return x.clone().apply_(fn)


def _filled(t: "ActivationRef", value):
    """A value of ``t``'s shape and dtype holding ``value`` (broadcast)."""
    if not isinstance(value, TENSORS):
        return torch.full(tuple(t.shape), value, dtype=t.dtype)
    return value.expand(t.shape) if tuple(value.shape) != tuple(t.shape) else value


def _is_real(x) -> bool:
    """A real number (not complex, not a tensor): a native scale."""
    return isinstance(x, (int, float)) or (isinstance(x, numbers.Real) and not isinstance(x, torch.Tensor))


def _is_scale(x) -> bool:
    """One real factor known now: a number, or a plain 0-d tensor of one that
    is not a parameter (``x *= torch.tensor(0.5)``)."""
    if type(x) is torch.Tensor:
        return x.dim() == 0 and not x.requires_grad and not x.is_complex() and x.dtype != torch.bool
    return _is_real(x)


def _type_name(x) -> str:
    t = type(x)
    return t.__name__ if t.__module__ == "builtins" else f"{t.__module__}.{t.__name__}"


def _is_number(k) -> bool:
    """An integer still to be computed (``x.argmax()``), as an index."""
    return type(k) is ActivationRef and k._meta is not None and not k.dim() \
        and k.dtype != torch.bool and not k.is_floating_point()


def _is_basic(key) -> bool:
    """An index torch gives a view for: integers and slices, no list and no mask."""
    return all(k is None or k is Ellipsis or type(k) is slice or _is_number(k) or address._index(k) is not None
               for k in (key if type(key) is tuple else (key,)))


def _shape_at(t: "ActivationRef", key) -> Optional[torch.Tensor]:
    """The shape of ``t[key]`` where only integers in ``key`` are still to be
    computed (None otherwise): it is that of any other integer."""
    parts = key if type(key) is tuple else (key,)
    if not any(type(k) is ActivationRef for k in parts) or not all(
            _is_number(k) for k in parts if isinstance(k, ActivationRef)) or _lazies([
                k for k in parts if type(k) is slice], []):
        return None
    return meta_of(t._meta[tuple([0 if type(k) is ActivationRef else _to_meta(k) for k in parts])])


def _same_memory(a, b) -> bool:
    """Whether two handles are of the same activation, or the same view of it."""
    if a is b:
        return True
    if type(a) is not ActivationRef:
        return False
    (x, steps), (y, others) = a._view or (a, ()), b._view or (b, ())
    if len(steps) != len(others) or any(s is not o for s, o in zip(steps, others)):
        return False
    if x is y:
        return True
    if not (x._is_place and y._is_place):
        return False
    m, n = address.locations(x), address.locations(y)
    return len(m) == len(n) and all(p.same_place(q) for p, q in zip(m, n))


def _is_view_of(value, base: "ActivationRef", key) -> bool:
    """Whether ``value`` is ``base[key]`` (``key`` None: ``base.detach()``), a
    view of the same activation, just changed in place through ``value``: how
    ``x[..., 5] += v`` ends, after the ``+=``. Nothing is left to do."""
    if type(value) is not ActivationRef or value._view is None or value._wrote != value._now():
        return False
    root, chain = value._view
    func, args, kwargs, index = chain[-1]
    before = ActivationRef._new(root._model, None, None)             # what it is a view of, by its last step
    before._view = (root, chain[:-1])
    if not _same_memory(before if chain[:-1] else root, base):
        return False
    if key is None:
        return func is torch.Tensor.detach
    return func is torch.Tensor.__getitem__ and _is_basic(key) and args[0] == key


def _numpy_ready(v: torch.Tensor) -> torch.Tensor:
    """numpy has no bfloat16: such a value converts as float32."""
    return v.float() if v.dtype == torch.bfloat16 else v


def _get(func, t: ActivationRef):
    """A tensor property: recorded when it is a view of the numbers (``x.T``),
    else read off the handle."""
    name = getattr(getattr(func, "__self__", None), "__name__", "")
    if name in _LAZY_PROPERTIES:
        return record(func, (t,), {})
    if name in _OF_A_REF:
        return _OF_A_REF[name]
    return func(t._m)                                    # by shape and dtype: is_sparse, nbytes


def _autograd_grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False,
                   only_inputs=True, allow_unused=None, is_grads_batched=False,
                   materialize_grads=False):
    """``torch.autograd.grad`` with lazy outputs, and inputs that may be
    activations: one forward and one backward (``Model._grad``)."""
    outs = (outputs,) if isinstance(outputs, TENSORS) else tuple(outputs)
    ins = (inputs,) if isinstance(inputs, TENSORS) else tuple(inputs)
    lazies = [t for t in (*outs, *ins) if type(t) is ActivationRef]
    return _model_of(lazies)._grad(outs, ins, grad_outputs=grad_outputs, retain_graph=retain_graph,
                                   create_graph=create_graph, allow_unused=allow_unused,
                                   is_grads_batched=is_grads_batched,
                                   materialize_grads=materialize_grads)


_SPECIAL: Dict[Any, Callable] = {
    torch.autograd.grad: _autograd_grad,
}
