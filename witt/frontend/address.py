"""
Addresses: where an activation lives, and what editing it records.

Addressing (design record §2): ``root[tokens][layers].module``. Each ``[]``
binds the next axis, left to right; a tuple binds several (``p[3, 5]`` is
``p[3][5]``). The module is exactly one name, by attribute or by key
(``p[3][5].resid_post``, ``p[3][5]["resid_post"]``). Every step is an
``ActivationRef`` (``ref.py``); what the hierarchy is rooted in (a prompt, a
generation, a group) is in ``roots.py`` and ``group.py``.

    p                    depth 0: the root
    p[3]                 depth 1: tokens bound
    p[3][5]              depth 2: tokens and layers bound; a reusable prefix
    p[3][5].resid_post   depth 3: a place, used as a tensor

What a ref points at is a ``Location``: root, version, token and layer
selectors, module, and a feature slice. It is flat: a narrower one (``p[3]``
to ``p[3][5]``; of a place, ``x[2]``, ``x[..., :8]``, one attention head) is
another Location of the same root, never a pointer to the wider one. Selectors
stay symbolic, so a selection torch would have to copy (``x[[3, 9, 14]]`` of
tokens) is still a place.

Versions (§4). A prompt owns an ordered list of patches; its version is their
number. An address snapshots the version when it is first narrowed from the
prompt, so an activation read through it keeps the value of that moment, as a
tensor computed at that line would. An in-place operation appends a patch to
the newest version, and the ref it was made through then shows the edited
state, as a tensor modified in place does.

A value has shape (token?, layer?, *features): the addressing order, with a
single index dropping its axis. Features are one axis, except at the attention
sites: ``attn_z`` is (heads, head_dim) and ``attn_pattern`` (heads, keys).
"""
from __future__ import annotations

import operator
import sys
import weakref
from typing import Callable, List, Optional, Sequence, Tuple

import torch

from .. import edits, ir
from ..core.sites import LAST_LAYER_MODULES, MODULES
from ..errors import CompileError, SiteError
from ..packing import version
from . import ref as ref_module
from .ref import TENSORS, ActivationRef, meta

# ---------------------------------------------------------------------------
# Locations
# ---------------------------------------------------------------------------


class Location:
    """What a ref points at in a root's hidden states, as of a version: tokens,
    then layers, then the module (``depth`` of them bound). Holds no values."""

    __slots__ = ("root", "version", "tokens", "layers", "module", "cols", "feat", "lead")

    def __init__(self, root, version: int, tokens: ir.Sel, layers: Optional[ir.Sel] = None,
                 module: Optional[str] = None, cols: Optional[Tuple[int, int]] = None,
                 feat: Optional[Sequence[int]] = None):
        self.root, self.version = root, version
        self.tokens, self.layers, self.module, self.cols = tokens, layers, module, cols
        #: the value's trailing shape: (width,), or (heads, width per head)
        self.feat: Tuple[int, ...] = ()
        #: the value's leading shape (token?, layer?); None: positions not computed yet
        self.lead: Optional[Tuple[int, ...]] = None
        if module is None:
            return                                       # an address: no value, no shape
        spec = root._model.spec
        self.feat = tuple(feat) if feat is not None else spec.feature_shape(module, root._key_count())
        count = root._token_count(tokens)
        if count != "unknown":
            lead = [] if count is None else [count]
            if not layers.is_scalar:
                lead.append(len(ir.resolve_layers(layers, spec.n_layers)))
            self.lead = tuple(lead)

    @property
    def depth(self) -> int:
        return 1 + (self.layers is not None) + (self.module is not None)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.lead + self.feat

    @property
    def open_ended(self) -> bool:
        """Covers positions a generation will produce (``witt.GEN``, ``witt.ALL``)."""
        return (self.root._run_id is None and isinstance(self.tokens, ir.Slice)
                and self.tokens.stop is None)

    def at(self, version: int) -> "Location":
        return Location(self.root, version, self.tokens, self.layers, self.module, self.cols, self.feat)

    def same_place(self, other: "Location") -> bool:
        return (self.root is other.root and self.tokens == other.tokens and self.layers == other.layers
                and self.module == other.module and self.cols == other.cols and self.feat == other.feat)

    def region(self) -> ir.Region:
        return ir.Region(self.root._ir_prompt.id, self.tokens, self.layers, self.module, self.cols)

    def read(self, transform=None, grad: bool = False) -> ir.Read:
        region, t = self.region(), self.tokens
        if self.open_ended:
            # A prompt's open-ended selection reads the prompt's own positions:
            # what else is computed with it must not change its value.
            n = len(self.root)
            if t.start >= n:
                raise CompileError(self.unreadable())
            region = ir.Region(region.prompt, ir.Slice(t.start, n), region.layers,
                               region.module, region.cols)
        return ir.Read(region, self.version, self.root._run_id, transform, grad)

    def node(self) -> ir.Value:
        rd = self.read()
        return rd if len(self.feat) == 1 else ir.Apply(_unflatten, (rd, self.feat))

    def unreadable(self) -> str:
        return (f"{self.label()} names positions a generation of the prompt will produce: edit "
                f"them here, and read them through the generation (g = p.generate(n); "
                f"g[:][layer].{self.module})")

    def label(self) -> str:
        """The address as it would be written."""
        out = f"{self.root._label()}[{ir.fmt(self.tokens)}]"
        if self.layers is not None:
            out += f"[{ir.fmt(self.layers)}]"
        if self.module is not None:
            out += f".{self.module}"
        if self.cols is not None:
            out += f"[..., {self.cols[0]}:{self.cols[1]}]"
        return out + f" @v{self.version}"

    # -- narrowing: tensor indexing that is still an address ---------------------------
    def axes(self) -> List[Tuple[str, Optional[int]]]:
        """(kind, size) of each axis of the value; the token axis of positions
        not computed yet has no size."""
        out: List[Tuple[str, Optional[int]]] = []
        if not self.tokens.is_scalar:
            out.append(("tokens", None if self.lead is None else self.lead[0]))
        if not self.layers.is_scalar:
            out.append(("layers", len(ir.resolve_layers(self.layers, self.root._model.spec.n_layers))))
        out.extend(("heads", n) for n in self.feat[:-1])
        out.append(("feat", self.feat[-1]))
        return out

    def narrow(self, key) -> Optional["Location"]:
        """The place ``value[key]`` is, when the key picks tokens, layers, heads
        or a run of features (by index, slice, or a list of distinct tokens or
        layers); None when it does not name a place (a mask, a computed index,
        a single feature, two lists pairing up): the value is then indexed."""
        axes = self.axes()
        key = _expand(key, len(axes))
        if key is None:
            return None
        tokens, layers, cols, feat = self.tokens, self.layers, self.cols, list(self.feat)
        lists = 0
        for (kind, n), k in zip(axes, key):
            if type(k) is slice and k == slice(None):
                continue
            if kind == "tokens":
                if self.open_ended or n is None:
                    return None
                tokens = _compose(self.root._positions(self.tokens), k)
                if tokens is None:
                    return None
                lists += isinstance(tokens, ir.Items)
            elif kind == "layers":
                n_layers = self.root._model.spec.n_layers
                layers = _compose(list(ir.resolve_layers(self.layers, n_layers)), k)
                if layers is None:
                    return None
                lists += isinstance(layers, ir.Items)
            elif kind == "heads":
                w, c0 = feat[-1], cols[0] if cols is not None else 0
                one = _index(k)
                if one is not None:
                    h = _in_range(one, n)
                    cols, feat = (c0 + h * w, c0 + (h + 1) * w), feat[1:]
                elif type(k) is slice:
                    a, b, step = k.indices(n)
                    if step != 1 or a >= b:
                        return None
                    cols, feat = (c0 + a * w, c0 + b * w), [b - a, w]
                else:
                    return None
            else:                                       # the last axis: a run of features
                if len(feat) > 1 or type(k) is not slice:
                    return None
                a, b, step = k.indices(n)
                if step != 1 or a >= b:
                    return None
                c0 = cols[0] if cols is not None else 0
                cols, feat = (c0 + a, c0 + b), [b - a]
        if lists > 1:
            return None
        return Location(self.root, self.version, tokens, layers, self.module, cols, feat)


def _unflatten(x: torch.Tensor, feat: Tuple[int, ...]) -> torch.Tensor:
    return x.reshape(*x.shape[:-1], *feat)


def _expand(key, n: int) -> Optional[tuple]:
    """An index key as one component per axis; None if it adds an axis."""
    key = key if type(key) is tuple else (key,)
    if any(k is None for k in key):
        return None
    dots = [i for i, k in enumerate(key) if k is Ellipsis]
    if len(dots) > 1:
        return None                                      # torch's own reading of it, on the value
    if dots:
        fill = n - (len(key) - 1)
        if fill < 0:
            raise IndexError(f"too many indices for a tensor of dimension {n}")
        key = key[:dots[0]] + (slice(None),) * fill + key[dots[0] + 1:]
    if len(key) > n:
        raise IndexError(f"too many indices for a tensor of dimension {n}")
    return key + (slice(None),) * (n - len(key))


def _index(k) -> Optional[int]:
    """``k`` as one integer index, or None."""
    if isinstance(k, (bool, ActivationRef)):             # a computed index: of the value
        return None
    if isinstance(k, int):
        return k
    if isinstance(k, torch.Tensor):
        if k.dim() or k.dtype == torch.bool or k.is_floating_point():
            return None
        return int(k)
    try:
        return operator.index(k)                         # numpy integers and the like
    except TypeError:
        return None


def _in_range(i: int, n: int) -> int:
    j = i + n if i < 0 else i
    if not 0 <= j < n:
        raise IndexError(f"index {i} is out of bounds for an axis of size {n}")
    return j


def _compose(current: List[int], k) -> Optional[ir.Sel]:
    """A selection of ``current`` (absolute tokens or layers) by one index
    component, as a selector; None when it is not one (a mask, a step, a repeat)."""
    n = len(current)
    one = _index(k)
    if one is not None:
        return ir.Index(current[_in_range(one, n)])
    if type(k) is slice:
        a, b, step = k.indices(n)
        if step != 1 or a >= b:
            return None
        sub = current[a:b]
    elif isinstance(k, (list, tuple, range)) or (
            isinstance(k, torch.Tensor) and k.dim() == 1
            and k.dtype != torch.bool and not k.is_floating_point()):
        idx = k.tolist() if isinstance(k, torch.Tensor) else list(k)
        if not idx or any(isinstance(i, bool) or not isinstance(i, int) for i in idx):
            return None
        idx = [_in_range(i, n) for i in idx]
        if len(set(idx)) != len(idx):
            return None
        return ir.Items([current[i] for i in idx])
    else:
        return None
    if sub == list(range(sub[0], sub[-1] + 1)):
        return ir.Slice(sub[0], sub[-1] + 1)
    return ir.Items(sub)


# ---------------------------------------------------------------------------
# Refs at each depth: addresses, places
# ---------------------------------------------------------------------------

def address_at(loc: Location) -> ActivationRef:
    """The ref of an address still missing its module (depth 1 or 2)."""
    t = object.__new__(ActivationRef)
    d = t.__dict__
    d["_model"], d["_prefix"] = loc.root._model, loc
    return t


def place(loc: Location) -> ActivationRef:
    """The ref of a place (depth 3): the activation there, used as a tensor.
    Positions that do not exist yet (``p[witt.GEN]``) can be edited, not read."""
    model = loc.root._model
    if loc.lead is None:
        t = ActivationRef._new(model, None, None, (loc.root,))
        t.__dict__["_why"] = (loc.unreadable(), CompileError)
    else:
        t = ActivationRef._new(model, loc.node(), meta(loc.shape, model.dtype), (loc.root,))
    t.__dict__["_loc"] = loc
    return t


def bind(ref: ActivationRef, key) -> ActivationRef:
    """``ref[key]`` of an address: each component binds the next axis; once the
    module is bound, the rest index the value."""
    if type(key) is not tuple:
        return ref._bind(key)
    out = ref
    for k in key:
        out = out._bind(k) if out._meta is None and out._why is None else out[k]
    return out


def bind_next(pre: Location, key) -> ActivationRef:
    """An address with tokens bound, one axis further: layers, then the module."""
    root = pre.root
    if pre.layers is None:
        if isinstance(key, str):
            if key in LAST_LAYER_MODULES:                # p[-1]["logits"], as p[-1].logits
                return bind_next(Location(root, pre.version, pre.tokens, ir.Index(-1)), key)
            raise SiteError(f"bind a layer before the module {key!r} "
                            f"(addressing is root[tokens][layers].module)")
        layers = ir.sel(key)
        ir.resolve_layers(layers, root._model.spec.n_layers)         # a bad layer fails here
        return address_at(Location(root, pre.version, pre.tokens, layers))
    if not isinstance(key, str):
        raise SiteError(f"the third axis is the module, by name; got {key!r}")
    return place(Location(root, pre.version, pre.tokens, pre.layers,
                          root._check_module(key, pre.layers)))


class _NoSuchModule(SiteError, AttributeError):
    """A SiteError that ``hasattr`` and ``getattr(x, name, default)`` understand."""


def module(ref: ActivationRef, name: str) -> ActivationRef:
    """``address.name``: binds the module."""
    depth = ref.depth
    if name in MODULES:
        if depth is None or depth < 1:
            raise AttributeError(f"{name} is read at tokens and a layer: "
                                 f"p[tokens][layers].{name} (e.g. p[-1][5].{name})")
        return ref._bind(name)
    if depth == 2:
        raise _NoSuchModule(f"unknown module {name!r}; valid: {', '.join(MODULES)}")
    if depth is None or depth < 1:
        raise AttributeError(f"{type(ref).__name__!r} object has no attribute {name!r}")
    raise AttributeError(f"{name!r}: an address has no values until it names a module "
                         f"(root[tokens][layers].module)")


def describe(ref: ActivationRef) -> str:
    """The repr of a ref that has no value: an address, or an edit-only place."""
    if ref._why is not None:
        labels = ", ".join(loc.label() for loc in locations(ref)[:3])
        return f"<{labels}: edit-only. {ref._why[0]}>"
    if ref._group is not None:
        return f"ActivationRef({len(ref._group)} x {ref._group[0]!r})"
    pre = ref._prefix
    return f"ActivationRef({pre.label()})"


def locations(ref: ActivationRef) -> List[Location]:
    """The places a ref names (a group's: every member's)."""
    if ref._group is not None:
        return [loc for m in ref._group for loc in locations(m)]
    if ref._loc is None:
        raise TypeError("this edit applies to an activation (p[tokens][layers].module), "
                        "not to a value computed from one")
    return [ref._loc]


def trace(ref: ActivationRef) -> tuple:
    """The trace of a place: the edits that wrote one of its units, in the
    order written, as of the edits the place saw (``witt.sheet``)."""
    from ..compile import token_positions
    from ..sheet import sheet_of
    if not ref._is_place:
        raise AttributeError("'edits' is of a prompt (every edit made to it) or of an activation "
                             "(p[tokens][layers].module: the edits that wrote it)")
    out: list = []
    for loc in locations(ref):
        root = loc.root
        prompt, spec, prompts = root._ir_prompt, root._model.spec, root._model._prompts
        sheet = sheet_of(prompt)
        pos = token_positions(loc.tokens, len(prompt))
        numbers = set()
        for layer in ir.resolve_layers(loc.layers, spec.n_layers):
            numbers.update(sheet.trace(loc.version, pos, layer, loc.module, prompts, spec, loc.cols))
        out.extend(sheet.describe(sorted(numbers)))
    return tuple(out)


def view(t: ActivationRef, key) -> Optional[ActivationRef]:
    """The place ``t[key]`` is, as a view of ``t``: an edit through either is
    seen by both, as with a tensor and a slice of it. None when the key does
    not name a place (``Location.narrow``)."""
    if t._group is not None:
        out = group_getitem(t, key)
        return out if out is not NotImplemented and out._is_place else None
    sub = t._loc.narrow(key)
    if sub is None:
        return None
    out = place(sub)
    _join(out, t)
    return out


def narrower(t: ActivationRef, key) -> ActivationRef:
    """``t[key]`` of an edit-only place: a narrower place (heads, layers, a
    run of features; of a group, its members first), or its error."""
    why, error = t._why
    if t._group is not None:
        out = _index_members(t._group, key)
        if out is NotImplemented:
            raise error(f"this index does not name members of the group. {why}")
        return out
    sub = t._loc.narrow(key)
    if sub is None:
        raise error(f"this index does not name a place that can be edited. {why}")
    out = place(sub)
    _join(out, t)
    return out


def _join(handle: ActivationRef, base: ActivationRef) -> None:
    """``handle`` is edited whenever ``base`` (or a view of it) is: they are one
    family, as tensors sharing memory are."""
    family = base._family
    if family is None:
        family = base._family = [weakref.ref(base)]
    if handle._group is None:
        handle._family = family
    family.append(weakref.ref(handle))


def advance(ref: ActivationRef) -> None:
    """After an edit through ``ref``: it, and every view of the same memory,
    now show the root's newest version."""
    edited = ref._group if ref._group is not None else [ref]
    handles = {id(ref): ref}
    for t in [*edited, ref]:
        family = t._family
        if family is None:
            handles[id(t)] = t
            continue
        live = [r for r in family if r() is not None]
        family[:] = live
        for r in live:
            h = r()
            if h is not None:
                handles[id(h)] = h
    stacks, views = [], []
    for h in handles.values():
        if h._view is not None:
            views.append(h)                              # after what they view
        elif h._group is not None:
            stacks.append(h)                             # after its members
        elif h._loc is None:
            continue                                     # a value now (made trainable): its own
        else:
            loc = h._loc.at(h._loc.root.version)
            h._loc, h._value = loc, None
            if h._meta is not None:
                h._node = loc.node()
    for h in stacks:
        if h._meta is not None:
            h._node, h._value = ir.Apply(torch.stack, ([m._node for m in h._group],)), None
    for h in views:
        root, chain = h._view
        h._node, h._value, h._red = ref_module._replay(root, chain)._node, None, None


def is_current(value, ref: ActivationRef) -> bool:
    """Whether ``value`` is the place ``ref`` itself as it is now: assigning it
    back changes nothing (how ``p[3][5].resid_post += v`` ends, after the ``+=``)."""
    if not isinstance(value, ActivationRef) or not value._is_place:
        return False
    a, b = locations(value), locations(ref)
    return len(a) == len(b) and all(x.same_place(y) and x.version == x.root.version
                                    for x, y in zip(a, b))


def require_closed(place, what: str) -> None:
    """An edit computed from the activation's own value needs that value: it
    cannot apply at positions a generation has yet to produce."""
    for loc in locations(place):
        if loc.open_ended or loc.lead is None:
            raise TypeError(
                f"{what} needs the activation's own value, and {loc.label()} covers positions "
                f"a generation will produce. There, use an edit computed where the activation "
                f"is: +=, *= by a number, zero_(), fill_(), = a constant, project_out_(), "
                f"clamp_along_(), add_normed_(), add_lowrank_(), set_features_(), scale_features_()")


def edit(place, op: str, value=None, scale: float = 1.0) -> None:
    """Record one edit at a place (every member of a group; a value with a
    leading member axis gives row i to member i)."""
    locs = locations(place)
    values = _per_member(place, value) if len(locs) > 1 else [value]
    for loc, v in zip(locs, values):
        loc.root._write(loc, op, v, scale)
    advance(place)


def _per_member(place, value) -> list:
    """Row i for member i when the value has a leading member axis, else the value."""
    members = place._group
    n = len(members)
    if type(value) is ActivationRef and value._group is not None and len(value._group) == n:
        return list(value._group)
    if value is None or isinstance(value, (int, float)) or not isinstance(value, TENSORS):
        return [value] * n
    first = members[0]
    member_shape = None if first._meta is None else first.shape
    if value.dim() >= 1 and value.shape[0] == n and (
            member_shape is None or value.dim() == len(member_shape) + 1):
        return [value[i] for i in range(n)]
    return [value] * n


# ---------------------------------------------------------------------------
# Edits that prepare their value from the place
# ---------------------------------------------------------------------------

def clamp_value(directions, min=None, max=None) -> torch.Tensor:
    """Rows [u | lo | hi] of a ``clamp`` edit: unit directions and their bounds."""
    u = torch.as_tensor(directions, dtype=torch.float32)
    u = u.reshape(-1, u.shape[-1])
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    if u.shape[0] > 1 and not torch.allclose(u @ u.T, torch.eye(u.shape[0]), atol=1e-4):
        raise ValueError("clamp_along_ directions must be orthogonal")

    def bound(b, inf: float) -> torch.Tensor:
        return (torch.full((u.shape[0],), inf) if b is None
                else torch.as_tensor(b, dtype=torch.float32).expand(u.shape[0]))
    return torch.cat([u, bound(min, -float("inf"))[:, None], bound(max, float("inf"))[:, None]], dim=1)


def route(place, on=(), off=(), eps: float = 1e-2):
    locs = locations(place)
    if any(loc.module != "router_logits" for loc in locs):
        raise TypeError("route_ edits router_logits: p[tokens][layer].router_logits")
    if set(on) & set(off):
        raise ValueError("an expert is both on and off")
    code = torch.zeros(locs[0].root._model.spec.n_experts + 1)
    code[list(on)] = 1.0
    code[list(off)] = -1.0
    code[-1] = eps
    return place._edit("route", code[None])


def block(place, keys=None):
    """Attention knockout: one (heads, keys) mask per location, from its head
    and key selection."""
    for loc in locations(place):
        if loc.module != "attn_pattern":
            raise TypeError("block_ edits attention patterns: p[tokens][layer].attn_pattern")
        K, H = loc.root._key_count(), loc.root._model.spec.n_heads
        c0, c1 = loc.cols or (0, H * K)
        if c0 % K == 0 and c1 % K == 0:                  # whole heads
            heads, picked = slice(c0 // K, c1 // K), None
        elif c0 // K == (c1 - 1) // K:                   # a run of keys of one head
            heads, picked = slice(c0 // K, c0 // K + 1), range(c0 % K, c0 % K + c1 - c0)
        else:
            raise ValueError("block_ takes whole heads, or a run of keys of one head")
        if keys is not None and picked is not None:
            raise ValueError("the keys are already selected by the index; block_() takes none then")
        ks = picked if keys is None else keys
        mask = torch.zeros(H, K)                         # by head and key position: valid for any run
        idx = slice(None) if ks is None else torch.as_tensor(list(ks), dtype=torch.long)
        if ks is not None and idx.numel() and not (0 <= int(idx.min()) and int(idx.max()) < K):
            raise IndexError(f"key positions run over [0, {K})")
        mask[heads, idx] = 1.0
        free = torch.cummax((mask == 0).int(), dim=1).values.bool()   # a free key at or before
        for q in loc.root._positions(loc.tokens):
            starved = (~free[:, min(q, K - 1)]).nonzero().flatten().tolist()
            if starved:
                raise ValueError(f"the block leaves query {q} no key to attend to in head "
                                 f"{starved[0]} (every key up to it is blocked)")
        whole = Location(loc.root, loc.version, loc.tokens, loc.layers, loc.module)
        loc.root._write(whole, "block", mask, 1.0)
    advance(place)
    return place


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------

def assign(ref, value) -> None:
    """``place = value``: a ``set``, unless the value is the place itself, just
    edited in place (``p[3][5].resid_post += v`` assigns the result back)."""
    if not (isinstance(ref, ActivationRef) and ref._is_place):
        raise TypeError("assign to an activation (root[tokens][layers].module), not to a value")
    if not is_current(value, ref):
        if not isinstance(value, (torch.Tensor, ActivationRef, int, float)):
            try:
                value = torch.as_tensor(value)           # an array, a list: as a tensor
            except (TypeError, ValueError, RuntimeError):
                raise TypeError(f"an activation is set to a tensor or a number, not "
                                f"{type(value).__name__}") from None
        if ref._meta is None or ref._view is not None:
            ref.copy_(value)
        else:
            ref._edit("set", value)                      # checked against the address (value_for)


# ---------------------------------------------------------------------------
# Prompt groups: a leading member axis
# ---------------------------------------------------------------------------

def group(members: List[ActivationRef]) -> ActivationRef:
    """The same address in every member of a prompt group."""
    t = ActivationRef._new(members[0]._model, None, None)
    t.__dict__["_group"] = list(members)
    return t


def each(members: List[ActivationRef], bind_one: Callable) -> ActivationRef:
    """A group's address with its next axis bound in every member; with the
    module bound, the members' activations stacked."""
    out = [bind_one(m) for m in members]
    return group(out) if out[0]._is_address else stacked(out)


def stacked(members: List[ActivationRef]) -> ActivationRef:
    """The same place (or value) in every member of a group, stacked along a
    leading member axis. Members whose shapes differ cannot be stacked: as
    places they can still be edited together."""
    readable = all(m._meta is not None for m in members)
    shapes = {tuple(m.shape) for m in members} if readable else set()
    first = members[0]
    places = all(m._is_place for m in members)
    if readable and len(shapes) == 1:
        out = ActivationRef._new(first._model, ir.Apply(torch.stack, ([m._node for m in members],)),
                                 meta((len(members),) + tuple(first.shape), first.dtype), tuple(members))
    else:
        if readable:
            why = (f"the members' selections differ in shape {sorted(shapes)}: a ragged token "
                   f"selection cannot be stacked (no padding by design)", ValueError)
        else:
            why = next(m for m in members if m._meta is None)._why
        if not places:
            raise why[1](why[0])
        out = ActivationRef._new(first._model, None, None, tuple(members))
        out._why = why
    out._group, out._places = list(members), places
    if places:
        for m in members:                                # an edit of a member shows in the stack
            _join(out, m)
    return out


def group_getitem(t: ActivationRef, key):
    """Index a group's stacked tensor: the first axis picks members, the rest
    index each member (so a place stays a place, and a reduction stays where
    the activation lives). NotImplemented: index the stacked value instead."""
    return _index_members(t._group, key)


def _index_members(members: list, key):
    key = key if type(key) is tuple else (key,)
    if not key or key[0] is Ellipsis or key[0] is None:
        return NotImplemented
    first, rest = key[0], key[1:]
    one = _index(first)
    if one is not None:
        m = members[_in_range(one, len(members))]
        return m[rest] if rest else m
    if type(first) is slice:
        chosen = members[first]
    elif isinstance(first, (list, range)) and all(isinstance(i, int) and not isinstance(i, bool)
                                                 for i in first):
        chosen = [members[_in_range(i, len(members))] for i in first]
    else:
        return NotImplemented
    if not chosen:
        return NotImplemented
    if not rest:
        return stacked(chosen)
    parts = [m[rest] for m in chosen]
    if not all(isinstance(p, ActivationRef) for p in parts):
        return NotImplemented
    return stacked(parts)


def value_for(loc: Location, op: str, value):
    """A patch value as the IR holds it: checked against the place's shape at
    the line that writes it, and flat along the features."""
    if value is None:
        return None, None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return ir.as_value(value), None
    lazy = isinstance(value, ActivationRef)
    if lazy and value._meta is None:
        raise value._no_value()
    if not lazy and not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    if not lazy and value.device.type == "meta":
        raise TypeError("the value has no data (a meta tensor)")
    if op in edits.ROW_VALUED:
        target = _value_shape(loc)
        if not edits.broadcasts(tuple(value.shape), target):
            hint = (" (positions a generation will produce take one value for every token)"
                    if loc.open_ended or loc.lead is None else "")
            raise ValueError(f"a value of shape {tuple(value.shape)} does not broadcast to "
                             f"{loc.label()}, of shape {target} (token? layer? features){hint}")
        if len(loc.feat) > 1:                           # (heads, width) -> one flat feature axis
            k = len(loc.feat)
            full = torch.broadcast_shapes(tuple(value.shape), loc.feat)
            value = value.expand(full).reshape(*full[:-k], -1)
    return (value._node if lazy else ir.Const(value, version(value))), (value if lazy else None)


def _value_shape(loc: Location) -> Tuple[int, ...]:
    """What a row-valued edit's value broadcasts to: the place's shape, with
    one row standing for every token of an open-ended selection."""
    if not (loc.open_ended or loc.lead is None):
        return loc.shape
    lead = [] if loc.tokens.is_scalar else [1]
    if not loc.layers.is_scalar:
        lead.append(len(ir.resolve_layers(loc.layers, loc.root._model.spec.n_layers)))
    return tuple(lead) + loc.feat


__all__ = ["Location", "address_at", "advance", "assign", "bind", "bind_next", "block", "clamp_value",
           "describe", "each", "edit", "group", "group_getitem", "is_current", "locations", "module",
           "narrower", "place", "require_closed", "route", "stacked", "trace", "value_for", "view"]

ref_module.address = sys.modules[__name__]            # ref.py addresses through this module
