"""
The intermediate representation: what the frontend lowers into.

The vocabulary is the frontend design record's (docs/frontend-design-record.md):

* a **Prompt** owns an ordered list of **Patches**; its version is the number
  of patches, and version *v* means "the first *v* patches applied";
* a **Region** is ``prompt[tokens][layers][module]`` — token and layer are
  tensor axes taking selectors, module is a single name;
* a **Read** is a region at a version (the frontend's snapshot view);
* a **Value** is the lowered lazy graph: constants, reads, and torch
  operations over them.

Nothing here knows about SGLang, flat batches, or KV caches.
"""
from __future__ import annotations

import itertools
import operator

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

from . import edits
from .core.sites import MODULES, SiteError
from .errors import CompileError
from .packing import version
from .transforms import Transform

# ---------------------------------------------------------------------------
# Selectors — one axis, one selection. A scalar selector drops its axis.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Index:
    """A single element. Negative values count from the end of the axis
    (for tokens, the end of the prompt)."""
    i: int
    is_scalar = True


@dataclass(frozen=True)
class Slice:
    """A half-open run. ``stop=None`` is open-ended; on the token axis that
    includes every generated position."""
    start: int = 0
    stop: Optional[int] = None
    is_scalar = False


@dataclass(frozen=True)
class Items:
    """Explicit elements, in the order given."""
    items: Tuple[int, ...]
    is_scalar = False

    def __init__(self, items: Sequence[int]):
        try:
            items = tuple(operator.index(i) for i in items)    # 1.7 is no position
        except TypeError:
            raise TypeError(f"positions are integers, not {list(items)!r}") from None
        if len(set(items)) != len(items):
            twice = next(i for i in items if items.count(i) > 1)
            raise ValueError(f"the selection names {twice} twice; select each element once "
                             "(and index the computed value to repeat it)")
        object.__setattr__(self, "items", items)


Sel = Union[Index, Slice, Items]


@lru_cache(maxsize=1 << 14)
def resolve_layers(s: Sel, n: int) -> Tuple[int, ...]:
    """The layers a selector names in an n-layer model (pure, so cached: sweeps
    repeat selectors)."""
    if isinstance(s, Index):
        out: Tuple[int, ...] = (s.i + n if s.i < 0 else s.i,)
    elif isinstance(s, Slice):
        start = s.start + n if s.start < 0 else s.start
        stop = n if s.stop is None else (s.stop + n if s.stop < 0 else s.stop)
        if not 0 <= start <= stop <= n:
            raise SiteError(f"layer slice {s.start}:{s.stop} out of range for {n} layers")
        if start == stop:
            raise SiteError(f"the layer selection ({fmt(s)}) names no layer: select at least one")
        return tuple(range(start, stop))
    else:
        out = tuple(i + n if i < 0 else i for i in s.items)
    if any(not 0 <= i < n for i in out):
        raise SiteError(f"layer {fmt(s)} out of range: this model has {n} layers, 0 to {n - 1}")
    if len(set(out)) != len(out):
        raise SiteError(f"layers {fmt(s)} name a layer twice in a {n}-layer model")
    return out


def fmt(s: Sel) -> str:
    """A selector as it would be written in brackets."""
    if isinstance(s, Index):
        return str(s.i)
    if isinstance(s, Slice):
        return f"{s.start}:{'' if s.stop is None else s.stop}"
    return str(list(s.items))


def sel(key) -> Sel:
    """Build a selector from what a user would put in brackets."""
    if isinstance(key, (Index, Slice, Items)):
        return key
    if isinstance(key, bool):
        raise TypeError("bool is not a selector")
    if isinstance(key, int):
        return Index(key)
    if isinstance(key, slice):
        if key.step not in (None, 1):
            raise ValueError("stepped slices are not supported")
        return Slice(0 if key.start is None else key.start, key.stop)
    if isinstance(key, torch.Tensor):
        if key.dtype == torch.bool:
            raise TypeError(_MASK)
        if key.is_floating_point():
            raise TypeError("positions are integers, not a floating-point tensor")
        if key.dim() == 0:
            return Index(int(key))                 # a 0-d index drops its axis, as in torch
        key = key.flatten().tolist()
    if isinstance(key, (list, tuple, range)):
        if any(isinstance(i, bool) for i in key):
            raise TypeError(_MASK)
        return Items(list(key)) if len(key) else Slice(0, 0)      # [] selects nothing, like 3:3
    try:
        return Index(operator.index(key))          # numpy integers and the like
    except TypeError:
        whole = ": tokens and layers are counted in whole numbers (7 // 2 is one)" if isinstance(key, float) else ""
        raise TypeError(f"cannot select with {type(key).__name__}{whole}") from None


_MASK = ("a boolean mask is not a selector (its True and False would be read as positions 1 "
         "and 0); select the positions it marks: mask.nonzero().flatten().tolist()")


# ---------------------------------------------------------------------------
# Regions and values
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Region:
    """``prompt[tokens][layers][module]``, optionally a feature slice of it
    (e.g. one head of attn_z: cols = (h * d_head, (h + 1) * d_head))."""

    prompt: str
    tokens: Sel
    layers: Sel
    module: str
    cols: Optional[Tuple[int, int]] = None

    def __post_init__(self):
        if self.module not in MODULES:
            raise ValueError(f"unknown module {self.module!r}; valid: {', '.join(MODULES)}")


class Value:
    """A node of the lowered lazy graph."""


@dataclass(frozen=True, eq=False)
class Const(Value):
    """A tensor the caller wrote into an expression or an edit. The code
    behaves as if that line had run at once, so the tensor must still hold
    what it held then: ``version`` is its in-place version counter at that
    moment, checked when the value is used. A tensor that requires grad is a
    parameter, read as it is when the model runs (an optimizer steps it)."""
    tensor: torch.Tensor
    version: Optional[int] = None

    def current(self) -> torch.Tensor:
        t = self.tensor
        if self.version is not None and version(t) != self.version and not t.requires_grad:
            raise CompileError(
                f"a tensor of shape {tuple(t.shape)} was modified in place after it was used in "
                f"an edit or an expression that has not been computed yet. witt computes later, "
                f"and would read the modified tensor: pass a copy (x.clone()) where you used "
                f"it, or compute before modifying it")
        return t


@dataclass(frozen=True)
class Read(Value):
    """A region of a prompt as of a version — the frontend's snapshot view.

    run: a generation's id when the read covers its generated positions (the
    read then comes from that sample); None reads prompt positions of any run.
    transform: reduction applied where the activation lives (``witt.transforms``).
    grad: also return a probe, for gradients w.r.t. this activation.
    """
    region: Region
    version: int
    run: Optional[str] = None
    transform: Optional[Transform] = None
    grad: bool = False


@dataclass(frozen=True, eq=False)
class Apply(Value):
    """A torch operation over values, evaluated once its reads are materialized."""
    fn: Callable
    args: Tuple[Any, ...] = ()
    kwargs: Dict[str, Any] = field(default_factory=dict)


def as_value(x) -> Value:
    if isinstance(x, Value):
        return x
    node = getattr(x, "_node", None)                      # a lazy tensor holds its node
    if isinstance(node, Value):
        return node
    if isinstance(x, torch.Tensor):
        return Const(x)
    if isinstance(x, (int, float)):
        return Const(torch.tensor(float(x)))
    raise TypeError(f"cannot use {type(x).__name__} as a value")


def children(x: "Apply"):
    """The values among an operation's arguments, nested ones included (an index
    key is a tuple that may hold a list)."""
    stack = list(x.args) + list(x.kwargs.values())
    while stack:
        a = stack.pop()
        if isinstance(a, Value):
            yield a
        elif isinstance(a, (list, tuple)):
            stack.extend(a)
        elif isinstance(a, dict):
            stack.extend(a.values())


def reads_in(v) -> List[Read]:
    """Every Read leaf of a value graph."""
    out: List[Read] = []
    stack, seen = [v], set()
    while stack:
        x = stack.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        if isinstance(x, Read):
            out.append(x)
        elif isinstance(x, Apply):
            stack.extend(children(x))
    return out


def requires_grad(v) -> bool:
    """Whether a value graph contains a constant that requires grad."""
    stack, seen = [v], set()
    while stack:
        x = stack.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        if isinstance(x, Const) and isinstance(x.tensor, torch.Tensor) and x.tensor.requires_grad:
            return True
        if isinstance(x, Apply):
            stack.extend(children(x))
    return False


# ---------------------------------------------------------------------------
# Patches and prompts
# ---------------------------------------------------------------------------

#: Every edit a patch can ask for (``feedback`` is the compiler's, for latent steps).
PATCH_OPS = tuple(k for k, v in edits.KIND.items() if v.patchable)


class Mark:
    """The identity of one edit. A clone's copy of the edit carries the same
    mark, so what is found out about the edit once (that it is valid) holds
    for every prompt that has it."""

    __slots__ = ("uid", "checked", "__weakref__")
    _uids = itertools.count(1)                    # 0 is "no edit"

    def __init__(self):
        self.uid = next(Mark._uids)
        self.checked = False                      # the compiler has validated the edit (once is enough)

    def __repr__(self) -> str:
        return f"Mark({self.uid})"


@dataclass(frozen=True)
class Patch:
    """One edit (``witt.edits``), as it is recorded on its prompt: once, for
    its whole region. ``value`` is the new value (set; put: NaN where the
    activation is left alone), the delta (add), the factors (mul), the
    direction(s) to remove (project_out), a packed matrix or a mask; ``scale``
    is the factor (scale). ``mark`` is which edit it is."""

    region: Region
    op: str
    value: Optional[Value] = None
    scale: float = 1.0
    mark: Mark = field(default_factory=Mark, compare=False, repr=False)

    def __post_init__(self):
        if self.op not in PATCH_OPS:
            raise ValueError(f"unknown patch op {self.op!r}; valid: {PATCH_OPS}")
        if self.op != "scale" and self.value is None:
            raise ValueError(f"{self.op} needs a value")


@dataclass
class Prompt:
    """A tokenized input and its aggregated, ordered patch list.

    ``extends``: this prompt continues a generation — its tokens are that run's
    prompt followed by the tokens it generated (known once it has run). This is
    how a rollout is replayed: same patches, generated tokens teacher-forced.
    A latent run's fed states are replayed as recorded constants, or, with
    ``through_latent``, recomputed in sequence so gradients follow the chain.
    """

    id: str
    input_ids: List[int]
    patches: List[Patch] = field(default_factory=list)
    extends: Optional["Run"] = None
    through_latent: bool = False
    #: its sheet (``witt.sheet``): the table its records are on, made when first asked for
    sheet: Any = field(default=None, repr=False, compare=False)
    #: the compiler's: (how many records, their resolved wire ops), of its newest plain state
    lowered: Any = field(default=None, repr=False, compare=False)

    @property
    def version(self) -> int:
        return len(self.patches)

    def __len__(self) -> int:
        return len(self.input_ids) + (self.extends.max_new_tokens if self.extends else 0)

    def region(self, tokens, layers, module: str, cols=None) -> Region:
        return Region(self.id, sel(tokens), sel(layers), module, cols)

    def read(self, tokens, layers, module: str, *, version: Optional[int] = None,
             cols=None, run: Optional[str] = None, transform: Optional[Transform] = None,
             grad: bool = False) -> Read:
        """A snapshot read — at the current version unless one is given."""
        v = self.version if version is None else version
        if not 0 <= v <= self.version:
            raise ValueError(f"version {v} does not exist (prompt {self.id} is at {self.version})")
        return Read(self.region(tokens, layers, module, cols), v, run, transform, grad)

    def patch(self, tokens, layers, module: str, op: str, value=None, *,
              scale: float = 1.0, cols=None) -> int:
        """Append a patch; returns the new version."""
        self.patches.append(Patch(self.region(tokens, layers, module, cols), op,
                                  None if value is None else as_value(value), scale))
        return self.version


@dataclass(frozen=True)
class Sampling:
    """How a generation picks each token, defined once and carried by every
    layer (front end, IR, plan, backend request); each backend translates it in
    one place. Greedy at temperature 0; else from the softmax at
    ``temperature``, cut to the ``top_k`` most likely tokens (0: all), then to
    the smallest set reaching ``top_p`` (nucleus). ``seed``: the sampler's seed,
    so the same seed gives the same sample from the same distribution."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: Optional[int] = None

    def __post_init__(self):
        if self.temperature < 0 or not 0 < self.top_p <= 1 or self.top_k < 0:
            raise ValueError(f"sampling needs temperature >= 0, top_p in (0, 1] and top_k >= 0 "
                             f"(0: every token), not {self}")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0


GREEDY = Sampling()


@dataclass(frozen=True)
class Run:
    """Execute a prompt at a version. ``max_new_tokens=0`` runs only the prefill.
    ``stop``: token ids that end the generation; it then has at most
    ``max_new_tokens`` tokens, the one it stopped at included.

    ``id`` names a generation: each named run is its own sample, executed once
    and then fixed. Unnamed runs share the prompt version's one state.
    """

    prompt: str
    version: int
    max_new_tokens: int = 0
    id: Optional[str] = field(default=None, kw_only=True)
    sampling: Sampling = field(default=GREEDY, kw_only=True)
    stop: Tuple[int, ...] = field(default=(), kw_only=True)
    latent: int = field(default=0, kw_only=True)     # the first `latent` inputs are the model's own states
    latent_from: Optional[Tuple[int, str]] = field(default=None, kw_only=True)   # (layer, module) they come from
