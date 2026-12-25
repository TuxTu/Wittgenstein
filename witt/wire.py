"""
The wire format: what a backend actually executes for one request.

This is the boundary between the compiler (engine-agnostic) and a backend
(engine-specific). Everything here is plain data: sites are canonical
(``sites.canonical``), positions are absolute token positions, values are
concrete tensors. A program serializes without pickle (``witt.packing``).

A program is a list of *ops* (writes) and *reads* (captures):

* ops at the same site are applied in list order (later wins on overlap);
  that order is the frontend's version order.
* at a site, ops apply before reads, so a read observes the edited value.
* across sites, execution order applies: an upstream edit is visible
  downstream, and a downstream ``set`` dominates upstream edits.

What each kind of op does is defined once, in ``witt.edits``.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field, replace
from functools import cached_property, lru_cache
from typing import Any, Dict, List, Optional, Tuple, Union

import torch

from . import edits
from .errors import WireError
from .core.sites import CANONICAL_MODULES, ModelSpec, check_site, cols_problem
from .packing import pack, unpack
from .transforms import Transform

FORMAT_VERSION = 7

#: Under this name, live rows carry the input token at each of their positions.
TOKENS = "__tokens__"
#: Where an open-ended range of positions ends, as an interval (``Positions.spans``).
FAR = 1 << 62


# ---------------------------------------------------------------------------
# Positions
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class Positions:
    """Absolute token positions: a half-open range, or an explicit list.

    ``stop=None`` is open-ended: it includes every generated position, which is
    how an edit applies at every decode step. An explicit list's order is the
    order of the value rows that go with it.
    """

    start: int = 0
    stop: Optional[int] = None
    items: Optional[torch.Tensor] = None  # int64, unique, when explicit

    def _key(self):
        return tuple(self.items.tolist()) if self.is_explicit else (self.start, self.stop)

    def __eq__(self, other) -> bool:
        return (isinstance(other, Positions) and self.is_explicit == other.is_explicit
                and self._key() == other._key())

    def __hash__(self) -> int:
        return hash((self.is_explicit, self._key()))

    @classmethod
    def range(cls, start: int, stop: Optional[int] = None) -> "Positions":
        if start < 0 or (stop is not None and stop < start):
            raise WireError(f"bad position range [{start}, {stop})")
        return cls(start=start, stop=stop)

    @classmethod
    def list(cls, positions) -> "Positions":
        items = torch.as_tensor(positions, dtype=torch.int64).flatten()
        if items.numel() == 0:
            raise WireError("empty position list")
        out = cls(items=items)
        if out._sorted[0][0] < 0:
            raise WireError("negative absolute position")
        if len(set(out._sorted[0])) != items.numel():
            raise WireError("duplicate positions in an explicit list")
        return out

    @property
    def is_explicit(self) -> bool:
        return self.items is not None

    @property
    def count(self) -> Optional[int]:
        """Number of positions, or None when open-ended."""
        if self.is_explicit:
            return int(self.items.numel())
        return None if self.stop is None else self.stop - self.start

    @property
    def first(self) -> int:
        return self._sorted[0][0] if self.is_explicit else self.start

    @property
    def last(self) -> Optional[int]:
        """The last position, or None when open-ended."""
        if self.is_explicit:
            return self._sorted[0][-1]
        return None if self.stop is None else self.stop - 1

    def spans(self) -> List[Tuple[int, int]]:
        """As disjoint half-open intervals, ascending; an open-ended range ends at ``FAR``."""
        if not self.is_explicit:
            stop = FAR if self.stop is None else self.stop
            return [(self.start, stop)] if stop > self.start else []
        out: List[Tuple[int, int]] = []
        for p in self._sorted[0]:
            if out and out[-1][1] == p:
                out[-1] = (out[-1][0], p + 1)
            else:
                out.append((p, p + 1))
        return out

    def shift(self, k: int) -> "Positions":
        """Every position moved by k."""
        if self.is_explicit:
            return Positions.list(self.items + k)
        return Positions.range(self.start + k, None if self.stop is None else self.stop + k)

    @cached_property
    def _sorted(self) -> Tuple[List[int], List[int]]:
        """An explicit list's positions in ascending order, and the value row of each."""
        items = self.items.tolist()
        order = sorted(range(len(items)), key=items.__getitem__)
        return [items[i] for i in order], order

    @cached_property
    def ascending(self) -> "Positions":
        """The same positions as a run returns them: in order, as a range when they are one."""
        if not self.is_explicit:
            return self if self.count != 0 else Positions.range(0, 0)
        items = self._sorted[0]
        if items[-1] - items[0] + 1 == len(items):
            return Positions.range(items[0], items[-1] + 1)
        return self if items == self.items.tolist() else Positions.list(items)

    def segments(self, pos0: int, n: int) -> List[Tuple[int, int, int]]:
        """The part of this spec inside the absolute window ``[pos0, pos0 + n)``, as
        runs ``(lo, hi, v0)``: rows [lo, hi) relative to pos0 (rows of the request's
        slice of a batch), and v0 the value row of the first of them. Plain
        integers: a backend plans every forward with this."""
        if not self.is_explicit:
            lo = max(self.start, pos0)
            hi = pos0 + n if self.stop is None else min(self.stop, pos0 + n)
            return [(lo - pos0, hi - pos0, lo - self.start)] if lo < hi else []
        items, order = self._sorted
        i, j = bisect_left(items, pos0), bisect_left(items, pos0 + n)
        out: List[Tuple[int, int, int]] = []
        for p, v in zip(items[i:j], order[i:j]):
            lo = p - pos0
            if out and out[-1][1] == lo and out[-1][2] + (lo - out[-1][0]) == v:
                out[-1] = (out[-1][0], lo + 1, out[-1][2])
            else:
                out.append((lo, lo + 1, v))
        return out

    def same_until(self, pos: int) -> int:
        """The first position after ``pos`` that is in this spec if ``pos`` is not,
        or not in it if ``pos`` is (``FAR``: there is none)."""
        if not self.is_explicit:
            return next((edge for span in self.spans() for edge in span if edge > pos), FAR)
        items = self._sorted[0]
        i = bisect_left(items, pos)
        if i == len(items):
            return FAR
        if items[i] != pos:
            return items[i]
        while i + 1 < len(items) and items[i + 1] == items[i] + 1:
            i += 1
        return items[i] + 1

    def window(self, pos0: int, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """``segments`` as index tensors: (row offsets relative to pos0, value rows),
        in ascending position order."""
        segs = self.segments(pos0, n)
        if not segs:
            empty = torch.empty(0, dtype=torch.int64)
            return empty, empty
        return (ranges_index([(lo, hi) for lo, hi, _ in segs]),
                ranges_index([(v0, v0 + hi - lo) for lo, hi, v0 in segs]))

    def to_payload(self) -> Dict[str, Any]:
        if self.is_explicit:
            return {"items": self.items}
        return {"start": self.start, "stop": -1 if self.stop is None else self.stop}

    @classmethod
    def from_payload(cls, d: Dict[str, Any]) -> "Positions":
        if "items" in d:
            return cls.list(d["items"])
        stop = d["stop"]
        return cls.range(d["start"], None if stop == -1 else stop)

    def __repr__(self) -> str:
        if self.is_explicit:
            return f"pos{self.items.tolist()}"
        return f"pos[{self.start}:{'' if self.stop is None else self.stop}]"


def computed_limit(prompt_len: int, max_new_tokens: int) -> int:
    """A run computes positions [0, limit): every input position. The last
    generated token is sampled, never fed back."""
    return prompt_len + max(max_new_tokens, 1) - 1


def keep_latest(positions: torch.Tensor, rows: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rows (positions, width), or of several layers (layers, positions, width),
    in ascending position order; where a position repeats, the last row given
    for it (the latest capture of a recomputed position)."""
    order = torch.sort(positions, stable=True).indices
    p = positions[order]
    last = torch.ones(p.numel(), dtype=torch.bool)
    last[:-1] = p[1:] != p[:-1]
    order = order[last]
    return positions[order], rows.index_select(max(rows.dim() - 2, 0), order)


def ranges_index(ranges: List[Tuple[int, int]]) -> torch.Tensor:
    """Concatenated aranges, built with a constant number of tensor ops."""
    if len(ranges) == 1:
        return torch.arange(ranges[0][0], ranges[0][1], dtype=torch.int64)
    lens = torch.tensor([hi - lo for lo, hi in ranges], dtype=torch.int64)
    starts = torch.tensor([lo for lo, _ in ranges], dtype=torch.int64)
    before = torch.cumsum(lens, 0) - lens
    return torch.repeat_interleave(starts - before, lens) + torch.arange(int(lens.sum()))


# ---------------------------------------------------------------------------
# Ops and reads
# ---------------------------------------------------------------------------

Cols = Optional[Tuple[int, int]]


@dataclass
class WireOp:
    """One write at one site: ``kind`` is one of ``witt.edits.KINDS``.

    value:   set/put/add/mul: (n, d) aligned with positions, or (d,) broadcast;
             dependent edits: their packed matrix (``witt.edits``);
             block: a (heads, keys) mask
    scale:   the factor of ``scale``
    cols:    an optional feature slice [c0, c1), e.g. one attention head of attn_z
    source:  feedback: the (layer, module) whose state one position back is fed in
    """

    layer: int
    module: str
    positions: Positions
    kind: str
    value: Optional[torch.Tensor] = None
    scale: float = 1.0
    cols: Cols = None
    source: Optional[Tuple[int, str]] = None

    def to_payload(self) -> Dict[str, Any]:
        return {
            "layer": self.layer, "module": self.module,
            "positions": self.positions.to_payload(), "kind": self.kind,
            "value": self.value, "scale": float(self.scale),
            "cols": list(self.cols) if self.cols is not None else None,
            "source": list(self.source) if self.source is not None else None,
        }

    @classmethod
    def from_payload(cls, d: Dict[str, Any]) -> "WireOp":
        return cls(
            layer=d["layer"], module=d["module"],
            positions=Positions.from_payload(d["positions"]), kind=d["kind"],
            value=d["value"], scale=d["scale"],
            cols=tuple(d["cols"]) if d["cols"] is not None else None,
            source=tuple(d["source"]) if d.get("source") is not None else None,
        )


@dataclass
class WireRead:
    """One capture at one site, returned under ``name``: a row for each position.
    Or the same at several layers (``layer`` is a tuple), returned as one tensor
    with the layers in front: (layers, positions, width). So a read of every
    layer is one read, whatever carries it. A gradient read has one layer.

    cols, then transform (``witt.transforms``), apply on the device. grad asks
    for d(downstream)/d(site rows): a backend that supports it inserts a zero
    probe at the rows and returns it in ``WireResult.probes``. live: the rows
    are also delivered as each forward computes them (``Backend.execute``'s
    ``on_rows``), with the input token at each position under ``TOKENS``.
    """

    name: str
    layer: Union[int, Tuple[int, ...]]
    module: str
    positions: Positions
    cols: Cols = None
    transform: Optional[Transform] = None
    grad: bool = False
    live: bool = False

    @property
    def layers(self) -> Tuple[int, ...]:
        return (self.layer,) if isinstance(self.layer, int) else self.layer

    def to_payload(self) -> Dict[str, Any]:
        return {
            "name": self.name, "layer": self.layer, "module": self.module,
            "positions": self.positions.to_payload(),
            "cols": list(self.cols) if self.cols is not None else None,
            "transform": None if self.transform is None else self.transform.to_payload(),
            "grad": self.grad, "live": self.live,
        }

    @classmethod
    def from_payload(cls, d: Dict[str, Any]) -> "WireRead":
        return cls(
            name=d["name"], layer=d["layer"] if isinstance(d["layer"], int) else tuple(d["layer"]), module=d["module"],
            positions=Positions.from_payload(d["positions"]),
            cols=tuple(d["cols"]) if d["cols"] is not None else None,
            transform=Transform.from_payload(d.get("transform")),
            grad=bool(d.get("grad", False)), live=bool(d.get("live", False)),
        )


@dataclass
class WireProgram:
    """One request's edits and reads. ``output``: what the engine itself returns
    for the request (tokens, their log-probabilities) is used too. False: the
    reads are all of it, so a run may end after the last layer they need."""

    ops: List[WireOp] = field(default_factory=list)
    reads: List[WireRead] = field(default_factory=list)
    spec: Optional[Dict[str, Any]] = None  # model fingerprint, checked by the backend
    output: bool = True

    def to_payload(self) -> Dict[str, Any]:
        return {
            "format": FORMAT_VERSION,
            "ops": [o.to_payload() for o in self.ops],
            "reads": [r.to_payload() for r in self.reads],
            "spec": self.spec,
            "output": self.output,
        }

    @classmethod
    def from_payload(cls, d: Dict[str, Any]) -> "WireProgram":
        if d.get("format") != FORMAT_VERSION:
            raise WireError(f"wire format {d.get('format')} != {FORMAT_VERSION}")
        return cls(
            ops=[WireOp.from_payload(o) for o in d["ops"]],
            reads=[WireRead.from_payload(r) for r in d["reads"]],
            spec=d.get("spec"), output=d["output"],
        )

    def to_bytes(self) -> bytes:
        return pack(self.to_payload())

    @classmethod
    def from_bytes(cls, data: bytes) -> "WireProgram":
        return cls.from_payload(unpack(data))

    def sites(self):
        return {(o.layer, o.module) for o in self.ops} | {(l, r.module) for r in self.reads for l in r.layers}

    def by_layer(self) -> "WireProgram":
        """The same with every read of one layer, for a backend that takes them
        singly (``together``: what they return, as this program's reads)."""
        if all(isinstance(r.layer, int) for r in self.reads):
            return self
        return replace(self, reads=[one for r in self.reads for one in (
            [r] if isinstance(r.layer, int) else [replace(r, name=_at(r.name, l), layer=l) for l in r.layer])])

    def together(self, reads: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """What the reads of ``by_layer`` returned, all of it or one forward's
        share, as the reads of this program return it."""
        out = dict(reads)
        for r in self.reads:
            if not isinstance(r.layer, int) and _at(r.name, r.layer[0]) in out:
                parts = [out.pop(_at(r.name, l)) for l in r.layer]
                out[r.name] = (parts[0][0], torch.stack([rows for _, rows in parts]))
        return out


def _at(name: str, layer: int) -> str:
    return f"{name}[{layer}]"


@dataclass
class WireResult:
    """What came back for one request: (positions, rows) of each read. A row for
    each position; of a read of several layers, (layers, positions, width).
    ``probes`` holds, for each grad read, the zero tensor inserted at its rows:
    the gradient of anything downstream w.r.t. it is the gradient w.r.t. the site."""

    reads: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    error: Optional[str] = None
    probes: Dict[str, torch.Tensor] = field(default_factory=dict)

    def __getitem__(self, name: str) -> torch.Tensor:
        return self.reads[name][1]

    def positions(self, name: str) -> torch.Tensor:
        return self.reads[name][0]


# ---------------------------------------------------------------------------
# Validation: shared by every backend, so a bad program fails the same way
# everywhere, before anything runs.
# ---------------------------------------------------------------------------

def validate(program: WireProgram, spec: ModelSpec) -> None:
    names = set()
    for r in program.reads:
        _check_sites(spec, r.layers, r.module, r.cols)
        if r.transform is not None:
            width = spec.width(r.module, r.cols)
            reason = r.transform.site_problem(r.module, r.cols) or (
                None if width is None else r.transform.check(width, spec.vocab_size))
            if reason:
                raise WireError(f"read {r.name!r}: {reason}")
        if r.live and (r.grad or (r.transform is not None and r.transform.needs_next_token)):
            raise WireError(f"read {r.name!r}: a live read is delivered as its forward computes "
                            "it: no gradient, and no next-token log-probability (that token is "
                            "sampled after the forward)")
        if r.grad and not isinstance(r.layer, int):
            raise WireError(f"read {r.name!r}: a gradient read has one layer")
        if r.name in names or r.name == TOKENS:
            raise WireError(f"duplicate or reserved read name {r.name!r}")
        names.add(r.name)
    for o in program.ops:
        _check_sites(spec, (o.layer,), o.module, o.cols)
        problem = _op_problem(o, spec)
        if problem:
            raise WireError(f"{o.kind} at {o.module}[{o.layer}]: {problem}")


def _op_problem(o: WireOp, spec: ModelSpec) -> Optional[str]:
    if o.kind not in edits.KINDS:
        return f"unknown op kind; valid: {edits.KINDS}"
    if o.kind == "feedback":
        if (o.layer, o.module) != (0, "embed") or o.source is None or o.cols is not None:
            return "feedback writes embed[0], whole, from a source site"
        check_site(spec, *o.source)
        if spec.feature_dim(o.source[1]) != spec.hidden_size:
            return f"the source {o.source[1]} is not hidden-size wide"
        if o.positions.first < 1:
            return "position 0 has no position before it"
        return None
    return edits.site_problem(o.module, o.kind, o.cols) or edits.value_problem(
        o.kind, o.value, spec.width(o.module, o.cols), n_heads=spec.n_heads,
        count=o.positions.count)


@lru_cache(maxsize=4096)
def _check_sites(spec: ModelSpec, layers: Tuple[int, ...], module: str, cols: Cols) -> None:
    if module not in CANONICAL_MODULES:
        raise WireError(f"non-canonical module {module!r} on the wire (compiler bug)")
    if not layers or len(set(layers)) != len(layers):
        raise WireError(f"{module} at layers {list(layers)}: name each layer once, and at least one")
    for layer in layers:
        check_site(spec, layer, module)
    problem = cols_problem(spec, module, cols)
    if problem:
        raise WireError(problem)
