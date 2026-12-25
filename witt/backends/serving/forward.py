"""
One forward pass's work in the engine: what each request asks of it, which
rows of the batch that touches, and the in-place kernels that do it.

Planning runs on the CPU in plain integers: a program's positions become
contiguous row *segments* of the forward (``Positions.segments``). Ops of every
request at one site, of one kind and rank, form one group: few or long segments
are applied as in-place slices (no index tensors, no materialized broadcast
values), many short ones (a decode step across a batch) as one gather/scatter.
Reads at a site with the same slice and transform are one ``index_select``. A
read of several layers is planned once: sites with the same reads share it. And
its transform runs once, on the rows of all of them (a lens at every layer is
one pass through the LM head).

A decode step asks for the same as the one before it, one token further. So it is
planned once (``Steady``), and what the steps read is kept step by step and cut
into requests when they are done (``Tape``): neither takes longer for more edits
and reads.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Set, Tuple, Union

import torch

from ... import edits, transforms
from ...wire import FAR, Positions, ranges_index

log = logging.getLogger("witt.serving")

Site = Tuple[int, str]           # (layer, canonical module)
Cols = Optional[Tuple[int, int]]

#: Apply a group as slices when it has at most this many segments, or when its
#: segments are long enough that per-segment launches are cheap.
SLICE_MAX_SEGMENTS = 8
SLICE_MIN_AVG_ROWS = 32


# ---------------------------------------------------------------------------
# A request's program, loaded on the device
# ---------------------------------------------------------------------------

@dataclass
class LoadedOp:
    kind: str
    positions: Positions
    value: Optional[torch.Tensor]  # model dtype (set/put/add); fp32: factors (mul), a matrix (edits.DEPENDENT)
    scale: float
    cols: Cols

    @property
    def broadcast(self) -> bool:
        return self.value is not None and self.value.dim() == 1


@dataclass(eq=False)
class DeviceTransform:
    """A read transform with its arguments already on the device. Equal when the
    kinds match and the device arguments are the same objects: requests of one
    bundle that share an argument (a basis, an SAE encoder) share one read
    group, so the batch runs one gather and one transform per site. Both sides
    keep their arguments alive, so ids cannot be reused while compared."""
    t: transforms.Transform
    args: Tuple[Optional[torch.Tensor], ...]

    def __post_init__(self) -> None:
        self.key = (self.t.signature(), tuple(id(a) for a in self.args))

    def __eq__(self, other) -> bool:
        return (isinstance(other, DeviceTransform) and self.key == other.key
                and all(a is b for a, b in zip(self.args, other.args)))

    def __hash__(self) -> int:
        return hash(self.key)


@dataclass(eq=False)
class LoadedRead:
    """A read of a request, at one layer or several, with what was read of it so far."""
    name: str
    layer: Union[int, Tuple[int, ...]]
    module: str
    positions: Positions
    cols: Cols = None
    transform: Optional[DeviceTransform] = None
    sink: Optional[torch.Tensor] = None             # feedback: the row is kept on the device, not returned
    live: bool = False                              # delivered as it is computed
    #: what ``Rows.add`` takes and the events of its copies to the host, in the order
    #: of the forwards: (position ranges, [host tensor], its first row there at each
    #: layer, [event]), or for the steps of a ``Tape`` a ``Strip``
    chunks: List[Any] = field(default_factory=list)

    @property
    def layers(self) -> Tuple[int, ...]:
        return (self.layer,) if isinstance(self.layer, int) else self.layer

    def take(self) -> List[Tuple[List[Tuple[int, int]], Sequence[torch.Tensor], List[int], List[Any]]]:
        """What was read of it so far, which it then no longer holds."""
        chunks, self.chunks = self.chunks, []
        return [c.cut() if isinstance(c, Strip) else c for c in chunks]


@dataclass
class RequestState:
    rid: str
    ops: Dict[Site, List[LoadedOp]] = field(default_factory=dict)
    reads: List[LoadedRead] = field(default_factory=list)
    sinks: List[torch.Tensor] = field(default_factory=list)
    #: the last layer that has to run for its reads (n_layers: what follows the
    #: last one); None: all of the model, for what the engine itself returns
    last_layer: Optional[int] = None
    error: Optional[str] = None
    forwards: int = 0
    short_forwards: int = 0                         # of those, the ones that ended early
    eager_forwards: int = 0
    graph_forwards: int = 0

    @property
    def live(self) -> bool:
        """Some of what it reads is delivered as it is computed."""
        return any(rd.live for rd in self.reads)

    def fail(self, msg: str) -> None:
        if self.error is None:
            self.error = msg
            log.error("witt request %s failed: %s", self.rid, msg)


# ---------------------------------------------------------------------------
# One forward's work, grouped by site
# ---------------------------------------------------------------------------

@dataclass
class OpGroup:
    """Same-rank ops of several requests: disjoint rows, applied together."""

    rank: int
    kind: str
    cols: Cols
    scale: float
    matrix: Optional[torch.Tensor]                 # a dependent edit's matrix
    members: List[RequestState] = field(default_factory=list)
    segs: List[Tuple[int, int, Optional[torch.Tensor]]] = field(default_factory=list)
    use_slices: bool = True
    rows: Optional[torch.Tensor] = None
    values: Optional[torch.Tensor] = None

    def finalize(self, device) -> None:
        total = sum(hi - lo for lo, hi, _ in self.segs)
        self.use_slices = (len(self.segs) <= SLICE_MAX_SEGMENTS
                           or total >= SLICE_MIN_AVG_ROWS * len(self.segs))
        if self.use_slices:
            return
        self.rows = ranges_index([(lo, hi) for lo, hi, _ in self.segs]).to(device, non_blocking=True)
        if self.kind in edits.ROW_VALUED:
            vals = [v.expand(hi - lo, -1) if v.dim() == 1 else v for lo, hi, v in self.segs]
            self.values = torch.cat(vals)

    @property
    def nothing(self) -> bool:
        """No column of it is on this GPU (``Runtime._load``)."""
        return self.cols is not None and self.cols[0] == self.cols[1]

    def pieces(self) -> List[Tuple[Any, Optional[torch.Tensor]]]:
        """Its rows as an index into the batch, with their values."""
        if self.use_slices:
            return [(slice(lo, hi), v) for lo, hi, v in self.segs]
        return [(self.rows, self.values)]


class ReadSlot(NamedTuple):
    """One request's read inside a read group: ``count`` consecutive gathered rows."""

    state: RequestState
    read: LoadedRead
    count: int


@dataclass
class ReadGroup:
    """All reads at one site with the same feature slice and transform: one
    gather. The same reads at other sites are this group there too."""

    cols: Cols
    transform: Optional[DeviceTransform] = None
    sink: Optional[torch.Tensor] = None
    slots: List[ReadSlot] = field(default_factory=list)
    row_ranges: List[Tuple[int, int]] = field(default_factory=list)
    rows: Optional[torch.Tensor] = None
    span: Optional[Tuple[int, int]] = None         # its rows as one range, when they are

    def finalize(self, device) -> None:
        self.rows = ranges_index(self.row_ranges).to(device, non_blocking=True)
        if all(a[1] == b[0] for a, b in zip(self.row_ranges, self.row_ranges[1:])):
            self.span = (self.row_ranges[0][0], self.row_ranges[-1][1])

    def fail(self, msg: str) -> None:
        for slot in self.slots:
            slot.state.fail(msg)

    def of(self, x: torch.Tensor, stays: bool = False) -> torch.Tensor:
        """Its rows of ``x``. ``stays``: x keeps its numbers until they are on
        their way to the host, so a view of it does."""
        if stays and self.span is not None:
            return x[self.span[0]:self.span[1]]
        return x.index_select(0, self.rows)


@dataclass
class SiteWork:
    groups: List[OpGroup] = field(default_factory=list)
    read_groups: List[ReadGroup] = field(default_factory=list)

    def fail(self, msg: str, *, edits: bool = True, reads: bool = True) -> None:
        """Fail the requests with edits and/or reads at this site."""
        if edits:
            for g in self.groups:
                for st in g.members:
                    st.fail(msg)
        if reads:
            for rg in self.read_groups:
                rg.fail(msg)


@dataclass
class ForwardCtx:
    sites: Dict[Site, SiteWork]
    states: List[RequestState]
    rows: int                    # token rows of this forward
    #: per request its first row, first absolute position, and rows
    layout: Sequence[Tuple[int, int, int]] = ()
    #: per read (by id): this forward's absolute position ranges (of a steady
    #: step: ``Steady.positions``)
    positions: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)
    #: what was read: a tensor, and the groups, each at a layer, whose rows are in
    #: it, one after another
    stash: List[Tuple[torch.Tensor, List[Tuple[ReadGroup, int]]]] = field(default_factory=list)
    #: rows that wait for those of other layers: their transform then runs once for all
    waiting: Dict[Tuple, List[Tuple[torch.Tensor, ReadGroup, int]]] = field(default_factory=dict)
    done: Set[Tuple[Site, str]] = field(default_factory=set)   # (site, "edit" | "read") that ran
    plan: Optional["DevicePlan"] = None
    steady: Optional["Steady"] = None                # of a decode step like the one before it
    graph: Any = None            # the decode graph this forward replays (graph.EditGraph)
    recording: Any = None        # the one the engine is recording now, in this context
    #: the last layer this forward has to run (None: all of them), and what that
    #: layer returned: the layers after it return the same (``hooks.Passable``)
    stop_after: Optional[int] = None
    passed: Any = None
    #: (state, first row, first position, rows) per request with live reads, and
    #: the forward's input tokens up to the last of those rows (a host buffer,
    #: filled by the forward's stream: ``Runtime.take_tokens``)
    live: List[Tuple[RequestState, int, int, int]] = field(default_factory=list)
    tokens: Optional[torch.Tensor] = None

    def work(self, site: Site) -> Optional[SiteWork]:
        return self.sites.get(site)


@dataclass
class DevicePlan:
    """The device-side half of a forward's plan: index and value tensors. A steady
    decode step has that of the step before it."""

    sites: Dict[Site, SiteWork]
    shape: Any = None                  # graph.py: what a decode graph needs to run it ...
    graph: Any = None                  # ... and the one that last did


def plan_request(s: RequestState, row0: int, pos0: int, n: int,
                 op_specs: Dict[Tuple, List[Tuple]], read_specs: Dict[Tuple, List[Tuple]]) -> None:
    """One request's share of a forward (rows row0.., positions pos0.., n of
    each), in plain integers:

    op_specs[key]   += (row_lo, row_hi, value, value_start or -1 if broadcast, state)
    read_specs[key] += (state, read, row ranges, absolute position ranges)
    """
    for site, ops in s.ops.items():
        for rank, op in enumerate(ops):
            segs = op.positions.segments(pos0, n)
            if not segs:
                continue
            matrix_key = id(op.value) if op.kind in edits.DEPENDENT else None
            items = op_specs.setdefault((site, rank, op.kind, op.cols, op.scale, matrix_key), [])
            for lo, hi, v0 in segs:
                items.append((row0 + lo, row0 + hi, op.value,
                              -1 if (op.kind not in edits.ROW_VALUED or op.broadcast) else v0, s))
    for rd in s.reads:
        segs = rd.positions.segments(pos0, n)
        if segs:
            key = (rd.module, rd.layers, rd.cols, rd.transform, None if rd.sink is None else id(rd.sink))
            read_specs.setdefault(key, []).append(
                (s, rd, [(row0 + lo, row0 + hi) for lo, hi, _ in segs],
                 [(pos0 + lo, pos0 + hi) for lo, hi, _ in segs]))


def build_plan(op_specs: Dict[Tuple, List[Tuple]], read_specs: Dict[Tuple, List[Tuple]], device) -> DevicePlan:
    """The groups of one forward, with their index and value tensors on the device."""
    sites: Dict[Site, SiteWork] = {}
    for key in sorted(op_specs, key=lambda k: k[1]):            # rank order within a site
        site, rank, kind, cols, scale, _ = key
        items = op_specs[key]
        g = OpGroup(rank, kind, cols, scale, items[0][2] if kind in edits.DEPENDENT else None)
        for lo, hi, v, v0, st in items:
            value = None
            if kind in edits.ROW_VALUED:
                value = v if v0 < 0 else v[v0:v0 + hi - lo]
            g.segs.append((lo, hi, value))
            if not g.members or g.members[-1] is not st:
                g.members.append(st)
        g.finalize(device)
        sites.setdefault(site, SiteWork()).groups.append(g)
    gathers: Dict[Tuple, List[Tuple]] = {}           # a site, columns, transform -> the keys of its reads
    for key in read_specs:
        module, layers, *how = key
        for layer in layers:
            gathers.setdefault(((layer, module), *how), []).append(key)
    groups: Dict[Tuple, ReadGroup] = {}
    for (site, cols, dt, _), keys in gathers.items():
        rg = groups.get(tuple(keys))
        if rg is None:
            rg = groups[tuple(keys)] = ReadGroup(cols, dt, sink=read_specs[keys[0]][0][1].sink)
            for key in keys:
                for st, rd, rows, _ in read_specs[key]:
                    rg.slots.append(ReadSlot(st, rd, sum(hi - lo for lo, hi in rows)))
                    rg.row_ranges.extend(rows)
            rg.finalize(device)
        sites.setdefault(site, SiteWork()).read_groups.append(rg)
    return DevicePlan(sites)


def places(parts: Sequence[Sequence[Tuple[ReadGroup, int]]]) -> List[Tuple[ReadSlot, int, List[int]]]:
    """Where the rows of every read are, in tensors that hold these groups' rows
    (at these layers), one after another: its slot, the number of its tensor,
    and its first row there at each of its layers."""
    found: Dict[int, Tuple[ReadSlot, int, Dict[int, int]]] = {}
    for i, part in enumerate(parts):
        first = 0
        for rg, layer in part:
            for slot in rg.slots:
                at = found.get(id(slot.read))
                if at is None:
                    at = found[id(slot.read)] = (slot, i, {})
                elif at[1] != i:
                    slot.state.fail(f"{slot.read.module} does not have the same dtype and width at every layer")
                at[2][layer] = first
                first += slot.count
    return [(slot, i, [at[layer] for layer in slot.read.layers]) for slot, i, at in found.values()
            if slot.state.error is None]                  # a layer is missing where a read failed


# ---------------------------------------------------------------------------
# Decode steps that ask for the same, one token further each time
# ---------------------------------------------------------------------------

def _work_changes(s: RequestState, pos: int) -> int:
    """The first position after ``pos`` where a decode step of ``s`` has other work than there."""
    end = FAR
    for ops in s.ops.values():
        for op in ops:
            if op.kind in edits.ROW_VALUED and not op.broadcast and op.positions.segments(pos, 1):
                return pos + 1                       # a value for every token
            end = min(end, op.positions.same_until(pos))
    for rd in s.reads:
        end = min(end, rd.positions.same_until(pos))
    return end


class Steady:
    """A decode step's plan, for as long as it holds: the same requests in the
    same rows, one token each, none of them at a position where an edit or a
    read of its begins or ends."""

    def __init__(self, rids: Sequence[Optional[str]], layout: Sequence[Tuple[int, int, int]],
                 slots: Sequence[Optional[RequestState]], plan: Optional[DevicePlan], stop_after: Optional[int]):
        self.rids, self.slots, self.plan, self.stop_after = list(rids), slots, plan, stop_after
        #: per row the positions at which its request asks for what it does now
        self.spans = [(0, FAR) if s is None else (pos, _work_changes(s, pos))
                      for s, (_, pos, _) in zip(slots, layout)]
        self.tape: Optional[Tape] = None

    @classmethod
    def of(cls, rids, layout, slots, plan, stop_after) -> Optional["Steady"]:
        """None: not a decode step, or the next one has other work."""
        if not cls.possible(layout):
            return None
        steady = cls(rids, layout, slots, plan, stop_after)
        return steady if all(pos + 1 < end for (_, pos, _), (_, end) in zip(layout, steady.spans)) else None

    @staticmethod
    def possible(layout: Sequence[Tuple[int, int, int]]) -> bool:
        return all(n == 1 and row0 == row for row, (row0, _, n) in enumerate(layout))

    def goes_on(self, rids: Sequence[Optional[str]], layout: Sequence[Tuple[int, int, int]]) -> bool:
        return (rids == self.rids and self.possible(layout)
                and all(first <= pos < end for (_, pos, _), (first, end) in zip(layout, self.spans))
                and all(s is None or s.error is None for s in self.slots))

    def positions(self, layout: Sequence[Tuple[int, int, int]]) -> Dict[int, List[Tuple[int, int]]]:
        """``ForwardCtx.positions`` of this step."""
        return {id(rd): [(pos, pos + 1)] for s, (_, pos, _) in zip(self.slots, layout) if s is not None
                for rd in s.reads}

    def keep(self, parts: List[List[Tuple[ReadGroup, int]]], hosts: List[torch.Tensor], positions: List[int],
             event) -> None:
        """What this step read: per host tensor the read groups in it, and at which
        layer, one after another."""
        key = tuple((id(rg), layer) for part in parts for rg, layer in part)
        if self.tape is None or self.tape.key != key or self.tape.ended:
            self.tape = Tape(key)
            row = {id(s): i for i, s in enumerate(self.slots)}
            for slot, i, firsts in places(parts):
                slot.read.chunks.append(Strip(self.tape, i, firsts, row[id(slot.state)]))
        self.tape.steps.append((hosts, positions, event))


class Tape:
    """The reads of steady steps, on the host: per step one tensor for each dtype
    and width, with the rows of all requests, and the position each was at."""

    def __init__(self, key: Tuple[Tuple[int, int], ...]):
        self.key = key                               # the read groups in it, and their layers
        self.steps: List[Tuple[List[torch.Tensor], List[int], Any]] = []
        self.ended: Optional[Tuple[List[Sequence[torch.Tensor]], List[List[Tuple[int, int]]], List[Any]]] = None

    def end(self) -> Tuple[List[Sequence[torch.Tensor]], List[List[Tuple[int, int]]], List[Any]]:
        """Per dtype and width the tensors of all steps, per request its position
        ranges, and the steps' events. Nothing is added to it afterwards."""
        if self.ended is None:
            hosts, positions, events = zip(*self.steps)
            ranges = [[(at[0], at[-1] + 1)] if all(b == a + 1 for a, b in zip(at, at[1:]))
                      else [(p, p + 1) for p in at] for at in zip(*positions)]
            self.ended, self.steps = (list(zip(*hosts)), ranges, list(events)), []
        return self.ended


class Strip(NamedTuple):
    """One request's read on a tape: a row a layer of tensor ``part`` in every step."""

    tape: Tape
    part: int
    rows: List[int]
    request: int

    def cut(self) -> Tuple[List[Tuple[int, int]], Sequence[torch.Tensor], List[int], List[Any]]:
        """The steps as one chunk (``LoadedRead.chunks``)."""
        parts, ranges, events = self.tape.end()
        return ranges[self.request], parts[self.part], self.rows, events


# ---------------------------------------------------------------------------
# Kernels: in place, on 2-D (tokens, features) tensors
# ---------------------------------------------------------------------------

def cols(t: torch.Tensor, c: Cols) -> torch.Tensor:
    return t if c is None else t[:, c[0]:c[1]]


def plus_delta(t: torch.Tensor, s: torch.Tensor, kind: str, matrix: torch.Tensor) -> torch.Tensor:
    """t plus the change a dependent edit makes to the stream value s, in t's dtype."""
    return (t.float() + edits.delta(kind, s, matrix)).to(t.dtype)


def apply_plain(x: torch.Tensor, g: OpGroup) -> None:
    """Edit a tensor that *is* the site's value."""
    if g.nothing:
        return
    t = cols(x, g.cols)
    if g.use_slices:
        for lo, hi, v in g.segs:
            seg = t[lo:hi]
            if g.kind == "set":
                seg.copy_(v)
            elif g.kind == "add":
                seg.add_(v)
            elif g.kind == "scale":
                seg.mul_(g.scale)
            elif g.kind == "mul":
                seg.mul_(v)
            elif g.kind == "put":
                seg.copy_(torch.where(v.isnan(), seg, v))
            else:
                seg.copy_(plus_delta(seg, seg, g.kind, g.matrix))
        return
    rows, dense = g.rows, t.is_contiguous()
    if g.kind == "set":
        if dense:
            t.index_copy_(0, rows, g.values)
        else:
            t[rows] = g.values
    elif g.kind == "add":                       # rows are unique: index_add_ is exact
        if dense:
            t.index_add_(0, rows, g.values)
        else:
            t[rows] = t[rows] + g.values
    elif g.kind == "scale":
        t[rows] = t[rows] * g.scale
    elif g.kind == "mul":
        t[rows] = t[rows].mul_(g.values)
    elif g.kind == "put":
        t[rows] = torch.where(g.values.isnan(), t[rows], g.values)
    else:
        s = t[rows]
        t[rows] = plus_delta(s, s, g.kind, g.matrix)


def apply_stream(c: torch.Tensor, r: torch.Tensor, g: OpGroup) -> None:
    """Edit the residual stream S = c + r, where c is the pending contribution and
    r the residual the engine's fused add+norm kernel will add it to.

    ``set`` writes the target into c and zeros r, so the kernel's FP32 add yields
    the target exactly (``put`` too, at its features); ``scale`` and ``mul``
    multiply both; every other edit changes c only, preserving the fused path.
    """
    if g.nothing:
        return
    ct, rt = cols(c, g.cols), cols(r, g.cols)
    if g.use_slices:
        for lo, hi, v in g.segs:
            cs, rs = ct[lo:hi], rt[lo:hi]
            if g.kind == "set":
                cs.copy_(v)
                rs.zero_()
            elif g.kind == "add":
                cs.add_(v)
            elif g.kind == "scale":
                cs.mul_(g.scale)
                rs.mul_(g.scale)
            elif g.kind == "mul":
                cs.mul_(v)
                rs.mul_(v)
            elif g.kind == "put":
                left = v.isnan()
                cs.copy_(torch.where(left, cs, v))
                rs.masked_fill_(~left, 0)
            else:
                cs.copy_(plus_delta(cs, cs.float() + rs.float(), g.kind, g.matrix))
        return
    rows, dense = g.rows, ct.is_contiguous() and rt.is_contiguous()
    if g.kind == "set":
        if dense:
            ct.index_copy_(0, rows, g.values)
            rt.index_fill_(0, rows, 0)
        else:
            ct[rows] = g.values
            rt[rows] = 0
    elif g.kind == "add":                       # rows are unique: index_add_ is exact
        if dense:
            ct.index_add_(0, rows, g.values)
        else:
            ct[rows] = ct[rows] + g.values
    elif g.kind == "scale":
        ct[rows] = ct[rows] * g.scale
        rt[rows] = rt[rows] * g.scale
    elif g.kind == "mul":
        ct[rows] = ct[rows].mul_(g.values)
        rt[rows] = rt[rows].mul_(g.values)
    elif g.kind == "put":
        left = g.values.isnan()
        ct[rows] = torch.where(left, ct[rows], g.values)
        rt[rows] = rt[rows].masked_fill_(~left, 0)
    else:
        cr = ct[rows]
        ct[rows] = plus_delta(cr, cr.float() + rt[rows].float(), g.kind, g.matrix)
