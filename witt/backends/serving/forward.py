"""
One forward pass's work in the engine: what each request asks of it, which
rows of the batch that touches, and the in-place kernels that do it.

Planning runs on the CPU in plain integers: a program's positions become
contiguous row *segments* of the forward (``Positions.segments``). Ops of every
request at one site, of one kind and rank, form one group: few or long segments
are applied as in-place slices (no index tensors, no materialized broadcast
values), many short ones (a decode step across a batch) as one gather/scatter.
Reads at a site with the same slice and transform are one ``index_select``.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import torch

from ... import edits, transforms
from ...wire import Positions, ranges_index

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
    value: Optional[torch.Tensor]  # model dtype (set/add) or an fp32 matrix (edits.DEPENDENT)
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


@dataclass
class LoadedRead:
    name: str
    positions: Positions
    cols: Cols
    transform: Optional[DeviceTransform] = None
    sink: Optional[torch.Tensor] = None   # feedback: the row is kept on the device, not returned


@dataclass
class RequestState:
    rid: str
    ops: Dict[Site, List[LoadedOp]] = field(default_factory=dict)
    reads: Dict[Site, List[LoadedRead]] = field(default_factory=dict)
    read_names: List[str] = field(default_factory=list)
    chunks: Dict[str, List[Tuple[Any, torch.Tensor, Any]]] = field(default_factory=dict)
    sinks: Dict[str, torch.Tensor] = field(default_factory=dict)
    live: Set[str] = field(default_factory=set)     # reads delivered as computed
    #: the last layer that has to run for its reads (n_layers: what follows the
    #: last one); None: all of the model, for what the engine itself returns
    last_layer: Optional[int] = None
    error: Optional[str] = None
    forwards: int = 0
    short_forwards: int = 0                         # of those, the ones that ended early
    eager_forwards: int = 0
    graph_forwards: int = 0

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


@dataclass
class ReadSlot:
    """One request's read inside a read group: ``count`` consecutive gathered rows."""

    state: RequestState
    name: str
    count: int


@dataclass
class ReadGroup:
    """All reads at one site with the same feature slice and transform: one gather."""

    cols: Cols
    transform: Optional[DeviceTransform] = None
    sink: Optional[torch.Tensor] = None
    slots: List[ReadSlot] = field(default_factory=list)
    row_ranges: List[Tuple[int, int]] = field(default_factory=list)
    rows: Optional[torch.Tensor] = None

    def finalize(self, device) -> None:
        self.rows = ranges_index(self.row_ranges).to(device, non_blocking=True)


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
                for slot in rg.slots:
                    slot.state.fail(msg)


@dataclass
class ForwardCtx:
    sites: Dict[Site, SiteWork]
    states: List[RequestState]
    rows: int                    # token rows of this forward
    #: per read group (by id): this forward's absolute position ranges, one list per slot
    positions: Dict[int, List[List[Tuple[int, int]]]] = field(default_factory=dict)
    stash: List[Tuple[torch.Tensor, ReadGroup]] = field(default_factory=list)
    done: Set[Tuple[Site, str]] = field(default_factory=set)   # (site, "edit" | "read") that ran
    graph: bool = False          # this forward replays a CUDA graph with resident edits
    capture: bool = False        # the engine is capturing a decode graph (Runtime.capture_ctx)
    #: the last layer this forward has to run (None: all of them), and what that
    #: layer returned: the layers after it return the same (``hooks.Passable``)
    stop_after: Optional[int] = None
    passed: Any = None
    #: live reads: the forward's input tokens up to the last live row (a host
    #: buffer, filled by the forward's stream), and (state, first row, first
    #: position, rows) per request with live reads
    tokens: Optional[Tuple[torch.Tensor, List[Tuple[RequestState, int, int, int]]]] = None

    def work(self, site: Site) -> Optional[SiteWork]:
        return self.sites.get(site)


@dataclass
class DevicePlan:
    """The device-side half of a forward's plan: reusable while the batch
    composition and every op's coverage stay the same (steady-state decode)."""

    signature: Tuple
    sites: Dict[Site, SiteWork]
    read_groups: Dict[Tuple, ReadGroup]


def plan_request(s: RequestState, row0: int, pos0: int, n: int,
                 op_specs: Dict[Tuple, List[Tuple]], read_specs: Dict[Tuple, List[Tuple]]) -> None:
    """One request's share of a forward (rows row0.., positions pos0.., n of
    each), in plain integers:

    op_specs[key]   += (row_lo, row_hi, value, value_start or -1 if broadcast, state)
    read_specs[key] += (state, read name, row ranges, absolute position ranges)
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
    for site, reads in s.reads.items():
        for rd in reads:
            segs = rd.positions.segments(pos0, n)
            if segs:
                key = (site, rd.cols, rd.transform, None if rd.sink is None else id(rd.sink))
                read_specs.setdefault(key, []).append(
                    (s, rd.name, [(row0 + lo, row0 + hi) for lo, hi, _ in segs],
                     [(pos0 + lo, pos0 + hi) for lo, hi, _ in segs]))


def build_plan(signature, op_specs: Dict[Tuple, List[Tuple]],
               read_specs: Dict[Tuple, List[Tuple]], device) -> DevicePlan:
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
    read_groups = {}
    for (site, cols, dt, sink), items in read_specs.items():
        rg = ReadGroup(cols, dt)
        if sink is not None:
            rg.sink = items[0][0].sinks[items[0][1]]
        for st, name, rows, _ in items:
            rg.slots.append(ReadSlot(st, name, sum(hi - lo for lo, hi in rows)))
            rg.row_ranges.extend(rows)
        rg.finalize(device)
        read_groups[(site, cols, dt, sink)] = rg
        sites.setdefault(site, SiteWork()).read_groups.append(rg)
    return DevicePlan(signature, sites, read_groups)


# ---------------------------------------------------------------------------
# Kernels: in place, on 2-D (tokens, features) tensors
# ---------------------------------------------------------------------------

def cols(t: torch.Tensor, c: Cols) -> torch.Tensor:
    return t if c is None else t[:, c[0]:c[1]]


def _plus_delta(t: torch.Tensor, s: torch.Tensor, g: OpGroup) -> torch.Tensor:
    """t plus the change a dependent edit makes to the stream value s, in t's dtype."""
    return (t.float() + edits.delta(g.kind, s, g.matrix)).to(t.dtype)


def apply_plain(x: torch.Tensor, g: OpGroup) -> None:
    """Edit a tensor that *is* the site's value."""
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
            else:
                seg.copy_(_plus_delta(seg, seg, g))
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
    else:
        s = t[rows]
        t[rows] = _plus_delta(s, s, g)


def apply_stream(c: torch.Tensor, r: torch.Tensor, g: OpGroup) -> None:
    """Edit the residual stream S = c + r, where c is the pending contribution and
    r the residual the engine's fused add+norm kernel will add it to.

    ``set`` writes the target into c and zeros r, so the kernel's FP32 add yields
    the target exactly; ``scale`` scales both; every other edit changes c only,
    preserving the fused path.
    """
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
            else:
                cs.copy_(_plus_delta(cs, cs.float() + rs.float(), g))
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
    else:
        cr = ct[rows]
        ct[rows] = _plus_delta(cr, cr.float() + rt[rows].float(), g)
