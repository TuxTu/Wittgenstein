"""
Decode graphs with edits and reads in them.

An engine decodes fast by replaying CUDA graphs: its forward, recorded once per
batch size and launched whole, without Python. Nothing of witt is in those, so
a step with something to edit or read cannot replay them, and running the
forward eagerly instead costs two to eight times as much. Such steps get graphs
of their own. The engine's own capture code records them, while it serves, when
the same kind of step keeps coming (``EditGraphs``).

A graph (``EditGraph``) holds the arithmetic of its edits, not their values. At
an edited place it runs *slots*, one after another, on static buffers with one
row per request: ``add`` adds a buffer, ``mul`` multiplies by one, ``put`` takes
a buffer's numbers where a mask says so, and an edit that depends on the state
runs on each request's own matrix, where a mask says so. A row or feature that a
step leaves alone holds the neutral number. The arithmetic and its order are the
eager path's (``forward.apply_plain``, ``apply_stream``), and so are the results
(to the last bit but for matrix products, whose rounding depends on how many
rows they take). A place that is read copies its rows into a buffer.

    fill      before a replay: the step's values into the buffers, and not even
              that while they stay the same from one step to the next
    finish    after it: the reads, gathered from the buffers

So a graph belongs to a batch size, to places and to kinds of edits, never to a
request, a token or a value, and later generations use it again. A step without
work replays the engine's own graph and costs nothing.
"""
from __future__ import annotations

import ctypes
import logging
import math
import os
import time
from bisect import bisect_left
from collections import Counter
from contextlib import contextmanager
from itertools import groupby
from typing import Any, Dict, FrozenSet, Iterator, List, Optional, Sequence, Set, Tuple

import torch

from .forward import Cols, ForwardCtx, OpGroup, Site, SiteWork, apply_plain, cols, plus_delta

log = logging.getLogger("witt.serving")

#: Decode steps that run eagerly before a graph is recorded for their kind; "never": no graphs.
ENV_GRAPH_AFTER = "WITT_GRAPH_AFTER"

#: What one slot does: a family of edits, or (kind, matrix shape, columns) of a dependent one.
Key = Tuple
#: What a graph needs to run a step: per place its slots in order, and whether it is read.
Shape = Tuple[Tuple[Site, Tuple[Key, ...], bool], ...]


# ---------------------------------------------------------------------------
# Slots: one edit's arithmetic, on static buffers
# ---------------------------------------------------------------------------

class Add:
    """x + d; d is 0 where nothing is added."""

    def allocate(self, x: torch.Tensor) -> None:
        self.d = torch.zeros(x.shape, dtype=x.dtype, device=x.device)

    def plain(self, x: torch.Tensor) -> None:
        x.add_(self.d)

    def stream(self, c: torch.Tensor, r: torch.Tensor) -> None:
        c.add_(self.d)                          # moving the contribution moves the stream

    def clear(self) -> None:
        self.d.zero_()

    def write(self, g: OpGroup) -> None:
        apply_plain(self.d, g)


class Mul:
    """x · f in fp32; f is 1 where nothing is multiplied."""

    def allocate(self, x: torch.Tensor) -> None:
        self.f = torch.ones(x.shape, dtype=torch.float32, device=x.device)

    def plain(self, x: torch.Tensor) -> None:
        x.mul_(self.f)

    def stream(self, c: torch.Tensor, r: torch.Tensor) -> None:
        c.mul_(self.f)
        r.mul_(self.f)

    def clear(self) -> None:
        self.f.fill_(1.0)

    def write(self, g: OpGroup) -> None:
        apply_plain(self.f, g)


class Put:
    """v where ``on``, x elsewhere: set, and put, which holds some features only."""

    def allocate(self, x: torch.Tensor) -> None:
        self.v = torch.zeros(x.shape, dtype=x.dtype, device=x.device)
        self.on = torch.zeros(x.shape, dtype=torch.bool, device=x.device)

    def plain(self, x: torch.Tensor) -> None:
        x.copy_(torch.where(self.on, self.v, x))

    def stream(self, c: torch.Tensor, r: torch.Tensor) -> None:
        c.copy_(torch.where(self.on, self.v, c))
        r.masked_fill_(self.on, 0)              # the sum is then the value exactly

    def clear(self) -> None:
        self.on.zero_()

    def write(self, g: OpGroup) -> None:
        if g.nothing:
            return
        on, v = cols(self.on, g.cols), cols(self.v, g.cols)
        for at, value in g.pieces():
            v[at] = value
            on[at] = True if g.kind == "set" else ~value.isnan()


class Dependent:
    """x plus the change its kind of edit makes to x (``edits.delta``), for the
    rows the edit names, each with its request's matrix."""

    def __init__(self, kind: str, shape: Tuple[int, int], c: Cols):
        self.kind, self.shape, self.cols = kind, shape, c

    def allocate(self, x: torch.Tensor) -> None:
        self.matrices = torch.zeros((x.shape[0], *self.shape), dtype=torch.float32, device=x.device)
        self.on = torch.zeros((x.shape[0], 1), dtype=torch.bool, device=x.device)

    def plain(self, x: torch.Tensor) -> None:
        t = cols(x, self.cols)
        t.copy_(torch.where(self.on, plus_delta(t, t, self.kind, self.matrices), t))

    def stream(self, c: torch.Tensor, r: torch.Tensor) -> None:
        ct, rt = cols(c, self.cols), cols(r, self.cols)
        new = plus_delta(ct, ct.float() + rt.float(), self.kind, self.matrices)
        ct.copy_(torch.where(self.on, new, ct))

    def clear(self) -> None:
        self.on.zero_()

    def write(self, g: OpGroup) -> None:
        for at, _ in g.pieces():
            self.matrices[at] = g.matrix
            self.on[at] = True


#: Kind of edit -> the slot that runs it. Any other kind depends on the state: a
#: slot for its kind, the shape of its matrix and its columns.
FAMILIES = {"add": Add, "mul": Mul, "put": Put}
FAMILY = {"add": "add", "scale": "mul", "mul": "mul", "set": "put", "put": "put"}


def key_of(g: OpGroup) -> Key:
    family = FAMILY.get(g.kind)
    return (family,) if family else (g.kind, tuple(torch.atleast_2d(g.matrix).shape), g.cols)


def slots_of(work: SiteWork) -> List[Tuple[Key, List[OpGroup]]]:
    """A place's edits as the slots that run them, in order. Edits of the same
    rank belong to different requests, so to different rows: one slot takes all
    with its key."""
    out: List[Tuple[Key, List[OpGroup]]] = []
    for _, same_rank in groupby(work.groups, key=lambda g: g.rank):
        slots: Dict[Key, List[OpGroup]] = {}
        for g in same_rank:
            slots.setdefault(key_of(g), []).append(g)
        out.extend(sorted(slots.items(), key=lambda kv: str(kv[0])))
    return out


def shape_of(sites: Dict[Site, SiteWork]) -> Shape:
    """What a graph needs to run this work."""
    return tuple((site, tuple(key for key, _ in slots_of(sites[site])), bool(sites[site].read_groups))
                 for site in sorted(sites))


def fit(wanted: Sequence[Key], offered: Sequence[Key]) -> Optional[List[int]]:
    """Which of the slots ``offered`` run those ``wanted``, in the same order; None: they cannot."""
    at, i = [], 0
    for key in wanted:
        while i < len(offered) and offered[i] != key:
            i += 1
        if i == len(offered):
            return None
        at.append(i)
        i += 1
    return at


# ---------------------------------------------------------------------------
# One graph
# ---------------------------------------------------------------------------

class EditGraph:
    """A decode graph for up to ``size`` requests with edits and reads at the
    places of ``shape``. The engine records it by running its forward in
    ``context()``: the hooks then call ``plain``, ``stream_pre`` and
    ``stream_post`` at those places. ``engine``: what the adapter needs to
    replay and to drop it."""

    def __init__(self, size: int, shape: Shape):
        self.size, self.shape = size, shape
        self.places = {site: (keys, read) for site, keys, read in shape}
        self.slots = {site: [FAMILIES[k[0]]() if len(k) == 1 else Dependent(*k) for k in keys]
                      for site, keys, _ in shape}
        self.kept: Dict[Site, torch.Tensor] = {}         # a read place's rows
        self.reached: Counter = Counter()                # (site, part) in the last run recorded
        self.engine: Any = None
        self.alive, self.used = True, 0
        self._ready: Set[int] = set()                    # slots with buffers, by id
        self._busy: Set[int] = set()                     # slots that hold something, by id
        self._filled: Any = None                         # the plan whose values the buffers hold

    # -- recording --------------------------------------------------------------
    def context(self) -> ForwardCtx:
        return ForwardCtx(sites={site: SiteWork() for site in self.places}, states=[],
                          rows=self.size, recording=self)

    def begin_run(self) -> None:
        """The engine runs the forward again (it warms up, then records)."""
        self.reached.clear()

    def _run(self, site: Site, *stream: torch.Tensor) -> None:
        self._whole(site, stream[0])
        for slot in self.slots[site]:
            if id(slot) not in self._ready:              # in the warm-up, so outside the graph
                slot.allocate(stream[0])
                self._ready.add(id(slot))
            slot.plain(*stream) if len(stream) == 1 else slot.stream(*stream)
        self.reached[site, "edit"] += 1

    def _whole(self, site: Site, x: torch.Tensor) -> None:
        if x.shape[0] != self.size:
            raise ValueError(f"{site[1]}[{site[0]}] holds {x.shape[0]} rows, the graph has {self.size}")

    def _keep(self, site: Site, x: torch.Tensor) -> None:
        self._whole(site, x)
        if self.places[site][1]:
            if site not in self.kept:
                self.kept[site] = torch.zeros(x.shape, dtype=x.dtype, device=x.device)
            self.kept[site].copy_(x)
        self.reached[site, "read"] += 1

    def plain(self, site: Site, x: torch.Tensor) -> None:
        if site in self.places:
            self._run(site, x)
            self._keep(site, x)

    def stream_pre(self, site: Site, c: torch.Tensor, r: torch.Tensor) -> None:
        if site in self.places:
            self._run(site, c, r)

    def stream_post(self, site: Site, written: torch.Tensor) -> None:
        if site in self.places:
            self._keep(site, written)

    def problem(self) -> Optional[str]:
        """Why what was recorded cannot stand for the eager forward, or None:
        every place must have been reached exactly once."""
        for site, (keys, read) in self.places.items():
            for part, needed in (("edit", keys), ("read", read)):
                n = self.reached[site, part]
                if needed and n != 1:
                    return f"{site[1]}[{site[0]}] was reached {n} times"
        return None

    # -- replay -------------------------------------------------------------------
    def serves(self, shape: Shape) -> bool:
        for site, keys, read in shape:
            mine, kept = self.places.get(site, ((), False))
            if (read and not kept) or fit(keys, mine) is None:
                return False
        return True

    def fill(self, ctx: ForwardCtx) -> None:
        """Just before the replay: this step's values into the buffers. A plan
        that did not change left them there; a state fed back as the next input
        changes under the same plan."""
        if self._filled is not ctx.sites or any(st.sinks for st in ctx.states):
            self._filled = None
            for site, slots in self.slots.items():
                work = ctx.sites.get(site)
                wanted = [] if work is None else slots_of(work)
                at = dict(zip(fit([k for k, _ in wanted], self.places[site][0]),
                              (groups for _, groups in wanted)))
                for i, slot in enumerate(slots):
                    if id(slot) in self._busy:
                        slot.clear()
                        self._busy.discard(id(slot))
                    for g in at.get(i, ()):
                        self._busy.add(id(slot))
                        slot.write(g)
            self._filled = ctx.sites
        ctx.graph = self
        for st in ctx.states:
            st.graph_forwards += 1

    def finish(self, ctx: ForwardCtx, rt) -> None:
        """After the replay: the reads, from the rows it kept."""
        for site, work in ctx.sites.items():
            if work.read_groups:
                read = rt.read_logits if site[1] == "logits" else rt.read
                read(ctx, site, work, self.kept[site], stays=True)
            ctx.done.update(((site, "edit"), (site, "read")))

    def forget(self) -> None:
        """Let go of the last step's values (their requests are gone)."""
        self._filled = None

    def bytes(self) -> int:
        buffers = [t for slots in self.slots.values() for s in slots for t in vars(s).values()]
        return sum(t.numel() * t.element_size() for t in buffers + list(self.kept.values())
                   if isinstance(t, torch.Tensor))


# ---------------------------------------------------------------------------
# Freeing what the engine recorded
# ---------------------------------------------------------------------------

@contextmanager
def keeping(made: List[Any]) -> Iterator[None]:
    """Notes in ``made`` every ``torch.cuda.CUDAGraph`` created inside, for
    ``free``, and has PyTorch never destroy it. cuBLAS writes the partial sums
    of a matrix product to a scratch buffer, one per stream, whose address every
    graph recorded on that stream holds, the engine's own included. PyTorch's
    destructor of any one graph frees that buffer (2.13 and 2.14:
    ``CUDAGraph::reset`` calls ``clearCublasWorkspacesForStream``), and the
    others go on writing there, into whatever has the memory next."""
    kind = torch.cuda.CUDAGraph
    own = kind.__dict__["__new__"]

    def new(cls, *args, **kwargs):
        graph = own.__func__(cls, *args, **kwargs)
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(graph))          # a reference nobody gives back
        made.append(graph)
        return graph
    kind.__new__ = staticmethod(new)
    try:
        yield
    finally:
        kind.__new__ = own


def free(made: List[Any]) -> None:
    """Free the graphs in ``made`` and nothing else (see ``keeping``). None may be
    running. An empty Python object stays of each."""
    runtime = ctypes.CDLL("libcudart.so." + torch.version.cuda.split(".")[0])
    for graph in made:
        try:
            recorded = graph.raw_cuda_graph_exec()
        except RuntimeError:                                         # its recording failed: there is none
            continue
        runtime.cudaGraphExecDestroy(ctypes.c_void_p(recorded))
    made.clear()


# ---------------------------------------------------------------------------
# Which graphs there are, and when to record another
# ---------------------------------------------------------------------------

class EditGraphs:
    """The graphs recorded so far. Every decision follows from the programs and
    the steps alone, so the GPUs of a tensor-parallel engine, which must record
    and replay together, decide the same."""

    #: Eager steps of a kind before its graph is recorded (recording takes a few steps' time).
    AFTER = 4
    #: A kind's next graph is for this many times the requests of its last: a batch
    #: that grows step by step does not record at every size on its way.
    GROW = 4
    #: Steps in a graph more than twice too large before a smaller one is recorded.
    SHRINK = 32
    #: Graphs kept, and bytes of their buffers: past either, the longest unused goes.
    KEEP, KEEP_BYTES = 16, 1 << 29

    def __init__(self) -> None:
        after = os.environ.get(ENV_GRAPH_AFTER, "")
        self.off = after == "never"
        self.after = int(after) if after.isdigit() else self.AFTER
        self.graphs: List[EditGraph] = []
        self.recorded, self.seconds = 0, 0.0
        self._waited: Counter = Counter()
        self._refused: Set[FrozenSet] = set()
        self._clock = 0

    def serve(self, rt, ctx: ForwardCtx, n: int) -> Optional[EditGraph]:
        """The graph for this decode step of ``n`` requests, recorded now if its
        kind keeps coming; None: the step runs eagerly."""
        sizes = rt.graph_sizes()
        if self.off or not sizes or n > sizes[-1]:
            return None
        plan = ctx.plan
        if plan.shape is None:
            plan.shape = shape_of(ctx.sites)
        if not plan.shape:
            return None
        graph = plan.graph
        if graph is None or not graph.alive or graph.size < n:
            graph = min((g for g in self.graphs if g.size >= n and g.serves(plan.shape)),
                        key=lambda g: (g.size, len(g.shape)), default=None)
        size = sizes[bisect_left(sizes, n)]              # the engine's own for n requests
        if graph is None or graph.size > 2 * size:
            graph = self._wait(rt, plan.shape, sizes, size, graph)
        if graph is not None:
            self._clock += 1
            graph.used = self._clock
        plan.graph = graph
        return graph

    def _wait(self, rt, shape: Shape, sizes: Sequence[int], size: int,
              graph: Optional[EditGraph]) -> Optional[EditGraph]:
        """One more step without a graph (``graph`` None), or in one too large."""
        kind = kind_of(shape)
        if kind in self._refused:
            return graph
        key, after = (kind, self.after) if graph is None else ((kind, size), self.SHRINK)
        if len(self._waited) > 4096:                     # a server's lifetime of kinds
            self._waited.clear()
        self._waited[key] += 1
        if self._waited[key] <= after:
            return graph
        if graph is None:
            before = [g.size for g in self.graphs if kind_of(g.shape) == kind and g.size < size]
            if before:
                size = max(size, sizes[min(bisect_left(sizes, self.GROW * max(before)), len(sizes) - 1)])
        return self._record(rt, self._widen(rt, shape, kind), size, kind) or graph

    def _widen(self, rt, shape: Shape, kind: FrozenSet) -> Shape:
        """The places to record: those of this step, unless the same kind of step
        came before at other layers. Someone is going through the layers then,
        and one graph with all of them serves every turn."""
        mine = {site for site, _, _ in shape}
        if not any(kind_of(g.shape) == kind and set(g.places) != mine for g in self.graphs):
            return shape
        slots: Dict[str, Tuple[List[Key], bool]] = {}    # per module, what any layer needs
        for (_, module), keys, read in shape:
            have, was_read = slots.get(module, ([], False))
            slots[module] = (have if fit(keys, have) is not None else have + list(keys),
                             was_read or read)
        return tuple((site, tuple(slots[site[1]][0]), slots[site[1]][1])
                     for site in sorted(rt.available) if site[1] in slots)

    def _record(self, rt, shape: Shape, size: int, kind: FrozenSet) -> Optional[EditGraph]:
        graph, t0 = EditGraph(size, shape), time.perf_counter()
        matrices = 4 * size * sum(math.prod(k[1]) for _, keys, _ in shape for k in keys if len(k) > 1)
        try:
            if matrices > self.KEEP_BYTES:
                raise MemoryError(f"a matrix per request takes {matrices >> 20} MB")
            rt.record_graph(graph)
            problem = graph.problem()
        except Exception as e:  # noqa: BLE001 — the step can always run eagerly
            problem = f"{type(e).__name__}: {e}"
        if not rt.agreed(problem is None):
            log.warning("witt: no decode graph for %s: %s; such steps stay eager",
                        _describe(shape), problem or "another GPU could not record it")
            self._refused.add(kind)
            self._drop(rt, graph)
            return None
        took = time.perf_counter() - t0
        self.recorded += 1
        self.seconds += took
        self._clock += 1
        graph.used = self._clock
        self.graphs.append(graph)
        log.info("witt: a decode graph for up to %d requests with %s, recorded in %.0f ms", size,
                 _describe(shape), took * 1e3)
        while len(self.graphs) > 1 and (len(self.graphs) > self.KEEP
                                        or sum(g.bytes() for g in self.graphs) > self.KEEP_BYTES):
            oldest = min(self.graphs, key=lambda g: g.used)     # never the new one: used last
            self.graphs.remove(oldest)
            self._waited[kind_of(oldest.shape)] = -self.SHRINK  # more kinds than are kept: not at once again
            self._drop(rt, oldest)
        return graph

    @staticmethod
    def _drop(rt, graph: EditGraph) -> None:
        graph.alive = False
        try:
            rt.drop_graph(graph)
        except Exception:  # noqa: BLE001
            log.exception("witt: dropping a decode graph failed")

    def forget(self) -> None:
        """No request is running: let go of the last steps' values."""
        for g in self.graphs:
            g.forget()


def kind_of(shape: Shape) -> FrozenSet:
    """A shape whatever its layers: the same edits and reads at another layer are the same kind."""
    return frozenset((module, keys, read) for (_, module), keys, read in shape)


def _describe(shape: Shape) -> str:
    edited = sum(bool(keys) for _, keys, _ in shape)
    return f"edits at {edited} and reads at {sum(read for _, _, read in shape)} places"
