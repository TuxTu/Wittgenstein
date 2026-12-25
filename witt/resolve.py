"""
Resolve: the edits of one state, collapsed.

A prompt keeps its edits as written, one record an edit, each for its whole
region (``ir.Patch``). A state is the prompt after its first k records; lowered
(``witt.compile``), they are wire ops, applied at each site in the order
written: a later one wins on the units it covers. ``resolve`` rewrites the ops
of ONE state into fewer that do the same:

* a record hidden behind a later ``set`` of the same units, whole, is dropped;
* ``set``, ``put``, ``add``, ``scale`` and ``mul`` on the same units compose
  into one step, x' = a·x + b (a: a number, or a factor for every feature), and
  the numbers a ``put`` left at its features. It is worked out once for each
  group of tokens that share a trace, never token by token: the tokens of a
  site are cut where a record's region starts or ends, and inside a cut every
  token has the same records;
* what is left for single tokens is stacked into one write with a row a token.

Edits of other kinds (a projection, a clamp, ...) stay as steps, in order, with
the collapsed parts between them. Nothing is reordered across them.

Each state is resolved on its own, from its own records. A reference made
after k edits reads the state of the first k records, resolved from those k
alone: a record added later, and what it hides or absorbs in a later state's
resolution, cannot change what that reference shows.

The result is the in-order application up to floating-point rounding: one
``a·x + b`` in fp32 instead of a rounding per record. Dropping hidden records
is exact. A run of records is replaced only when that takes fewer steps;
otherwise it stays as written.

``decided`` answers a read without the model: where the trace of a unit ends in
a ``set`` (possibly followed by ``put``, ``add``, ``scale`` and ``mul``), its
value at that site is known from the records alone.
"""
from __future__ import annotations

import operator
from typing import Dict, List, Optional, Tuple

import torch

from .wire import FAR as _FAR
from .wire import Positions, WireOp, ranges_index

#: The kinds that compose: x' = a·x + b, feature by feature.
AFFINE = frozenset({"set", "put", "add", "scale", "mul"})
Spans = List[Tuple[int, int]]                     # disjoint half-open intervals, ascending


# ---------------------------------------------------------------------------
# Sets of positions
# ---------------------------------------------------------------------------

def _spans(pos: Positions) -> Spans:
    return pos.spans()


def _union(a: Spans, b: Spans) -> Spans:
    out: Spans = []
    for lo, hi in sorted([*a, *b]):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _within(small: Spans, big: Spans) -> bool:
    """Whether every position of ``small`` is in ``big``."""
    i = 0
    for lo, hi in small:
        while i < len(big) and big[i][1] <= lo:
            i += 1
        if i == len(big) or big[i][0] > lo or big[i][1] < hi:
            return False
    return True


def _as_positions(spans: Spans) -> Positions:
    """Finite spans as wire positions: a range when they are one."""
    if len(spans) == 1:
        return Positions.range(*spans[0])
    return Positions.list(ranges_index(spans))


def _rows_of(op: WireOp, positions: torch.Tensor) -> torch.Tensor:
    """The row of ``op.value`` that goes with each of ``positions`` (all in ``op.positions``)."""
    pos = op.positions
    if not pos.is_explicit:
        return positions - pos.start
    items, order = pos._sorted
    at = torch.searchsorted(torch.tensor(items), positions)
    return torch.tensor(order)[at]


def _value_at(op: WireOp, positions: Optional[torch.Tensor]) -> torch.Tensor:
    """``op.value`` for ``positions``: itself when it is one row for all (or
    when no positions are named: an open-ended range takes one row)."""
    v = op.value
    if v.dim() == 1 or positions is None:
        return v
    return v[_rows_of(op, positions).to(v.device)]


# ---------------------------------------------------------------------------
# Resolving
# ---------------------------------------------------------------------------

def resolve(ops: List[WireOp]) -> List[WireOp]:
    """Ops that do what ``ops`` do, applied in order at each site, in fewer
    steps. Sites keep the order they first appear in; a site with one op is
    untouched (its tensors are the same objects)."""
    if len(ops) < 2:
        return ops
    sites: Dict[Tuple[int, str], List[WireOp]] = {}
    for o in ops:
        sites.setdefault((o.layer, o.module), []).append(o)
    if len(sites) == len(ops):
        return ops                                   # one record a site: nothing to resolve
    out: List[WireOp] = []
    for at_site in sites.values():
        out.extend(_site(at_site) if len(at_site) > 1 else at_site)
    return out


def _site(ops: List[WireOp]) -> List[WireOp]:
    """One site's ops, in order: hidden records dropped, runs of affine ones composed."""
    out: List[WireOp] = []
    run: List[WireOp] = []
    for o in _visible(ops):
        if o.kind in AFFINE and (not run or run[-1].cols == o.cols):
            run.append(o)
            continue
        out.extend(_compose(run))                    # another kind, or another feature slice: a step
        run = [o] if o.kind in AFFINE else []
        if o.kind not in AFFINE:
            out.append(o)
    out.extend(_compose(run))
    return out


def _visible(ops: List[WireOp]) -> List[WireOp]:
    """Without the ops a later ``set`` hides: every position of theirs is set
    again, whole, after them. Whatever was done to those units in between is
    overwritten with them, so nothing can have carried the hidden op's effect
    elsewhere. (A ``set`` of a feature slice hides nothing here: an edit of
    another kind in between may have read the slice into other features.)
    ``feedback`` is the engine's own step and is never dropped."""
    whole: Spans = []                                # positions set whole by a later op
    kept: List[WireOp] = []
    for o in reversed(ops):
        spans = _spans(o.positions)
        if o.kind != "feedback":
            if not spans:
                continue                             # an edit of no position
            if whole and _within(spans, whole):
                continue
        kept.append(o)
        if o.kind == "set" and o.cols is None:
            whole = _union(whole, spans)
    kept.reverse()
    return kept


def _compose(run: List[WireOp]) -> List[WireOp]:
    """A run of affine ops of one site and feature slice, as one x' = a·x + b
    for each group of tokens with the same trace, and what the ``put`` ops
    among them set, as they leave it."""
    if len(run) < 2:
        return run
    spans = [_spans(o.positions) for o in run]
    # Sweep the tokens: between two consecutive cut points the ops that cover
    # a token are the same. ``groups``: those ops -> the cuts they cover.
    events: Dict[int, List[Tuple[int, bool]]] = {}
    for i, sp in enumerate(spans):
        for lo, hi in sp:
            events.setdefault(lo, []).append((i, True))
            events.setdefault(hi, []).append((i, False))
    points = sorted(events)
    active: set = set()
    groups: Dict[Tuple[int, ...], Spans] = {}
    for lo, hi in zip(points, points[1:]):
        for i, starts in events[lo]:
            (active.add if starts else active.discard)(i)
        if active:
            cover = tuple(sorted(active))
            mine = groups.setdefault(cover, [])
            if mine and mine[-1][1] == lo:
                mine[-1] = (mine[-1][0], hi)
            else:
                mine.append((lo, hi))
    if all(len(cover) == 1 for cover in groups) and len(groups) == len(run):
        stackable = sum(_single(sp) for sp in spans)
        if stackable < 2:
            return run                               # no two overlap, nothing to stack
    first = run[0]

    def op(kind: str, positions: Positions, value=None, scale: float = 1.0) -> WireOp:
        return WireOp(first.layer, first.module, positions, kind, value=value, scale=scale,
                      cols=first.cols)

    out_of: Dict[str, List[WireOp]] = {"scale": [], "mul": [], "set": [], "add": [], "put": []}
    for cover, where in groups.items():
        if len(cover) == 1 and where == spans[cover[0]] and not _single(where):
            o = run[cover[0]]                        # one op, all of it: as it was written
            out_of[o.kind].append(o)
            continue
        tail = where[-1][1] == _FAR                  # an open-ended range: one row for all of it
        finite = where[:-1] if tail else where
        pieces: List[Tuple[Positions, Optional[torch.Tensor]]] = []
        if finite:
            pieces.append((_as_positions(finite), ranges_index(finite)))
        if tail:
            pieces.append((Positions.range(where[-1][0], None), None))
        last_set = max((j for j, i in enumerate(cover) if run[i].kind == "set"), default=0)
        is_set = run[cover[last_set]].kind == "set"
        for positions, at in pieces:
            # x' = a·x + b, and p where p is a number. a: a number, or a tensor of factors.
            a, b, p = 1.0, None, None
            for i in cover[last_set:]:               # in the order written, from the last set on
                o = run[i]
                v = o.scale if o.kind == "scale" else _value_at(o, at).float()
                if o.kind == "set":
                    b = v
                elif o.kind == "put":
                    if is_set:
                        b = _put(b, v)
                    else:
                        p = v if p is None else _put(p, v)
                else:
                    was = p
                    if o.kind == "add":
                        b, p = _on(b, v, operator.add, v), _on(p, v, operator.add)
                    else:
                        a, b, p = _on(a, v, operator.mul), _on(b, v, operator.mul), _on(p, v, operator.mul)
                    if p is not None and bool((p.isnan() & ~was.isnan()).any()):
                        return run                   # ∞·0: a number that is none, which p cannot say
            if is_set:                               # whatever the model holds there: b
                out_of["set"].append(op("set", positions, b))
                continue
            # No set among them: a·x + b, also when a is 0 (a scale by zero is
            # not a set: 0·x is not 0 for an x that is not finite).
            if isinstance(a, torch.Tensor):
                out_of["mul"].append(op("mul", positions, a))
            elif a != 1.0:
                out_of["scale"].append(op("scale", positions, scale=a))
            if b is not None:
                out_of["add"].append(op("add", positions, b))
            if p is not None:
                out_of["put"].append(op("put", positions, p))
    out = [*out_of["scale"], *(o for kind in ("mul", "set", "add", "put") for o in _stack(out_of[kind], op))]
    # Records that overlap only in part can come out as more steps than they
    # were (one group of tokens a combination): then they stay as written.
    return out if len(out) < len(run) else run


def _on(x, v, f, start=None):
    """``f(x, v)``, for a number or a tensor each; ``start`` when there is no x yet."""
    if x is None:
        return start
    both = isinstance(x, torch.Tensor) and isinstance(v, torch.Tensor)
    return f(x, v.to(x.device) if both else v)


def _put(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    v = v.to(x.device)
    return torch.where(v.isnan(), x, v)


def _single(spans: Spans) -> bool:
    return len(spans) == 1 and spans[0][1] - spans[0][0] == 1


def _stack(ops: List[WireOp], op) -> List[WireOp]:
    """Writes of one kind over disjoint tokens: those for one token, or with a
    row a token, as one write with a row a token. One row spread over many
    tokens stays as it is (stacking it would copy it once a token)."""
    stackable = [o for o in ops if o.positions.stop is not None or o.positions.is_explicit
                 if o.value.dim() == 2 or o.positions.count == 1]
    if len(stackable) < 2:
        return ops
    stacked = {id(o) for o in stackable}
    rest = [o for o in ops if id(o) not in stacked]
    rows, where = [], []
    for o in stackable:
        spans = _spans(o.positions)
        at = ranges_index(spans)                     # ascending, like the rows below
        v = o.value
        rows.append(v[None].expand(at.numel(), -1) if v.dim() == 1 else v[_rows_of(o, at).to(v.device)])
        where.append(at)
    at = torch.cat(where)
    order = torch.argsort(at)
    device = rows[0].device
    value = torch.cat([r.to(device) for r in rows])[order.to(device)]
    positions = at[order]
    lo, hi = int(positions[0]), int(positions[-1])
    span = Positions.range(lo, hi + 1) if hi - lo + 1 == positions.numel() else Positions.list(positions)
    return [*rest, op(stackable[0].kind, span, value)]


# ---------------------------------------------------------------------------
# Reads a set decides
# ---------------------------------------------------------------------------

def decided(ops: List[WireOp], layer: int, module: str,
            need: Positions) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """The entries of ``need`` (bounded) at a site that its ops decide without
    the model: (positions ascending, rows in fp32), or None when there are
    none. A unit is decided when a whole-width ``set`` covers it and only
    affine ops follow on it."""
    at_site = [o for o in ops if o.layer == layer and o.module == module]
    if not any(o.kind == "set" and o.cols is None for o in at_site):
        return None
    want = torch.tensor(sorted(need.items.tolist())) if need.is_explicit else \
        torch.arange(need.start, need.stop)
    known = torch.zeros(want.numel(), dtype=torch.bool)
    rows: Optional[torch.Tensor] = None
    for o in at_site:
        pos = o.positions
        if pos.is_explicit:
            items = torch.tensor(pos._sorted[0])
            at = torch.searchsorted(items, want).clamp(max=items.numel() - 1)
            hit = items[at] == want
        else:
            hit = (want >= pos.start) if pos.stop is None else (want >= pos.start) & (want < pos.stop)
        if not bool(hit.any()):
            continue
        if o.cols is None and o.kind == "set":
            v = _value_at(o, want[hit]).float().cpu()
            if rows is None:
                rows = torch.zeros(want.numel(), v.shape[-1])
            rows[hit] = v.detach()
            known |= hit
        elif o.cols is None and o.kind in AFFINE:
            both = hit & known
            if not bool(both.any()):
                continue
            if o.kind == "scale":
                rows[both] = rows[both] * o.scale
                continue
            v = _value_at(o, want[both]).float().cpu().detach()
            rows[both] = (_put(rows[both], v) if o.kind == "put" else
                          rows[both] * v if o.kind == "mul" else rows[both] + v)
        else:
            known &= ~hit                            # an edit that reads the unit, or part of it
    if rows is None or not bool(known.any()):
        return None
    return want[known], rows[known]
