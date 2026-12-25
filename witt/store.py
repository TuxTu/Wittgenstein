"""
The store: every hidden state witt keeps, in one place, under one size limit.

The store is a container and nothing else. It is given an index and answers
for it: which of these vectors are not kept, keep these, give me those. It
knows nothing of prompts, edits or generations: whoever calls it has worked
the index out (``witt.sheet``).

    blank(label, keys, tokens)          which of them are not kept
    fill(label, keys, tokens, vectors)  keep them
    read(label, keys, tokens)           the vectors, from what is kept
    copy(src, dst, wanted)              dst gets src's index, the lines wanted; the vectors are shared
    drop(number)                        everything kept under a number goes

**The index** is a position, then a time: whose tables (a number: every prompt
has its own, and so has what a generation produced), the layer and module
(``compile.CaptureKey``, with the part when only part of a vector was read),
the token, and last the time: which edit's version of that unit, in the order
the edits were written (0: the version no edit has reached, which is what a
hidden state is until an edit reaches it). ``label`` carries the first and the
last: (number, time). A vector kept for a time is that unit's value for that
time, always: a unit can have several, one a time. The layers of one read are
asked for, filed and given back in one call (``keys``: one for each).

**The layout** follows the index. There is one item for a number, layer and
module: a table with a line for each kept vector, indexed by token and, for
one token, by time, the newest first (``Table``). Only tokens that were asked
for have a line. The vectors themselves stay as they came: what a read
returned, at one layer or at several, is one tensor, next to the sorted list
of its tokens (``Capture``), and the tables point into it.

**Part of a vector** (a feature slice), or what a read was reduced to (a few of
its numbers, a projection), is kept as that when it is all that was read; when
the whole vector is kept, the part is taken from it, or computed from it.

**Shared vectors.** ``copy`` gives one number the index of another (a clone
and its parent): new lines, pointing at the same tensors. A tensor is never
changed once it is kept, so sharing is safe; adding tokens to a version makes
that version a tensor of its own, and leaves the other index as it was. A
tensor is counted once towards the size, and goes when the last line pointing
into it does.

**Size.** What is kept under a number is dropped when told (``drop``). And,
least recently used first, when the store is over its limit: what came in one
tensor is used, and dropped, at once. A dropped vector is blank again.
"""
from __future__ import annotations

import functools
from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import groupby
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .compile import CaptureKey
from .core.sites import ModelSpec
from .errors import CompileError
from .transforms import apply
from .wire import Positions, keep_latest

# ---------------------------------------------------------------------------
# What a read returned
# ---------------------------------------------------------------------------

@dataclass(eq=False)
class Capture:
    """What a read returned: one row a token, at sorted absolute positions; of
    several layers, (layers, tokens, width). Only the tokens that were asked for
    have a row."""

    positions: torch.Tensor
    rows: torch.Tensor
    _index: Optional[Dict[int, int]] = None      # position -> row, built on first use
    _span: Optional[Tuple[int, int, bool]] = None
    #: in the store: how many versions are in it (one a number, layer, module and
    #: time), and which: number -> [(keys, time)]
    versions: int = 0
    under: Dict[int, List[Tuple[Sequence[CaptureKey], int]]] = field(default_factory=dict)

    def index(self) -> Dict[int, int]:
        if self._index is None:
            self._index = {p: i for i, p in enumerate(self.positions.tolist())}
        return self._index

    def span(self) -> Tuple[int, int, bool]:
        """(first position, last position, whether every position between is here)."""
        if self._span is None:
            n = self.positions.numel()
            first, last = int(self.positions[0]), int(self.positions[-1])
            self._span = (first, last, last - first + 1 == n)
        return self._span


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _items(pos: Positions) -> List[int]:
    return pos.items.tolist() if pos.is_explicit else list(range(pos.start, pos.stop))


def _positions(items: List[int]) -> Optional[Positions]:
    """Sorted positions as a range when they are one, else a list; None for none."""
    if not items:
        return None
    if items[-1] - items[0] + 1 == len(items):
        return Positions.range(items[0], items[-1] + 1)
    return Positions.list(items)


def _lacks(c: Capture, pos: Positions) -> Optional[Positions]:
    """The positions of ``pos`` (bounded) that ``c`` has no row for; None when it has all."""
    if not c.positions.numel():
        return pos
    first, last, dense = c.span()
    if not pos.is_explicit:
        a, b = pos.start, pos.stop
        if dense:
            if first <= a and b - 1 <= last:
                return None
            return _positions([*range(a, min(b, first)), *range(max(a, last + 1), b)])
        have = c.index()
        return _positions([t for t in range(a, b) if t not in have])
    want = sorted(pos.items.tolist())
    if dense:
        return _positions([t for t in want if not first <= t <= last])
    have = c.index()
    return _positions([t for t in want if t not in have])


def _select(c: Capture, pos: Positions, what, layers: Union[None, int, slice] = None) -> torch.Tensor:
    """A capture's rows at ``pos``, in the order ``pos`` gives them (``layers``:
    at these of its layers). A view of them where they are consecutive."""
    have, at = c.rows if layers is None else c.rows[layers], _find(c, pos, what)
    if isinstance(at, torch.Tensor):
        return have.index_select(-2, at.to(have.device))
    a, b = at
    return have if b - a == have.shape[-2] else have[..., a:b, :]


def _find(c: Capture, pos: Positions, what) -> Union[Tuple[int, int], torch.Tensor]:
    """Which rows of a capture ``pos`` are: (first, end) when they are consecutive, else their numbers."""
    n = c.positions.numel()
    first, last, dense = c.span() if n else (pos.first, pos.first - 1, True)
    if not pos.is_explicit:
        a, b = pos.start, max(pos.start, last + 1) if pos.stop is None else pos.stop
        if a == b or (dense and first <= a and b <= last + 1):
            return (a - first, b - first) if a < b else (0, 0)
        want = torch.arange(a, b)
    elif pos.count <= 64:                          # a few positions: no tensor search
        items = pos.items.tolist()
        if dense:
            rows = [p - first if p <= last else -1 for p in items]
        else:
            index = c.index()
            rows = [index.get(p, -1) for p in items]
        if min(rows) < 0:
            raise _not_computed(what, [p for p, r in zip(items, rows) if r < 0])
        if all(b == a + 1 for a, b in zip(rows, rows[1:])):
            return rows[0], rows[-1] + 1
        return torch.tensor(rows)
    else:
        want = pos.items
    idx = torch.searchsorted(c.positions, want)
    ok = ((idx < n) & (c.positions[idx.clamp(max=n - 1)] == want)) if n else torch.zeros_like(want, dtype=torch.bool)
    if not bool(ok.all()):
        raise _not_computed(what, want[~ok].tolist())
    return idx


def _not_computed(what, missing: List[int]) -> CompileError:
    return CompileError(f"{what} was not computed at positions {missing[:8]} "
                        "(beyond the run, or never captured)")


def _empty(spec: ModelSpec, ck: CaptureKey, keys: Optional[int]) -> Capture:
    """A capture of no positions, as wide as the read's rows would be."""
    _, module, cols, transform, _ = ck
    width = spec.width(module, cols, keys) or 0
    if transform is not None:
        width = transform.width(width, spec.vocab_size)
    return Capture(torch.empty(0, dtype=torch.int64), torch.empty(0, width))


# ---------------------------------------------------------------------------
# The store
# ---------------------------------------------------------------------------

#: The ends of an index: (whose tables: a number; the time: which edit's version, 0: none).
Label = Tuple[int, int]


def whole(ck: CaptureKey) -> Optional[CaptureKey]:
    """The key of the vector that ``ck`` is a slice or a reduction of; None when
    it is the vector itself, or takes more than that (``Transform.of_vector``)."""
    t = ck.transform
    if ck.grad or (t is None and ck.cols is None) or (t is not None and not t.of_vector):
        return None
    return ck._replace(cols=None, transform=None)


def _derive(ck: CaptureKey, rows: torch.Tensor) -> torch.Tensor:
    """What ``ck`` reads, from the whole vectors."""
    if ck.cols is not None:
        rows = rows[:, ck.cols[0]:ck.cols[1]]
    t = ck.transform
    if t is None:
        return rows
    return apply(t, rows, args=[None if a is None else a.to(rows.device) for a in t.tensors()])


class Table:
    """The kept vectors of one number, layer and module. As an index it is
    sorted by token and, for one token, by time, the newest first (``lines``).
    The vectors of one time are held together: a version is a capture, and
    which of its layers this one is. Adding to a version, or dropping one,
    leaves the others untouched (one tensor for all of them would be copied
    whole at every edit of a sweep)."""

    __slots__ = ("versions",)

    def __init__(self) -> None:
        self.versions: Dict[int, Tuple[Capture, int]] = {}      # time -> its tokens and vectors

    def lines(self) -> List[Tuple[int, int]]:
        """The index, as it is ordered: (token, time), by token, and for one
        token the newest first."""
        return sorted(((t, time) for time, (c, _) in self.versions.items() for t in c.positions.tolist()),
                      key=lambda line: (line[0], -line[1]))

    def vector(self, token: int, time: int) -> torch.Tensor:
        c, layer = self.versions[time]
        return c.rows[layer, c.index()[token]]


Version = Optional[Tuple[Capture, int]]


def _version(tables: Dict[CaptureKey, Table], ck: Optional[CaptureKey], time: int) -> Version:
    t = tables.get(ck)
    return None if t is None else t.versions.get(time)


def _in_one(found: Sequence[Version]) -> Optional[Tuple[Capture, slice]]:
    """The capture all of these are in, one layer after another; None when they are not."""
    if found[0] is None:
        return None
    c, first = found[0]
    for i, v in enumerate(found):
        if v is None or v[0] is not c or v[1] != first + i:
            return None
    return c, slice(first, first + len(found))


class Store:
    def __init__(self, spec: ModelSpec, limit: int = 4 << 30):
        self.spec = spec
        self.limit = limit                               # bytes of vectors kept between calls
        self.nbytes = 0                                  # each tensor once, however many lines point into it
        #: a number -> layer and module (a capture key) -> the table of its kept vectors
        self._tables: Dict[int, Dict[CaptureKey, Table]] = {}
        #: the captures the tables point into, least recently used first
        self._used: "OrderedDict[Capture, None]" = OrderedDict()

    def __len__(self) -> int:
        """How many versions (one a number, layer, module, part and time) are kept."""
        return sum(c.versions for c in self._used)

    def holds(self, number: int) -> bool:
        """Whether anything is kept under a number."""
        return number in self._tables

    # -- captures, counted once ------------------------------------------------------------
    def _hold(self, c: Capture, number: int, keys: Sequence[CaptureKey], time: int) -> None:
        """Versions of these keys are in a capture: the newest in the order of use."""
        if not c.versions:
            self.nbytes += _nbytes(c.rows)
        c.versions += len(keys)
        c.under.setdefault(number, []).append((keys, time))
        self._used[c] = None
        self._used.move_to_end(c)

    def _let_go(self, c: Capture, versions: int = 1) -> None:
        c.versions -= versions
        if not c.versions:
            del self._used[c]
            self.nbytes -= _nbytes(c.rows)

    # -- blank, fill, read ---------------------------------------------------------------
    # ``keys``: what one read captures, at each of its layers.

    def blank(self, label: Label, keys: Sequence[CaptureKey], need: Positions) -> Dict[CaptureKey, Positions]:
        """The tokens of ``need`` (bounded) that have no vector, at each of
        ``keys`` that lacks some."""
        number, time = label
        tables = self._tables.get(number)
        if tables is None:
            return dict.fromkeys(keys, need)
        out: Dict[CaptureKey, Positions] = {}
        part, seen, lacks = whole(keys[0]) is not None, None, None
        for ck in keys:
            lacking, v = need, _version(tables, ck, time)
            if v is not None:
                if v[0] is not seen:                     # as a rule the layer before was in the same
                    seen, lacks = v[0], _lacks(v[0], need)
                lacking = lacks
            if part and lacking is not None:             # part of a vector that is kept whole
                v = _version(tables, whole(ck), time)
                lacking = lacking if v is None else _lacks(v[0], lacking)
            if lacking is not None:
                out[ck] = lacking
        return out

    def fill(self, label: Label, keys: Sequence[CaptureKey], positions: torch.Tensor, rows: torch.Tensor) -> None:
        """Keep vectors: (layers, tokens, width), at each of ``keys`` one for each
        of the ascending ``positions``, in memory of their own. What is kept
        stays as it is: a token given again keeps its first vector, and a tensor
        that is replaced is not changed (another index may point into it)."""
        if positions.numel() == 0:
            return
        number, time = label
        tables = self._tables.setdefault(number, {})
        mine, was = [], []
        for i, ck in enumerate(keys):
            t = tables.get(ck)
            if t is None:
                t = tables[ck] = Table()
            v = t.versions.get(time)
            mine.append(t)
            was.append(None if v is None else (v[0], v[1] - i))
        # Layers in the same case stay together: as a rule all, and nothing was there.
        for old, layers in groupby(range(len(keys)), key=was.__getitem__):
            layers = list(layers)
            a, b = layers[0], layers[-1] + 1
            new = Capture(positions, rows if b - a == len(keys) else rows[a:b].clone())
            if old is not None:                          # more tokens of versions that were there
                c, shift = old
                kept = c.rows[a + shift:b + shift]
                new = Capture(*keep_latest(torch.cat([positions, c.positions]),
                                           torch.cat([new.rows.to(kept.dtype), kept], dim=1)))
            for i in layers:
                mine[i].versions[time] = (new, i - a)
            self._hold(new, number, keys if b - a == len(keys) else keys[a:b], time)
            if old is not None:
                self._let_go(c, b - a)

    def read(self, label: Label, keys: Sequence[CaptureKey], pos: Positions, what) -> torch.Tensor:
        """The vectors at ``pos`` (bounded), in ``pos``'s order: (layers, tokens,
        width). Where they are consecutive, a view of what is kept: to look at,
        not to change."""
        number, time = label
        tables, part = self._tables.get(number, {}), whole(keys[0]) is not None
        found = [_version(tables, ck, time) for ck in keys]
        one = _in_one(found)
        if one is not None and (not part or _lacks(one[0], pos) is None):
            self._used.move_to_end(one[0])
            return _select(one[0], pos, what, one[1])
        if part and not any(found):
            one = _in_one([_version(tables, whole(ck), time) for ck in keys])
            if one is not None:
                self._used.move_to_end(one[0])
                rows = _select(one[0], pos, what, one[1])
                return _derive(keys[0], rows.flatten(0, 1)).unflatten(0, rows.shape[:2])
        each = [self._layer(tables, ck, time, v, pos, what) for ck, v in zip(keys, found)]
        dtype = functools.reduce(torch.promote_types, [x.dtype for x in each])
        return torch.stack([x.to(dtype) for x in each])

    def _layer(self, tables: Dict[CaptureKey, Table], ck: CaptureKey, time: int, v: Version,
               pos: Positions, what) -> torch.Tensor:
        """The vectors of one layer. Part of a vector: from where it is kept as a
        part, and from the whole vector where that is kept."""
        w = _version(tables, whole(ck), time)
        lacking = pos if v is None else None if w is None else _lacks(v[0], pos)
        if w is None and v is None:
            raise _not_computed(what, _items(pos))
        if v is not None:
            self._used.move_to_end(v[0])
            if lacking is None:
                return _select(v[0], pos, what, v[1])
        self._used.move_to_end(w[0])
        if lacking.count == pos.count:
            return _derive(ck, _select(w[0], pos, what, w[1]))
        have = v[0].index()
        items = _items(pos)
        mine = [j for j, x in enumerate(items) if x in have]
        rest = [j for j, x in enumerate(items) if x not in have]
        part = _select(v[0], Positions.list([items[j] for j in mine]), what, v[1])
        out = part.new_empty((len(items), part.shape[1]))
        out[torch.tensor(mine)] = part
        out[torch.tensor(rest)] = _derive(ck, _select(w[0], Positions.list([items[j] for j in rest]),
                                                      what, w[1])).to(part.dtype)
        return out

    # -- one index from another ------------------------------------------------------------
    def copy(self, src: int, dst: int,
             wanted: Callable[[CaptureKey, int], Optional[Tuple[int, Optional[int]]]]) -> None:
        """Give ``dst`` the index ``src`` has: lines of its own, pointing at the
        same vectors. ``wanted(ck, time)`` says which time a version has in
        ``dst`` and up to which token it is meant (None: all of it), or None
        for one that is not. Nothing is copied but the index, except where
        ``dst`` gets a part of a version, or adds it to one it has: those are
        vectors of its own. What ``dst`` already has stays."""
        for ck, table in self._tables.get(src, {}).items():
            for was, (c, layer) in table.versions.items():
                want = wanted(ck, was)
                if want is None:
                    continue
                time, end = want
                tables = self._tables.setdefault(dst, {})
                there = _version(tables, ck, time) is not None
                if end is not None:                      # its first tokens
                    k = int(torch.searchsorted(c.positions, end))
                    if k < c.positions.numel() or there:
                        self.fill((dst, time), (ck,), c.positions[:k].clone(), c.rows[layer:layer + 1, :k].clone())
                        continue
                if not there:
                    tables.setdefault(ck, Table()).versions[time] = (c, layer)
                    self._hold(c, dst, (ck,), time)
        if not self._tables.get(dst, True):
            del self._tables[dst]                        # nothing was wanted

    # -- size --------------------------------------------------------------------------
    def drop(self, number: int) -> None:
        """Drop what is kept under a number."""
        for t in self._tables.pop(number, {}).values():
            for c, _ in t.versions.values():
                c.under.pop(number, None)
                self._let_go(c)

    def evict(self) -> None:
        """Drop the least recently used captures until the store is within its
        limit (the most recent one always stays)."""
        while self.nbytes > self.limit and len(self._used) > 1:
            self._remove(next(iter(self._used)))

    def clear(self) -> None:
        """Drop every vector."""
        for c in list(self._used):
            self._remove(c)

    def _remove(self, c: Capture) -> None:
        """Drop a capture: every version that is in it, whoever's."""
        for number, filed in c.under.items():
            tables = self._tables.get(number, {})
            for keys, time in filed:
                for ck in keys:
                    v = _version(tables, ck, time)
                    if v is not None and v[0] is c:      # not replaced since
                        del tables[ck].versions[time]
                        if not tables[ck].versions:
                            del tables[ck]
                            if not tables:
                                del self._tables[number]
        self._let_go(c, c.versions)
