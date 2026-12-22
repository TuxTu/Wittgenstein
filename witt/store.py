"""
The store: every hidden state witt keeps, in one place, under one size limit.

The store is a container and nothing else. It is given an index and answers
for it: which of these vectors are not kept, keep these, give me those. It
knows nothing of prompts, edits or generations: whoever calls it has worked
the index out (``witt.sheet``).

    blank(label, ck, tokens)            which of them are not kept
    fill(label, ck, tokens, vectors)    keep them
    read(label, ck, tokens)             the vectors, from what is kept
    copy(src, dst, wanted)              dst gets src's index, the lines wanted; the vectors are shared
    drop(number)                        everything kept under a number goes

**The index** is a position, then a time: whose tables (a number: every prompt
has its own, and so has what a generation produced), the layer and module
(``compile.CaptureKey``, with the part when only part of a vector was read),
the token, and last the time: which edit's version of that unit, in the order
the edits were written (0: the version no edit has reached, which is what a
hidden state is until an edit reaches it). ``label`` carries the first and the
last: (number, time). A vector kept for a time is that unit's value for that
time, always: a unit can have several, one a time.

**The layout** follows the index. There is one item for a number, layer and
module: a table with a line for each kept vector, indexed by token and, for
one token, by time, the newest first (``Table``). Only tokens that were asked
for have a line. The vectors of one time are held together in one tensor, next
to the sorted list of their tokens (``Capture``).

**Part of a vector** (a feature slice) is kept as that part when it is all that
was read; when the whole vector is kept, the part is taken from it.

**Shared vectors.** ``copy`` gives one number the index of another (a clone
and its parent): new lines, pointing at the same tensors. A tensor is never
changed once it is kept, so sharing is safe; adding tokens to a version makes
that version a tensor of its own, and leaves the other index as it was. A
tensor is counted once towards the size, and goes when the last line pointing
at it does.

**Size.** What is kept under a number is dropped when told (``drop``). And,
least recently used first, when the store is over its limit. A dropped vector
is blank again.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch

from .compile import CaptureKey
from .core.sites import ModelSpec
from .errors import CompileError
from .wire import Positions, keep_latest

# ---------------------------------------------------------------------------
# Entries of one layer and module
# ---------------------------------------------------------------------------

@dataclass
class Capture:
    """Entries of one layer and module: one row a token, at sorted absolute
    positions. Only the tokens that were asked for have a row."""

    positions: torch.Tensor
    rows: torch.Tensor
    _index: Optional[Dict[int, int]] = None      # position -> row, built on first use
    _span: Optional[Tuple[int, int, bool]] = None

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


def _select(c: Capture, pos: Positions, what: str) -> torch.Tensor:
    """A capture's rows at ``pos``, in the order ``pos`` gives them."""
    have_pos, have = c.positions, c.rows
    n = have_pos.numel()
    if pos.is_explicit and pos.count <= 64:        # a few positions: no tensor search
        want = pos.items.tolist()
        index = c.index()
        rows = [index.get(p, -1) for p in want]
        if min(rows) < 0:
            raise _not_computed(what, [p for p, r in zip(want, rows) if r < 0])
        if len(rows) == 1:
            return have[rows[0]:rows[0] + 1]
        return have.index_select(0, torch.tensor(rows, device=have.device))
    if pos.is_explicit:
        want = pos.items
    else:
        stop = pos.stop if pos.stop is not None else (int(have_pos[-1]) + 1 if n else pos.start)
        if n and n == stop - pos.start and int(have_pos[0]) == pos.start and int(have_pos[-1]) == stop - 1:
            return have                            # the capture is exactly this range: no copy
        want = torch.arange(pos.start, stop)
    idx = torch.searchsorted(have_pos, want)
    ok = ((idx < n) & (have_pos[idx.clamp(max=n - 1)] == want)) if n else torch.zeros_like(want, dtype=torch.bool)
    if not bool(ok.all()):
        raise _not_computed(what, want[~ok].tolist())
    return have.index_select(0, idx.to(have.device))


def _not_computed(what: str, missing: List[int]) -> CompileError:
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


def _whole(ck: CaptureKey) -> Optional[CaptureKey]:
    """The key of the whole vector a feature slice is part of; None when
    ``ck`` is not a plain slice."""
    if ck.cols is None or ck.transform is not None or ck.grad:
        return None
    return ck._replace(cols=None)


class Table:
    """The kept vectors of one number, layer and module. As an index it is
    sorted by token and, for one token, by time, the newest first (``lines``).
    The vectors of one time are held together, each version a ``Capture``:
    adding to a version, or dropping one, leaves the others untouched (one
    tensor for all of them would be copied whole at every edit of a sweep)."""

    __slots__ = ("versions",)

    def __init__(self):
        self.versions: Dict[int, Capture] = {}           # time -> its tokens and vectors

    def of(self, time: int) -> Optional[Capture]:
        return self.versions.get(time)

    def add(self, time: int, positions: torch.Tensor, rows: torch.Tensor):
        """Vectors for ``time`` at ``positions``. Returns (the tensor the
        version held before, or None; the tensor it holds now). What is kept
        stays as it is: a token given again keeps its first vector. The tensor
        held before is not changed (another index may point at it)."""
        c = self.versions.get(time)
        if c is None:
            self.versions[time] = Capture(positions, rows)
            return None, rows
        old = c.rows
        c.positions, c.rows = keep_latest(torch.cat([positions, c.positions]),
                                          torch.cat([rows.to(old.dtype), old]))
        c._index = c._span = None
        return old, c.rows

    def lines(self) -> List[Tuple[int, int]]:
        """The index, as it is ordered: (token, time), by token, and for one
        token the newest first."""
        return sorted(((t, time) for time, c in self.versions.items() for t in c.positions.tolist()),
                      key=lambda line: (line[0], -line[1]))

    def vector(self, token: int, time: int) -> torch.Tensor:
        c = self.versions[time]
        return c.rows[c.index()[token]]


class Store:
    def __init__(self, spec: ModelSpec, limit: int = 4 << 30):
        self.spec = spec
        self.limit = limit                               # bytes of vectors kept between calls
        self.nbytes = 0                                  # each tensor once, however many lines point at it
        #: (number, capture key) -> the table of its kept vectors
        self._blocks: Dict[tuple, Table] = {}
        #: (number, capture key, time): the versions kept, least recently used first
        self._used: "OrderedDict[tuple, None]" = OrderedDict()
        self._owned: Dict[int, set] = {}                 # a number -> its versions
        self._held: Dict[int, int] = {}                  # a tensor of vectors (its id) -> the versions holding it

    def __len__(self) -> int:
        """How many versions (one a number, layer, module, part and time) are kept."""
        return len(self._used)

    # -- tensors, counted once -------------------------------------------------------------
    def _hold(self, rows: torch.Tensor) -> None:
        n = self._held.get(id(rows), 0)
        if not n:
            self.nbytes += _nbytes(rows)
        self._held[id(rows)] = n + 1

    def _let_go(self, rows: torch.Tensor) -> None:
        n = self._held[id(rows)] - 1
        if n:
            self._held[id(rows)] = n
        else:
            del self._held[id(rows)]
            self.nbytes -= _nbytes(rows)

    # -- blank, fill, read ---------------------------------------------------------------
    def _version(self, number: int, ck: CaptureKey, time: int) -> Optional[Capture]:
        t = self._blocks.get((number, ck))
        return None if t is None else t.versions.get(time)

    def blank(self, label: Label, ck: CaptureKey, need: Positions) -> Optional[Positions]:
        """The tokens of ``need`` (bounded) that have no vector; None when all have."""
        number, time = label
        c = self._version(number, ck, time)
        lacking = need if c is None else _lacks(c, need)
        if lacking is not None and ck.cols is not None:
            whole = _whole(ck)
            if whole is not None:
                c = self._version(number, whole, time)
                if c is not None:                        # part of a vector that is kept whole
                    lacking = _lacks(c, lacking)
        return lacking

    def fill(self, label: Label, ck: CaptureKey, positions: torch.Tensor, rows: torch.Tensor) -> None:
        """Keep vectors: ``rows``, one a token, at ascending ``positions``."""
        if positions.numel() == 0:
            return
        number, time = label
        t = self._blocks.get((number, ck))
        if t is None:
            t = self._blocks[(number, ck)] = Table()
        old, new = t.add(time, positions, rows)
        self._hold(new)
        if old is not None:                              # the version was there: more of its tokens
            self._let_go(old)
            self._used.move_to_end((number, ck, time))
            return
        vk = (number, ck, time)
        self._used[vk] = None                            # the newest: last in the order of use
        mine = self._owned.get(number)
        if mine is None:
            self._owned[number] = {vk}
        else:
            mine.add(vk)

    def read(self, label: Label, ck: CaptureKey, pos: Positions, what: str) -> torch.Tensor:
        """The vectors at ``pos`` (bounded), one row each, in ``pos``'s order."""
        number, time = label
        c = self._version(number, ck, time)
        if ck.cols is not None:
            whole = _whole(ck)
            if whole is not None:
                w = self._version(number, whole, time)
                if w is not None:
                    return self._part(label, ck, c, w, pos, what)
        if c is None:
            raise _not_computed(what, _items(pos))
        self._used.move_to_end((number, ck, time))
        return _select(c, pos, what)

    def _part(self, label: Label, ck: CaptureKey, c: Optional[Capture], w: Capture,
              pos: Positions, what: str) -> torch.Tensor:
        """A feature slice at ``pos``: from where it is kept as a part, and
        from the whole vector where that is kept."""
        (number, time), (a, b) = label, ck.cols
        lacking = pos if c is None else _lacks(c, pos)
        if lacking is None:
            self._used.move_to_end((number, ck, time))
            return _select(c, pos, what)
        self._used.move_to_end((number, _whole(ck), time))
        if c is None or lacking.count == pos.count:
            return _select(w, pos, what)[:, a:b]
        self._used.move_to_end((number, ck, time))
        have = c.index()
        items = _items(pos)
        mine = [j for j, x in enumerate(items) if x in have]
        rest = [j for j, x in enumerate(items) if x not in have]
        part = _select(c, Positions.list([items[j] for j in mine]), what)
        out = part.new_empty((len(items), part.shape[1]))
        out[torch.tensor(mine)] = part
        out[torch.tensor(rest)] = _select(w, Positions.list([items[j] for j in rest]), what)[:, a:b].to(part.dtype)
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
        blocks, used = self._blocks, self._used
        for _, ck, was in list(self._owned.get(src, ())):
            want = wanted(ck, was)
            if want is None:
                continue
            time, end = want
            c = blocks[(src, ck)].versions[was]
            t = blocks.get((dst, ck))
            if end is not None:                          # its first tokens
                n = c.positions.numel()
                k = int(torch.searchsorted(c.positions, end))
                if k < n or (t is not None and time in t.versions):
                    if k:
                        self.fill((dst, time), ck, c.positions[:k].clone(), c.rows[:k].clone())
                    continue
            if t is None:
                t = blocks[(dst, ck)] = Table()
            elif time in t.versions:
                continue
            t.versions[time] = Capture(c.positions, c.rows)
            self._hold(c.rows)
            vk = (dst, ck, time)
            used[vk] = None
            self._owned.setdefault(dst, set()).add(vk)

    # -- size --------------------------------------------------------------------------
    def drop(self, number: int) -> None:
        """Drop what is kept under a number."""
        for vk in list(self._owned.get(number, ())):
            self._remove(vk)

    def evict(self) -> None:
        """Drop the least recently used versions until the store is within its
        limit (the most recent one always stays). A version whose vectors
        another index also points at frees nothing by going."""
        while self.nbytes > self.limit and len(self._used) > 1:
            self._remove(next(iter(self._used)))

    def clear(self) -> None:
        """Drop every vector."""
        for vk in list(self._used):
            self._remove(vk)

    def _remove(self, vk: tuple) -> None:
        if vk not in self._used:
            return
        del self._used[vk]
        number, ck, time = vk
        t = self._blocks[(number, ck)]
        self._let_go(t.versions.pop(time).rows)
        if not t.versions:
            del self._blocks[(number, ck)]
        mine = self._owned.get(number)
        if mine is not None:
            mine.discard(vk)
            if not mine:
                del self._owned[number]
