"""
The sheet: a prompt's hidden states as one table, token x layer x module.

The table is complete as a table of addresses, and holds no numbers. A *unit*
is one token at one layer and one module; a reference is a selection of units,
as of a number of edits; the numbers that are kept are kept in the store
(``witt.store``). There is one sheet for a prompt, whatever is done to it: an
edit is recorded on it, and makes no other sheet
(docs/frontend-design-record.md §5a).

    sheet.records                      every edit, as written, in order
    sheet.trace(...)                   the edits that wrote a unit, in order
    sheet.corner(i, ...)               the corner of an edit: all that is recorded of its reach
    sheet.filed(version, layer, ...)   which edit's version each token of a layer has
    Filing                             from a unit to its index in the store

**Records.** An edit is recorded once, for its whole region (tokens x layers x
module, perhaps a feature slice): an edit of 2,000 tokens is one record
(``ir.Patch``, in ``Prompt.patches``). Records are never rewritten, merged or
removed; a state is the prompt after its first k records (its *version* k).

**The trace of a unit** is the records whose region contains it, in the order
written; a later one wins on the units it covers. It is looked up from the
records, not stored a unit. What a run does with a trace (``witt.resolve``) is
worked out for one state at a time, from that state's records alone.

**Time.** The edits of a prompt are in the order they were written, and that
order is all the version there is: the first edit is time 1, the next time 2;
time 0 is the prompt no edit has reached. Edits are only ever added at the
end, so a time names one edit of its prompt for good.

**The rectangular rule.** An edit at token T, layer L can change only the units
at tokens >= T and layers >= L: a rectangle of the token x layer grid with the
edit at its corner. So one line is recorded for an edit, its corner and its
time (``corner``), and nothing at the units it reaches. The last edit that
*reaches* a unit names the version of that unit: a vector kept for that time
is the unit's value for every state of the prompt whose last reaching edit it
is. A unit can have several vectors kept, one a time; each is valid for its
own time, always. At one layer the answer changes only at the first token of
an edit, so ``filed`` gives it as a few consecutive ranges of tokens, at most
one more than the edits.

**The index into the store** (``Filing``). The store is a container: it is
given an index and knows nothing else. The index of a unit is worked out here:
the prompt's own number (every prompt has its tables to itself), and the time
of the last edit that reaches the unit. A generation is an instance of its
own: the tokens it produced have a number of their own, and the ids it
produced are kept here, not in the store. At the tokens of the prompt it
started from it has the prompt's own index: those vectors are the same ones.

**A clone** starts with a copy of its parent's index, pointing at the same
vectors, as far as it can ask for them (``Filing.copy``): at each layer, the
versions of the state it was made from. An older version belongs to a state
only a reference made on the parent can name, and stays the parent's alone.
From then on each adds to its own, and nothing one does changes what the other
has.
"""
from __future__ import annotations

import functools
import itertools
from bisect import bisect_right
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from .compile import CaptureKey, StateKey, token_positions
from .core.sites import TORCH_ONLY_MODULES, ModelSpec, canonical
from .ir import Patch, Prompt, Sel, fmt, resolve_layers
from .store import Label, Store, _empty, _items, _positions
from .wire import FAR, Positions

#: An unedited prompt: every unit has the version of time 0.
_UNEDITED = ((0, 0),)
Cols = Optional[Tuple[int, int]]

#: The numbers the store knows prompts and generations by: one each, never reused.
_numbers = itertools.count(1)


@dataclass(frozen=True)
class Record:
    """One edit as it was written: which of its prompt's edits it is (the
    first is 1: the version it made), what it does, and where."""

    number: int
    op: str
    tokens: Sel
    layers: Sel
    module: str
    cols: Cols = None
    prompt: str = ""

    def __repr__(self) -> str:
        where = f"{self.prompt}[{fmt(self.tokens)}][{fmt(self.layers)}].{self.module}"
        if self.cols is not None:
            where += f"[..., {self.cols[0]}:{self.cols[1]}]"
        return f"<edit {self.number}: {self.op} {where}>"


class Sheet:
    """The table of one prompt: its records, and where each unit is filed."""

    __slots__ = ("prompt", "number", "unedited", "runs", "_corners", "_filed")

    def __init__(self, prompt: Prompt):
        self.prompt = prompt
        #: the prompt's number in the store: its tables are its own
        self.number = next(_numbers)
        #: the index of a unit no edit reaches: time 0
        self.unedited = (self.number, 0)
        #: (version, generation id) -> the number of what that generation produced
        self.runs: Dict[Tuple[int, str], int] = {}
        self._corners: List[Tuple[int, int]] = []        # of each record, as they are needed
        self._filed: Dict[Tuple[int, int], tuple] = {}   # (version, layer) -> ranges of tokens

    # -- the records ---------------------------------------------------------------------
    @property
    def records(self) -> List[Patch]:
        """Every edit of the prompt, as written, in order."""
        return self.prompt.patches

    def describe(self, numbers: Optional[List[int]] = None, version: Optional[int] = None) -> Tuple[Record, ...]:
        """Records as they were written (all of the first ``version``, or those numbered)."""
        patches = self.prompt.patches
        if numbers is None:
            numbers = range(len(patches) if version is None else version)
        out = []
        for i in numbers:
            r = patches[i].region
            out.append(Record(i + 1, patches[i].op, r.tokens, r.layers, r.module, r.cols, self.prompt.id))
        return tuple(out)

    def _owner_len(self, prompts: Dict[str, Prompt], patch: Patch) -> int:
        """The length a record's token selection is written against (a replay
        keeps its prompt's records)."""
        return len(prompts.get(patch.region.prompt, self.prompt))

    def sequence(self, version: int, run: str) -> int:
        """The number of what a generation produced: its own, whichever prompt
        it started from and whatever another generation of that prompt produced."""
        number = self.runs.get((version, run))
        if number is None:
            number = self.runs[(version, run)] = next(_numbers)
        return number

    # -- the trace of a unit --------------------------------------------------------------
    def trace(self, version: int, tokens: Positions, layer: int, module: str,
              prompts: Dict[str, Prompt], spec: ModelSpec, cols: Cols = None) -> List[int]:
        """Which of the first ``version`` records wrote one of the units
        (``tokens``, ``layer``, ``module``), in the order written: the indices
        of those whose region contains one. ``layer`` and ``module`` name the
        tensor (``resid_pre[l]`` is ``resid_post[l-1]``)."""
        site, mine = canonical(layer, module), tokens.spans()
        out = []
        for i, patch in enumerate(self.prompt.patches[:version]):
            r = patch.region
            if cols is not None and r.cols is not None and (r.cols[1] <= cols[0] or cols[1] <= r.cols[0]):
                continue
            if not any(canonical(l, r.module) == site for l in resolve_layers(r.layers, spec.n_layers)):
                continue
            theirs = token_positions(r.tokens, self._owner_len(prompts, patch)).spans()
            if _overlap(mine, theirs):
                out.append(i)
        return out

    # -- the rectangular rule ---------------------------------------------------------------
    def corner(self, i: int, prompts: Dict[str, Prompt], spec: ModelSpec) -> Tuple[int, int]:
        """The corner of record i's rectangle: its first token and its lowest
        layer (of the tensor it edits). An edit of nothing has none."""
        corners = self._corners
        while len(corners) <= i:                         # records are only ever appended
            patch = self.prompt.patches[len(corners)]
            region = patch.region
            pos = token_positions(region.tokens, self._owner_len(prompts, patch))
            layers = resolve_layers(region.layers, spec.n_layers)
            if pos.count == 0 or not layers:
                corners.append((FAR, FAR))
            else:
                corners.append((pos.first, min(canonical(l, region.module)[0] for l in layers)))
        return corners[i]

    def filed(self, version: int, layer: int, prompts: Dict[str, Prompt],
              spec: ModelSpec) -> Tuple[Tuple[int, int], ...]:
        """``((first token, time), ...)``, ascending: from that token up to the
        next entry's, the last of the first ``version`` records to reach
        (token, ``layer``) is the edit of that time (0: no edit reaches it)."""
        if version == 0:
            return _UNEDITED
        steps = self._filed.get((version, layer))
        if steps is None:
            out, cover = [], FAR
            for i in range(version - 1, -1, -1):         # the newest record first
                t, l = self.corner(i, prompts, spec)
                if l <= layer and t < cover:
                    out.append((t, i + 1))
                    cover = t
                    if t == 0:
                        break
            if cover > 0:
                out.append((0, 0))
            out.reverse()
            if len(self._filed) >= 4096:                 # a memo: a long history is worked out again
                self._filed.clear()
            steps = self._filed[(version, layer)] = tuple(out)
        return steps


def _overlap(a, b) -> bool:
    """Whether two ascending lists of half-open intervals share a position."""
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i][1] <= b[j][0]:
            i += 1
        elif b[j][1] <= a[i][0]:
            j += 1
        else:
            return True
    return False


def sheet_of(p: Prompt) -> Sheet:
    """A prompt's sheet (made the first time it is asked for)."""
    sheet = p.sheet
    if sheet is None:
        sheet = p.sheet = Sheet(p)
    return sheet


# ---------------------------------------------------------------------------
# From a unit to its index in the store
# ---------------------------------------------------------------------------

@dataclass
class Sample:
    """What a generation produced: sampled once, then fixed."""

    output_ids: List[int]
    fed: Optional[torch.Tensor] = None           # a latent generation's fed inputs


Steps = Tuple[Tuple[int, Label], ...]            # ((first token, label), ...), ascending


class Filing:
    """Where the units of a state are in the store: it works the index out
    (the rectangular rule; which tokens are a generation's own) and hands the
    store that index. It also keeps what a generation produced, gives a clone
    its parent's index, and tells the store when a prompt is gone."""

    def __init__(self, store: Store, spec: ModelSpec):
        self.store, self.spec = store, spec
        self._prompts: Dict[str, Prompt] = {}            # prompt id -> the prompt, while it lives
        self._samples: Dict[int, Dict[tuple, Sample]] = {}   # prompt object -> (version, run) -> sample

    # -- prompts ---------------------------------------------------------------------
    def adopt(self, pid: str, p: Prompt) -> None:
        """Track a prompt, from its making and at every call."""
        if self._prompts.get(pid) is not p:
            if pid in self._prompts:
                self.forget(pid)
            self._prompts[pid] = p

    def forget(self, pid: str) -> None:
        """A prompt no longer exists: drop what was kept for it, and what its
        generations produced."""
        p = self._prompts.pop(pid, None)
        if p is None:
            return
        self._samples.pop(id(p), None)
        sheet = p.sheet
        if sheet is not None:
            for number in sheet.runs.values():
                self.store.drop(number)
            self.store.drop(sheet.number)

    def copy(self, src: Prompt, dst: Prompt, shared: Optional[int] = None,
             times: Optional[Dict[int, int]] = None, run: Optional[Tuple[int, Optional[str]]] = None) -> None:
        """A clone starts with its parent's index, as far as it can read it:
        at each layer the versions of the state it was made from, pointing at
        the same vectors. Its own references start at that state, and a later
        edit of its own only takes units away from these versions, so it can
        never ask for an older one. Nothing is computed or copied; from here on
        each adds to its own index, and a vector goes when the last index
        pointing at it does.

        A prompt that only begins as its parent does (``shared``: its first
        tokens, that many) gets the index of those tokens; its edits may be
        counted differently (``times``: the parent's to its own). If it goes on
        with what a generation of its parent produced (``run``: that
        generation's version and name), that generation's index is one it
        starts with too. Not what depends on the tokens after them: an
        attention pattern is as wide as the run, the score of a next token
        needs that token, and see ``ModelSpec.rope_by_length``."""
        sheet, now = src.sheet, len(dst.patches)
        if sheet is None or (shared is not None and self.spec.rope_by_length):
            return
        mine = sheet_of(dst)
        states = sheet if shared is None else mine       # a clone's edits are its parent's
        readable: Dict[int, set] = {}                    # layer -> the times of its state

        def wanted(ck: CaptureKey, time: int) -> Optional[Tuple[int, Optional[int]]]:
            end = shared
            if shared is not None:
                if ck.module in TORCH_ONLY_MODULES:
                    return None
                if ck.transform is not None and ck.transform.needs_next_token:
                    end -= 1
                time = times.get(time)
            if ck.layer not in readable:
                readable[ck.layer] = {t for _, t in states.filed(now, ck.layer, self._prompts, self.spec)}
            return (time, end) if time in readable[ck.layer] else None

        self.store.copy(sheet.number, mine.number, wanted)
        produced = None if run is None else sheet.runs.get(run)
        if produced is not None:
            self.store.copy(produced, mine.number, wanted)

    # -- what a generation produced ------------------------------------------------------
    def sample(self, p: Prompt, key: StateKey) -> Optional[Sample]:
        return self._samples.get(id(p), {}).get((key[1], key[2]))

    def keep_sample(self, p: Prompt, key: StateKey, output_ids: List[int],
                    fed: Optional[torch.Tensor] = None) -> None:
        """A generation's sample, kept while its prompt lives: every later use
        refers to the same one."""
        kept = self._samples.setdefault(id(p), {})
        s = kept.get((key[1], key[2]))
        if s is None:
            s = kept[(key[1], key[2])] = Sample(output_ids)
        if fed is not None and s.fed is None:
            s.fed = fed

    # -- the index of a unit -------------------------------------------------------------
    def _steps(self, prompts: Dict[str, Prompt], p: Prompt, key: StateKey, ck: CaptureKey) -> Steps:
        """What each token of a generation's layer is filed under, as
        ascending steps. The tokens of the prompt it started from have the
        prompt's own index (they do not depend on what was produced); the
        tokens it produced have the generation's sequence number. Where the
        prompt's vectors are not the generation's (an attention pattern is as
        wide as the run; a reduction may score the tokens produced; a replay's
        tokens are a sample), every token has the generation's."""
        sheet = sheet_of(p)
        own, gen = sheet.number, sheet.sequence(key[1], key[2])
        shared = (p.extends is None and ck.transform is None and not ck.grad
                  and ck.module not in TORCH_ONLY_MODULES)
        P = len(p.input_ids) if shared else 0
        out: List[Tuple[int, Label]] = []
        now = 0                                          # the time in force at token P
        for t, time in sheet.filed(key[1], ck.layer, prompts, self.spec):
            if t < P:
                out.append((t, (own, time)))
                now = time
            else:
                if t > P and (not out or out[-1][0] < P):
                    out.append((P, (gen, now)))
                out.append((t, (gen, time)))
        if not out or out[-1][0] < P:
            out.append((P, (gen, now)))
        return tuple(out)

    def label(self, prompts: Dict[str, Prompt], p: Prompt, key: StateKey, ck: CaptureKey,
              lo: int, hi: int) -> Optional[Label]:
        """The index of the tokens ``lo`` to ``hi`` of a state's layer, when
        they have one: no edit reaching the layer, or the tokens all between
        two edits' first tokens. That is the usual case (a sweep reads
        one token of each variant), answered without splitting anything. None
        when they are filed under several (``parts``)."""
        if key[2] is not None:
            steps = self._steps(prompts, p, key, ck)
            i = bisect_right([t for t, _ in steps], lo) - 1
            return steps[i][1] if i + 1 == len(steps) or steps[i + 1][0] > hi else None
        sheet = p.sheet
        if sheet is None:
            sheet = sheet_of(p)
        if key[1] == 0:
            return sheet.unedited
        steps = sheet.filed(key[1], ck.layer, prompts, self.spec)   # the rectangular rule
        i, last = 0, len(steps) - 1
        while i < last and steps[i + 1][0] <= lo:        # the step ``lo`` is in (they are few)
            i += 1
        if i < last and steps[i + 1][0] <= hi:
            return None                                  # ... and ``hi`` is in a later one
        time = steps[i][1]
        return (sheet.number, time) if time else sheet.unedited

    def parts(self, prompts: Dict[str, Prompt], p: Prompt, key: StateKey, ck: CaptureKey,
              pos: Positions) -> List[tuple]:
        """``pos`` (bounded) of a state's layer whose tokens are filed under
        several labels, by where: ``[(label, positions, their places in pos or
        None)]``. A range splits into ranges, in order; a list into lists."""
        if key[2] is not None:
            steps = self._steps(prompts, p, key, ck)
        else:
            sheet = sheet_of(p)
            own = sheet.number
            steps = tuple((t, (own, time))
                          for t, time in sheet.filed(key[1], ck.layer, prompts, self.spec))
        out = []
        if not pos.is_explicit:
            a, b = pos.start, pos.stop
            for i, (t0, label) in enumerate(steps):
                t1 = steps[i + 1][0] if i + 1 < len(steps) else FAR
                lo, hi = max(a, t0), min(b, t1)
                if lo < hi:
                    out.append((label, Positions.range(lo, hi), None))
            return out
        starts = [t for t, _ in steps]
        buckets: Dict[int, Tuple[List[int], List[int]]] = {}
        for j, t in enumerate(pos.items.tolist()):
            items, places = buckets.setdefault(bisect_right(starts, t) - 1, ([], []))
            items.append(t)
            places.append(j)
        if len(buckets) == 1:
            (i, _), = buckets.items()
            return [(steps[i][1], pos, None)]
        for i in sorted(buckets):
            items, places = buckets[i]
            out.append((steps[i][1], Positions.list(items), places))
        return out

    # -- blank, fill, read -----------------------------------------------------------------
    def blank(self, prompts: Dict[str, Prompt], p: Prompt, key: StateKey, ck: CaptureKey,
              need: Positions) -> Optional[Positions]:
        """The positions of ``need`` (bounded) whose entries are not kept; None
        when all are."""
        if need.items is None:                           # a range (a list is never empty)
            lo, hi = need.start, need.stop - 1
            if hi < lo:
                return None
        else:
            lo, hi = need.first, need.last
        label = self.label(prompts, p, key, ck, lo, hi)
        if label is not None:
            return self.store.blank(label, ck, need)
        items: List[int] = []
        for label, sub, _ in self.parts(prompts, p, key, ck, need):
            lacking = self.store.blank(label, ck, sub)
            if lacking is not None:
                items.extend(_items(lacking))
        return _positions(sorted(items))

    def fill(self, prompts: Dict[str, Prompt], p: Prompt, key: StateKey, ck: CaptureKey,
             positions: torch.Tensor, rows: torch.Tensor) -> None:
        """Keep the entries a run returned: ``rows`` at ascending ``positions``."""
        n = positions.numel()
        if n == 0:
            return
        lo, hi = (int(positions[0]), int(positions[-1])) if key[2] is not None or key[1] else (0, 0)
        label = self.label(prompts, p, key, ck, lo, hi)
        if label is not None:
            self.store.fill(label, ck, positions, rows)
            return
        parts = self.parts(prompts, p, key, ck, Positions.range(lo, hi + 1))
        cuts = torch.searchsorted(positions, torch.tensor([sub.start for _, sub, _ in parts])).tolist()
        for (label, _, _), a, b in zip(parts, cuts, [*cuts[1:], n]):
            if a < b:                                    # its own memory: it is dropped on its own
                self.store.fill(label, ck, positions[a:b].clone(), rows[a:b].clone())

    def read(self, prompts: Dict[str, Prompt], p: Prompt, key: StateKey, ck: CaptureKey,
             pos: Positions, what: str) -> torch.Tensor:
        """The entries at ``pos`` (bounded), one row each, in ``pos``'s order."""
        if pos.count == 0:
            return _empty(self.spec, ck, None).rows
        label = self.label(prompts, p, key, ck, pos.first, pos.last)
        if label is not None:
            return self.store.read(label, ck, pos, what)
        parts = self.parts(prompts, p, key, ck, pos)
        got = [self.store.read(label, ck, sub, what) for label, sub, _ in parts]
        dtype = functools.reduce(torch.promote_types, [g.dtype for g in got])
        if parts[0][2] is None:                          # a range: its parts are in order
            return torch.cat([g.to(dtype) for g in got])
        out = got[0].new_empty((pos.count, *got[0].shape[1:]), dtype=dtype)
        for (_, _, places), g in zip(parts, got):
            out[torch.tensor(places)] = g.to(dtype)
        return out
