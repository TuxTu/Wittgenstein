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
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from .compile import CaptureKey, StateKey, token_positions
from .core.sites import TORCH_ONLY_MODULES, ModelSpec, canonical
from .ir import Patch, Prompt, Sel, Slice, fmt, resolve_layers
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
    first is 1: the version it made), what it does, and where. ``said``: the
    text its tokens are."""

    number: int
    op: str
    tokens: Sel
    layers: Sel
    module: str
    cols: Cols = None
    prompt: str = ""
    said: str = ""

    def __repr__(self) -> str:
        t = self.tokens
        token = t.start if isinstance(t, Slice) and t.stop == t.start + 1 else fmt(t)        # as p["France"] is
        where = f"{self.prompt}[{token}][{fmt(self.layers)}].{self.module}"
        if self.cols is not None:
            a, b = self.cols
            where += f"[..., {a if b == a + 1 else f'{a}:{b}'}]"
        return f"<edit {self.number}: {self.op} {where}{': ' + self.said if self.said else ''}>"


class Sheet:
    """The table of one prompt: its records, and where each unit is filed."""

    __slots__ = ("prompt", "number", "runs", "_corners", "_filed")

    def __init__(self, prompt: Prompt):
        self.prompt = prompt
        #: the prompt's number in the store: its tables are its own
        self.number = next(_numbers)
        #: (version, generation id) -> the number of what that generation produced
        self.runs: Dict[Tuple[int, str], int] = {}
        self._corners: List[Tuple[int, int]] = []        # of each record, as they are needed
        self._filed: Dict[Tuple[int, int], tuple] = {}   # (version, layer) -> ranges of tokens

    # -- the records ---------------------------------------------------------------------
    @property
    def records(self) -> List[Patch]:
        """Every edit of the prompt, as written, in order."""
        return self.prompt.patches

    def describe(self, numbers: Optional[List[int]] = None, version: Optional[int] = None,
                 said: Callable[[Sel], str] = lambda tokens: "") -> Tuple[Record, ...]:
        """Records as they were written (all of the first ``version``, or those
        numbered). ``said``: the text of tokens."""
        patches = self.prompt.patches
        if numbers is None:
            numbers = range(len(patches) if version is None else version)
        out = []
        for i in numbers:
            r = patches[i].region
            out.append(Record(i + 1, patches[i].op, r.tokens, r.layers, r.module, r.cols, self.prompt.id,
                              said(r.tokens)))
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
    # ``keys``: what one read captures, at each of its layers.

    def _filed(self, prompts: Dict[str, Prompt], p: Prompt, key: StateKey,
               keys: Sequence[CaptureKey]) -> List[Tuple[int, int, Steps]]:
        """What the tokens of a state's layers are filed under: ``[(first of
        keys, the one after the last, steps)]``, consecutive layers that are
        filed alike as one. Without edits that is all of them; an edit parts
        the layers it reaches from the others (the rectangular rule)."""
        sheet, version = sheet_of(p), key[1]
        if version == 0:
            return [(0, len(keys), self._labels(sheet, p, key, keys[0], _UNEDITED))]
        alike: List[list] = []
        for i, ck in enumerate(keys):
            filed = sheet.filed(version, ck.layer, prompts, self.spec)
            if alike and alike[-1][2] == filed:
                alike[-1][1] = i + 1
            else:
                alike.append([i, i + 1, filed])
        return [(a, b, self._labels(sheet, p, key, keys[a], filed)) for a, b, filed in alike]

    @staticmethod
    def _labels(sheet: Sheet, p: Prompt, key: StateKey, ck: CaptureKey, filed: tuple) -> Steps:
        """A layer's versions (``Sheet.filed``) as labels. In a generation the
        tokens of the prompt it started from have the prompt's own index (they
        do not depend on what was produced); the tokens it produced have the
        generation's sequence number. Where the prompt's vectors are not the
        generation's (an attention pattern is as wide as the run; the score of
        the next token may be of one produced; a replay's tokens are a sample),
        every token has the generation's."""
        own = sheet.number
        if key[2] is None:
            return tuple([(t, (own, time)) for t, time in filed])
        gen = sheet.sequence(key[1], key[2])
        shared = (p.extends is None and not ck.grad and ck.module not in TORCH_ONLY_MODULES
                  and (ck.transform is None or not ck.transform.needs_next_token))
        P = len(p.input_ids) if shared else 0
        out: List[Tuple[int, Label]] = []
        now = 0                                          # the time in force at token P
        for t, time in filed:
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

    # -- blank, fill, read -----------------------------------------------------------------
    def blank(self, prompts: Dict[str, Prompt], p: Prompt, key: StateKey, keys: Sequence[CaptureKey],
              need: Positions) -> Dict[CaptureKey, Positions]:
        """The positions of ``need`` (bounded) whose entries are not kept, at each
        of ``keys`` that lacks some."""
        if need.count == 0:
            return {}
        out: Dict[CaptureKey, Positions] = {}
        for a, b, steps in self._filed(prompts, p, key, keys):
            parts = _split(steps, need)
            if len(parts) == 1:
                out.update(self.store.blank(parts[0][0], keys[a:b], need))
                continue
            items: Dict[CaptureKey, List[int]] = {}
            for label, sub, _ in parts:
                for ck, lacking in self.store.blank(label, keys[a:b], sub).items():
                    items.setdefault(ck, []).extend(_items(lacking))
            same: Dict[tuple, Positions] = {}            # layers that lack the same are read together
            for ck, lacking in items.items():
                k = tuple(sorted(lacking))
                if k not in same:
                    same[k] = _positions(list(k))
                out[ck] = same[k]
        return out

    def fill(self, prompts: Dict[str, Prompt], p: Prompt, key: StateKey, keys: Sequence[CaptureKey],
             positions: torch.Tensor, rows: torch.Tensor) -> None:
        """Keep the entries a run returned: (layers, tokens, width) ``rows``, at
        ascending ``positions``."""
        n = positions.numel()
        if n == 0:
            return
        tokens = Positions.range(int(positions[0]), int(positions[-1]) + 1)
        for a, b, steps in self._filed(prompts, p, key, keys):
            parts = _split(steps, tokens)
            cuts = [0] if len(parts) == 1 else torch.searchsorted(
                positions, torch.tensor([sub.start for _, sub, _ in parts])).tolist()
            for (label, _, _), c, d in zip(parts, cuts, [*cuts[1:], n]):
                if b - a == len(keys) and d - c == n:
                    self.store.fill(label, keys, positions, rows)
                else:                                    # its own memory: it is dropped on its own
                    self.store.fill(label, keys[a:b], positions[c:d].clone(), rows[a:b, c:d].clone())

    def read(self, prompts: Dict[str, Prompt], p: Prompt, key: StateKey, keys: Sequence[CaptureKey],
             pos: Positions, what) -> torch.Tensor:
        """The entries at ``pos`` (bounded), in ``pos``'s order: (layers, tokens,
        width); to look at, not to change (``Store.read``). ``what``: what they
        are called in an error."""
        if pos.count == 0:
            return _empty(self.spec, keys[0], None).rows.expand(len(keys), 0, -1)
        got = [(a, b, sub.count, places, self.store.read(label, keys[a:b], sub, what))
               for a, b, steps in self._filed(prompts, p, key, keys) for label, sub, places in _split(steps, pos)]
        if len(got) == 1:
            return got[0][4]
        dtype = functools.reduce(torch.promote_types, [rows.dtype for *_, rows in got])
        out = torch.empty((len(keys), pos.count, got[0][4].shape[2]), dtype=dtype, device=got[0][4].device)
        layer = done = 0
        for a, b, n, places, rows in got:
            if a != layer:
                layer, done = a, 0
            if places is None:                           # a range: its parts are in order
                out[a:b, done:done + n] = rows
                done += n
            else:
                out[a:b, torch.tensor(places)] = rows.to(dtype)
        return out


def _split(steps: Steps, pos: Positions) -> List[Tuple[Label, Positions, Optional[List[int]]]]:
    """``pos`` (bounded, not empty) by what its tokens are filed under: ``[(label,
    positions, their places in pos)]``, the places None for a range, whose parts
    are ranges in order. As a rule it is one: no edit reaches the layer, or the
    tokens are all between two edits' first tokens."""
    lo, hi = pos.first, pos.last
    i = len(steps) - 1
    while steps[i][0] > lo:                              # the step ``lo`` is in (they are few)
        i -= 1
    if i + 1 == len(steps) or steps[i + 1][0] > hi:
        return [(steps[i][1], pos, None)]
    if not pos.is_explicit:
        ends = [t for t, _ in steps[i + 1:]] + [FAR]
        return [(label, Positions.range(max(lo, t), min(hi + 1, end)), None)
                for (t, label), end in zip(steps[i:], ends) if t <= hi]
    starts = [t for t, _ in steps]
    buckets: Dict[int, Tuple[List[int], List[int]]] = {}
    for j, t in enumerate(pos.items.tolist()):
        items, places = buckets.setdefault(bisect_right(starts, t) - 1, ([], []))
        items.append(t)
        places.append(j)
    return [(steps[i][1], Positions.list(items), places) for i, (items, places) in sorted(buckets.items())]
