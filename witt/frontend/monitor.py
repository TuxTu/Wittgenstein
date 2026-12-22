"""
Monitors: a generation's hidden states, reported while it runs.

    g = p.generate(200)
    mon = witt.monitor(g, when=" Paris",                       # which events to report
                       score=g[:][20].resid_post.project(u),   # values, one row per position
                       top=g[:][-1].logits.topk(5))
    for ev in mon:                    # as the engine computes them
        print(ev.step, ev.piece, ev["score"], ev.previous and ev.previous["top"])
    mon.values["score"]               # afterwards: the whole value, as witt.compute gives it

Values are reads of the monitored generation (``g[...]``, a group's
``gg[:][...]``) and row-wise expressions of them. Their rows leave the engine
as each forward computes them (live reads, ``witt.wire``). An event is one
generated position: the token fed in there (the one generated at the step
before) and every value at that position, evaluated as if the token axis held
that one position (so ``ev["score"]`` is ``score[i]``). With no value, the
events are the tokens alone: ``witt.monitor(g).run(lambda ev: print(ev.piece))``.

A value may also be a function of the generation. For a group it is called with
each member's, so it can be any expression, and ``mon.values`` has a list, one
value per member:

    witt.monitor(gg, size=lambda g: g[:][20].resid_post.norm(dim=-1))

That is how to watch a generation that may stop early (``p.generate(n,
stop=True)``): it has a length only once it has run, so naming one of its
positions runs it. The function is called before, with a generation that goes on
to wherever this one will end: it takes positions to the end (``g[:]``,
``g[5:]``), of any module but ``attn_pattern``, whose width is the number of
tokens there will be.

``when`` picks the events reported:

    None             every position
    int, [ints]      the token at the position is one of these ids
    str, [strs]      the generated text, up to this token, completes an occurrence of one
    callable(ev)     any test, e.g. ``lambda ev: float(ev["score"]) > 3``
    a list           any of its items (ids, strings and tests mixed)

``ev.previous`` is the event one position back (None at the first), reported or not: the state
that predicted this token.

The generation runs on the model's engine as usual: one plan, and the values
are kept like any computed value. Iterating runs it in a background thread and
yields events as they arrive; ``run(callback)`` runs it in the calling thread
and calls back from the thread that receives the rows (a callback must not
compute: the model is busy). Leaving a loop early does not stop the
generation. A generation sampled before is replayed as a prefill of its own
tokens, so its events then arrive together.
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import torch

from .. import ir
from ..compile import capture_key, capture_name, state_key, token_positions
from ..execute import LiveReads, evaluate_value
from ..wire import TOKENS
from .model import DELIVERING, _delivered, _leaves, _rebuild
from .ref import ActivationRef
from .roots import Generation

_DONE = object()
#: The value of a monitor that was given none: something to read at every token.
_PULSE = ""


class _Ahead(Generation):
    """A generation that may stop early, before it has run, as a monitor's
    values name it: its positions go on to wherever it will end. The shapes
    worked out from it are those of its longest; what is computed has the
    length it came to."""

    def __init__(self, g: Generation):
        self.__dict__.update(g.__dict__)
        self._count = g.max_new_tokens

    def _token_selector(self, key) -> ir.Sel:
        s = ir.sel(key)
        if not isinstance(s, ir.Slice) or s.stop is not None or s.start < 0:
            raise ValueError("where this generation ends is not known before it has run: watch it "
                             "to its end, g[:] or g[5:]")
        return ir.Slice(len(self.prompt) + min(s.start, len(self)), None)

    def _token_count(self, s: ir.Sel):
        return len(self.prompt) + len(self) - s.start

    def _check_module(self, module: str, layers: ir.Sel) -> str:
        module = super()._check_module(module, layers)
        if module == "attn_pattern":
            raise ValueError("how many keys an attention pattern has is not known before this "
                             "generation has run: read it afterwards, g[:][layer].attn_pattern, or "
                             "watch a generation of a fixed length (without stop)")
        return module


class Event:
    """One generated position of a monitored generation."""

    __slots__ = ("member", "position", "step", "token", "values", "time", "previous",
                 "_tokens", "_tokenizer")

    def __init__(self, member, position, step, token, values, t, previous, tokens, tokenizer):
        self.member, self.position, self.step, self.token = member, position, step, token
        self.values: Dict[str, Any] = values
        self.time: float = t                   # seconds since the run started
        self.previous: Optional[Event] = previous
        self._tokens, self._tokenizer = tokens, tokenizer

    def __getitem__(self, name: str):
        return self.values[name]

    @property
    def token_ids(self) -> List[int]:
        """The tokens generated up to and including this one."""
        return self._tokens[:self.step + 1]

    @property
    def piece(self) -> str:
        """This token as text."""
        return self._tokenizer.decode([self.token])

    def _alone(self) -> "Event":
        """This event without its own ``previous``: a chain would keep every event."""
        return Event(self.member, self.position, self.step, self.token, self.values, self.time,
                     None, self._tokens, self._tokenizer)

    def __repr__(self) -> str:
        who = f"member {self.member}, " if self.member else ""
        return (f"Event({who}step {self.step}, token {self.token} {self.piece!r}, "
                f"{sorted(self.values)}, t={self.time * 1e3:.1f} ms)")


class _Absent(Exception):
    """A value has no row at this position (its token selection skips it)."""


class _Read:
    """Where a read's rows arrive: its capture name at each layer, and its positions."""

    def __init__(self, rd: ir.Read, prompt_len: int, n_layers: int):
        self.names = [capture_name(capture_key(rd, l))
                      for l in ir.resolve_layers(rd.region.layers, n_layers)]
        self.scalar_layers = rd.region.layers.is_scalar
        self.positions = token_positions(rd.region.tokens, prompt_len)
        p = self.positions
        self._items = set(p.items.tolist()) if p.is_explicit else None

    def covers(self, pos: int) -> bool:
        p = self.positions
        if self._items is not None:
            return pos in self._items
        return p.start <= pos and (p.stop is None or pos < p.stop)

    def row(self, pos: int, index: Dict[str, Dict[int, torch.Tensor]]) -> torch.Tensor:
        if not self.covers(pos):
            raise _Absent
        try:
            parts = [index[n][pos] for n in self.names]
        except KeyError:
            raise _Absent from None
        x = parts[0] if self.scalar_layers else torch.stack(parts)
        return x.unsqueeze(0)                  # the token axis, one position long


class _Member:
    """One monitored generation: its values (IR), where their rows arrive, and
    what has been seen of it."""

    def __init__(self, index: int, gen: Generation, values: Dict[str, Any]):
        self.index, self.gen = index, gen
        self.key = (gen.run.prompt, gen.run.version, gen.run.id)
        self.prompt_len = len(gen.prompt)
        spec = gen._model.spec
        self.values = values
        self.reads: Dict[ir.Read, _Read] = {}
        for name, v in values.items():
            for rd in _reads(v):
                if state_key(rd) != self.key:
                    raise ValueError(f"{name}: a monitor's values are reads of the generation it "
                                     "monitors (g[...], or gg[:][...] for a group)")
                if rd.region.tokens.is_scalar:
                    raise ValueError(f"{name}: select a range of positions (g[:], g[5:]), "
                                     "not one, so every position has a row")
                if rd.grad:
                    raise ValueError(f"{name}: live values carry no gradient")
                self.reads[rd] = _Read(rd, self.prompt_len, spec.n_layers)
        if not self.reads:
            raise ValueError("a monitor needs a value read from the generation")
        self.captures = {n for r in self.reads.values() for n in r.names}
        self.tokens: List[int] = []
        self.seen: set = set()                    # steps reported: each once per run
        self.last: Optional[Event] = None


class Monitor:
    """``witt.monitor(generation, when=..., **values)``: see the module docstring."""

    def __init__(self, target, *, when=None, **values):
        gens = [target] if isinstance(target, Generation) else list(getattr(target, "generations", ()))
        if not gens or not all(isinstance(g, Generation) for g in gens):
            raise TypeError("monitor a generation (p.generate(n)) or a group's (g.generate(n))")
        self._model = gens[0]._model
        self._tokenizer = self._model.tokenizer
        self._ahead = any(g._count is None for g in gens)      # some may stop: their length is not known
        asked = [_Ahead(g) if g._count is None else g for g in gens]
        values = values or {_PULSE: lambda g: g[:][0].resid_post.norm(dim=-1)}
        #: every value as it is given back, and (parts) each member's own
        self._shape: Dict[str, Any] = {}
        parts: Dict[str, list] = {}
        for name, v in values.items():
            if callable(v) and not isinstance(v, ActivationRef):
                parts[name] = [_part(v(g), 0, 1) for g in asked]
                self._shape[name] = parts[name][0] if isinstance(target, Generation) else parts[name]
            else:
                parts[name] = [_part(v, i, len(gens)) for i in range(len(gens))]
                self._shape[name] = v
        self._members = [_Member(i, g, {name: _lower(p[i]) for name, p in parts.items()})
                         for i, g in enumerate(gens)]
        self._by_key = {m.key: m for m in self._members}
        if len(self._by_key) != len(self._members):
            raise ValueError("a generation is monitored once per monitor")
        self._when = _trigger(when, self._tokenizer)
        self._sink: Optional[Callable[[Event], None]] = None
        self._t0 = 0.0
        #: the reported events, in arrival order
        self.events: List[Event] = []
        #: after the run: every value whole, as witt.compute gives it
        self.values: Optional[Dict[str, Any]] = None
        #: seconds from the start to the end of the run
        self.elapsed: Optional[float] = None

    # -- running ---------------------------------------------------------------------
    def __iter__(self):
        """Run in a background thread; yield each reported event as it arrives."""
        q: "queue.Queue" = queue.Queue()
        failed: List[BaseException] = []
        self._sink = q.put

        def work():
            try:
                self._execute()
            except BaseException as e:  # noqa: BLE001 — re-raised in the consumer
                failed.append(e)
            finally:
                q.put(_DONE)

        worker = threading.Thread(target=work, name="witt-monitor", daemon=True)
        worker.start()
        while True:
            ev = q.get()
            if ev is _DONE:
                break
            yield ev
        worker.join()
        if failed:
            raise failed[0]

    def run(self, callback: Optional[Callable[[Event], None]] = None) -> List[Event]:
        """Run in this thread, calling ``callback(event)`` for each reported event
        as it arrives; returns them all."""
        self._sink = callback
        self._execute()
        return self.events

    def _execute(self) -> None:
        m, flat = self._model, _leaves(self._shape)
        live = LiveReads({mb.key: mb.captures for mb in self._members}, self._deliver)
        self._t0 = time.perf_counter()
        out = m._evaluate([t._node for t in flat], [mb.gen.run for mb in self._members], live=live)
        self.elapsed = time.perf_counter() - self._t0
        whole = [t._value if t._value is not None else
                 _delivered(value, t, shape=False) if self._ahead else t._take(_delivered(value, t))
                 for t, value in zip(flat, out.values)]  # a computed value keeps it
        self.values = {} if _PULSE in self._shape else _rebuild(self._shape, iter(whole))

    # -- rows to events ----------------------------------------------------------------
    def _deliver(self, key, rows) -> None:
        """One forward's rows of one generation (the backend's thread)."""
        mb = self._by_key.get(key)
        if mb is None:
            return
        now = time.perf_counter() - self._t0
        toks = rows.pop(TOKENS, None)
        tokmap = {} if toks is None else dict(zip(toks[0].tolist(), toks[1].reshape(-1).tolist()))
        for pos, tok in sorted(tokmap.items()):  # every generated token, with values or not
            step = pos - mb.prompt_len
            if step >= 0 and step < len(mb.tokens):
                mb.tokens[step] = tok
            elif step >= 0:
                mb.tokens.extend([-1] * (step - len(mb.tokens)) + [tok])
        index = {name: dict(zip(pos.tolist(), data.unbind(0))) for name, (pos, data) in rows.items()}
        positions = sorted(set().union(*(d.keys() for d in index.values())))
        for pos in positions:
            step = pos - mb.prompt_len
            token = int(tokmap.get(pos, -1))
            if step < 0 or step >= mb.gen.max_new_tokens - 1 or token in mb.gen.run.stop:
                continue                          # the prompt's, or fed in after the generation's end
            if step < len(mb.tokens):
                mb.tokens[step] = token
                if step in mb.seen:               # computed again (the engine retracted it)
                    continue
            else:
                mb.tokens.extend([-1] * (step - len(mb.tokens)) + [token])
            mb.seen.add(step)
            memo: Dict[Any, torch.Tensor] = {}
            values = {}
            for name, v in mb.values.items():
                if name == _PULSE:
                    continue
                try:
                    values[name] = _value(v, lambda rd: mb.reads[rd].row(pos, index), memo)
                except _Absent:
                    pass
            ev = Event(mb.index, pos, step, token, values, now, mb.last, mb.tokens, self._tokenizer)
            mb.last = ev._alone()
            if self._when(ev):
                self.events.append(ev)
                if self._sink is not None:
                    DELIVERING.active = True
                    try:
                        self._sink(ev)
                    finally:
                        DELIVERING.active = False

    def __repr__(self) -> str:
        return (f"Monitor({len(self._members)} generation(s), {sorted(n for n in self._shape if n)}, "
                f"{len(self.events)} events)")


def monitor(target, *, when=None, **values) -> Monitor:
    """Watch a generation's hidden states while it runs: see ``witt.frontend.monitor``."""
    return Monitor(target, when=when, **values)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _part(v, i: int, n: int):
    """Member i's share of a value: a group's values are stacked over members."""
    if isinstance(v, tuple):
        return tuple(_part(x, i, n) for x in v)
    if type(v) is not ActivationRef:
        raise TypeError(f"monitor activations of the generation (g[:][layer].module) and values "
                        f"computed from them, not {type(v).__name__}")
    if v._group is not None:
        if len(v._group) != n:
            raise ValueError(f"a value stacked over {len(v._group)} members, monitoring {n}")
        return v._group[i]
    if n != 1:
        raise ValueError("a group's monitor values are activations of all its members, gg[:][...], "
                         "or functions of a member: lambda g: g[:][layer].module.norm(dim=-1)")
    return v


def _lower(v):
    return tuple(x._node for x in v) if isinstance(v, tuple) else v._node


def _reads(v):
    if isinstance(v, tuple):
        for x in v:
            yield from _reads(x)
    elif isinstance(v, ir.Read):
        yield v
    elif isinstance(v, ir.Apply):
        for a in (*v.args, *v.kwargs.values()):
            yield from _reads(a)
    elif isinstance(v, (list,)):
        for x in v:
            yield from _reads(x)


def _value(v, read, memo):
    if isinstance(v, tuple):
        return tuple(_value(x, read, memo) for x in v)
    out = evaluate_value(v, read, memo)
    return out[0] if isinstance(out, torch.Tensor) and out.dim() >= 1 else out


def _trigger(when, tokenizer) -> Callable[[Event], bool]:
    if when is None:
        return lambda ev: True
    if callable(when):
        return when
    try:
        items = [when] if isinstance(when, (int, str)) else list(when)
    except TypeError:
        raise TypeError(f"when: {when!r} is not a token id, a string or a callable(event) "
                        f"(nor a list of them)") from None
    if not items:
        raise ValueError("when: an empty list never fires; when=None reports every position")
    ids, texts, tests = set(), [], []
    for item in items:                            # one by one: duplicates are fine
        if isinstance(item, int) and not isinstance(item, bool):
            ids.add(item)
        elif isinstance(item, str):
            texts.append(item)
        elif callable(item):
            tests.append(item)
        else:
            raise TypeError(f"when: {item!r} is not a token id, a string or a "
                            f"callable(event) (nor a list of them)")
    def ends_here(toks: List[int], text: str) -> bool:
        """Whether an occurrence of ``text`` ends within the last token's
        characters. The window of tokens grows until the characters before the
        last token can hold all of the text but one (and one more, for a
        character split across a token boundary): however the model spells it."""
        w = 2
        while True:
            tail = toks[-w:]
            before = len(tokenizer.decode(tail[:-1]))
            if before > len(text) or w >= len(toks):
                break
            w *= 2
        at = tokenizer.decode(tail).find(text, max(0, before - len(text) + 1))
        return at >= 0 and at + len(text) > before

    def test(ev: Event) -> bool:
        if ev.token in ids or any(f(ev) for f in tests):
            return True
        if not texts:
            return False
        toks = [t for t in ev.token_ids if t >= 0]
        return any(ends_here(toks, text) for text in texts)
    return test
