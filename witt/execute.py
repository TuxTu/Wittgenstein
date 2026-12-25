"""
Execute compiled plans, stage by stage, on two kinds of backend, and read the
results back into the frontend's shapes.

    ex = Executor(spec, forward=SGLangBackend(...), torch=TorchBackend(...))
    out = ex.evaluate(prompts, wants=[...], runs=[...])
    out.values      # the wants, as tensors (graph-connected when differentiable)
    out.gradients(f, reads)  # d f / d activation, for grad reads

Per stage, every state that is not already answered is lowered to a wire
program and sent to its backend (``State.on_torch``: the torch backend for
gradients and the sites only it serves, else the forward backend), one batched
call per backend.

What is kept. Hidden states are kept in one place, the store (``witt.store``),
and nowhere else: a reference holds an address, a value computed from hidden
states holds its own result. For each state of a plan the executor asks
which of the entries the plan reads are blank, and the run returns
exactly those (``State.fetch``): a read fills only what it refers to, and of
that only what is not kept. It computes the tokens up to the last one of them
and the layers up to the deepest, and no further (``State.tokens_needed``,
``deepest_layer``). A state none of whose entries is blank does not run, and
then what its edits' values read is not asked for either (``_settle``). An edit
blanks only the entries it can change (the rectangular rule), and a clone starts
with what its parent has kept: both come from the index of an entry. That index
is worked out by the sheet (``sheet.Filing``); the store is given it and knows
nothing else. The layers of one read go through all of it together: blank
together, asked of the engine as one read, returned and kept as one tensor.

Edits. A state's records are resolved before it runs (``witt.resolve``), each
state from its own. An entry whose unit a ``set`` decides is known from the
records: it is filed without a run, and a state left with nothing blank does
not run at all.

Not kept: what a differentiable state returns (it belongs to one autograd
graph), and what a parametric one does (an edit value requires grad: the caller
trains it, so the next result differs). Both run in full, every time.

A generation is sampled once: its sample and fed inputs are kept while its
prompt lives, and every later use refers to the same sample. Asked for entries
it has not returned, it is replayed as a prefill of its own tokens.

Live reads (``LiveReads``, a monitor's): their rows are handed over as each
forward computes them, besides being kept. A monitored state always runs (a
kept sample replays as a prefill of its own tokens), so its rows flow again.
"""
from __future__ import annotations

import functools
import gc
import time
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import torch

from .backends.base import Backend, BackendRequest, BackendResult
from .compile import (LATENT_READ, CaptureKey, CompileError, Plan, State, StateKey, _Coverage,
                      capture_keys, covered, fmt_state, lower_ops, lower_reads, plan, read_keys, state_key,
                      token_positions)
from .core.sites import TORCH_ONLY_MODULES, ModelSpec
from .ir import GREEDY, Apply, Const, Prompt, Read, Run, Slice, Value, children, fmt, reads_in
from .resolve import decided
from .sheet import Filing
from .store import Capture, Store, _empty, _select, whole
from .wire import TOKENS, Positions, WireOp, WireProgram

#: Vectors are brought whole, where only part of them was asked for, up to this
#: many bytes in one call of a backend (``Executor._bring_whole``).
WHOLE_BYTES = 1 << 20

#: capture -> (positions, rows) of one forward; TOKENS -> (positions, input token ids)
Rows = Dict[Union[CaptureKey, str], Tuple[torch.Tensor, torch.Tensor]]


@dataclass
class LiveReads:
    """Captures delivered while their states run: per state, which, and where
    each forward's rows go (``deliver(state key, rows)``, called from the
    backend's thread, in forward order per state)."""

    captures: Dict[StateKey, Set[CaptureKey]]
    deliver: Callable[[StateKey, Rows], None]


@dataclass
class Outcome:
    values: List[torch.Tensor]
    outputs: Dict[StateKey, List[int]]
    plan: Plan
    executed: List[StateKey] = field(default_factory=list)
    reused: List[StateKey] = field(default_factory=list)
    #: seconds spent planning, lowering, in each backend, and materializing values
    timings: Dict[str, float] = field(default_factory=dict)
    _probes: Dict[Tuple[StateKey, CaptureKey], Capture] = field(default_factory=dict, repr=False)
    _prompts: Dict[str, Prompt] = field(default_factory=dict, repr=False)
    _spec: Optional[ModelSpec] = field(default=None, repr=False)

    def _probe_keys(self, reads: Sequence[Read]) -> list:
        return sorted({(state_key(rd), ck) for rd in reads for ck in capture_keys(rd, self._spec)}, key=str)

    def probe_leaves(self, reads: Sequence[Read]) -> List[torch.Tensor]:
        """The probes of grad reads: leaves whose gradient is the activation's."""
        return [self._probes[k].rows for k in self._probe_keys(reads)]

    def _at_reads(self, reads: Sequence[Read], grads) -> List[torch.Tensor]:
        """Per-probe gradients (None: the output did not depend on it) in each read's shape."""
        keys = self._probe_keys(reads)
        table = {k: Capture(self._probes[k].positions,
                            torch.zeros_like(self._probes[k].rows) if g is None else g)
                 for k, g in zip(keys, grads)}
        return [materialize(rd, self._prompts, self._spec, lambda s, c: table[(s, c)])
                for rd in reads]

    def gradients(self, outputs, reads: Sequence[Read], inputs: Sequence[torch.Tensor] = (),
                  *, allow_unused: bool = False, **kw):
        """``torch.autograd.grad(outputs, ...)`` w.r.t. each read's activation
        (each read was planned with grad=True; zeros where the output does not
        depend on it) and w.r.t. each of ``inputs`` (leaf tensors):
        (per read, per input)."""
        leaves = self.probe_leaves(reads)
        grads = torch.autograd.grad(outputs, leaves + list(inputs), allow_unused=True, **kw)
        at_inputs = list(grads[len(leaves):])
        if not allow_unused and any(g is None for g in at_inputs):
            raise RuntimeError("One of the differentiated Tensors appears to not have been used "
                               "in the graph. Set allow_unused=True if this is the desired behavior.")
        return self._at_reads(reads, grads[:len(leaves)]), at_inputs

    def probe_gradients(self, reads: Sequence[Read]) -> List[torch.Tensor]:
        """After a ``backward``: the gradient accumulated at each read's activation."""
        return self._at_reads(reads, [leaf.grad for leaf in self.probe_leaves(reads)])


class Executor:
    def __init__(self, spec: ModelSpec, forward: Backend, torch: Optional[Backend] = None,
                 cache_bytes: int = 4 << 30, dtype: Optional["torch.dtype"] = None):
        self.spec = spec
        self.forward = forward
        self.torch = torch
        self.store = Store(spec, cache_bytes)            # every hidden state that is kept
        self.filing = Filing(self.store, spec)           # from a unit to its index in the store
        #: the dtype the model holds its activations in (what a ``set`` is rounded to)
        self.dtype = dtype if dtype is not None else getattr(forward, "dtype", None)

    @property
    def cache_bytes(self) -> int:
        """The store's size limit, in bytes."""
        return self.store.limit

    @cache_bytes.setter
    def cache_bytes(self, limit: int) -> None:
        self.store.limit = limit

    # -- public ------------------------------------------------------------------
    def evaluate(self, prompts: Mapping[str, Prompt], wants: Sequence[Value] = (),
                 runs: Sequence[Run] = (), known_runs: Union[Sequence[Run], Mapping[str, Run]] = (),
                 live: Optional[LiveReads] = None, differentiable: bool = True) -> Outcome:
        """``prompts``, ``known_runs``: looked up by id, only those the wants
        involve. ``differentiable=False`` (under ``torch.no_grad()``): nothing is
        kept on an autograd graph, so every state can run on the forward backend."""
        if len(wants) == 1 and not runs and live is None:
            known = self._known(prompts, wants[0])
            if known is not None:
                return known
        # Compiling a large sweep allocates many small, acyclic objects; cyclic
        # collection passes over them cost ~30% at thousands of variants.
        paused = gc.isenabled()
        gc.disable()
        try:
            return self._evaluate(prompts, wants, runs, known_runs, live, differentiable)
        finally:
            self.store.evict()           # between calls: a running plan keeps what it reads
            if paused:
                gc.enable()

    def adopt(self, pid: str, p: Prompt) -> None:
        """Track a prompt from its making (``Filing.adopt``)."""
        self.filing.adopt(pid, p)

    def forget(self, pid: str) -> None:
        """A prompt no longer exists (``Filing.forget``)."""
        self.filing.forget(pid)

    def copy(self, src: Prompt, dst: Prompt, *part) -> None:
        """A prompt made from another starts with its index (``Filing.copy``)."""
        self.filing.copy(src, dst, *part)

    # -- one call ------------------------------------------------------------------
    def _known(self, prompts: Mapping[str, Prompt], want: Value) -> Optional[Outcome]:
        """``want`` from what is kept, without a plan: another look at what was
        read before, as in a loop over it. None when it takes a plan: an entry is
        blank, an edit was never checked, or a state is computed anew each time."""
        def rows(key: StateKey, cks: Sequence[CaptureKey], pos: Positions, what) -> torch.Tensor:
            return self.filing.read(prompts, prompts[key.prompt], key, cks, pos, what)

        found, keys = {}, []
        try:
            for rd in reads_in(want):
                key = state_key(rd)
                p, sel = prompts.get(key.prompt), rd.region.tokens
                if (p is None or rd.grad or (isinstance(sel, Slice) and sel.stop is None)
                        or (rd.transform is not None and rd.transform.stale())
                        or not all(patch.mark.checked and (patch.value is None or (
                            type(patch.value) is Const and not patch.value.tensor.requires_grad))
                            for patch in p.patches[:key.version])):
                    return None
                found[id(rd)] = _assemble(rd, prompts, self.spec, rows)
                keys.append(key)
        except CompileError:                             # not kept, or not there: the plan says which
            return None
        return Outcome(values=[evaluate_value(want, lambda rd: found[id(rd)])], outputs={}, plan=Plan({}, []),
                       reused=keys)

    def _evaluate(self, prompts, wants, runs, known_runs, live, differentiable=True) -> Outcome:
        store = self.filing
        t0 = time.perf_counter()
        p = plan(prompts, wants, runs, self.spec, known_runs, differentiable)
        prompts = p.prompts                      # those this call involves, held while it runs
        for pid, prompt in prompts.items():
            store.adopt(pid, prompt)
        out = Outcome(values=[], outputs={}, plan=p, _prompts=prompts, _spec=self.spec)
        out.timings["plan"] = time.perf_counter() - t0
        grads: Dict[StateKey, Dict[CaptureKey, Capture]] = {}  # differentiable results
        self._settle(p, prompts, live)
        ran: Set[str] = set()                    # the prompts an earlier stage ran
        for stage in p.stages:
            todo = []
            for st in stage:
                if st.fetch and st.key.prompt in ran:
                    st.fetch = self._blank(prompts, st)      # that run may have filled some of it
                if self._runs(st):
                    todo.append(st)
                else:
                    out.reused.append(st.key)    # nothing it is asked for is blank
            self._bring_whole(todo)
            if todo:
                self._run_stage(todo, prompts, grads, out, live)
                ran.update(st.key.prompt for st in todo)
            for st in stage:
                sample = store.sample(st.prompt, st.key)
                if sample is not None:
                    out.outputs[st.key] = sample.output_ids
        t0 = time.perf_counter()
        reader, memo = self._reader(prompts, grads, p), {}
        out.values = [evaluate_value(w, reader, memo) for w in wants]
        out.timings["values"] = time.perf_counter() - t0
        return out

    def _settle(self, p: Plan, prompts, live: Optional[LiveReads]) -> None:
        """Which states run, and for what (``State.fetch``). Backwards through the
        stages: a state is asked for what the wants read of it, and for what the
        edits' values read of it in the later states that run. So when nothing
        of an edited prompt is blank, the activations its edits were made from
        are not computed again to say so."""
        for stage in reversed(p.stages):
            for st in stage:
                if st.stop:                      # drawn before: as long as it came to be
                    sample = self.filing.sample(st.prompt, st.key)
                    st.max_new_tokens = st.max_new_tokens if sample is None else len(sample.output_ids)
                watched = live is not None and st.key in live.captures
                if watched or st.differentiable or st.parametric:
                    st.fetch = None              # all it is read at: as it flows, or on its own graph
                else:
                    st.fetch = self._blank(prompts, st)
                if st.sources and self._runs(st):
                    for key, cks, pos in st.sources:
                        p.states[p.resolve(key)].ask(cks, pos)

    def _runs(self, st: State) -> bool:
        """Whether something a state is asked for is blank, or its sample is not drawn yet."""
        return st.fetch is None or bool(st.fetch) or (
            st.max_new_tokens > 0 and self.filing.sample(st.prompt, st.key) is None)

    def _blank(self, prompts, st: State) -> Dict[CaptureKey, Positions]:
        """The entries a state is asked for that the store does not keep. The
        layers of one read are looked up together."""
        def read(item):
            ck, cover = item
            return id(cover), ck.module, ck.cols, id(ck.transform), ck.grad

        blank: Dict[CaptureKey, Positions] = {}
        for _, layers in groupby(st.asked.items(), key=read):
            cks, covers = zip(*layers)
            need = covered(covers[0])
            if need.items is None and need.stop is None:
                need = _to_the_end(need, st)
            blank.update(self.filing.blank(prompts, st.prompt, st.key, cks, need))
        return blank

    def _bring_whole(self, todo: List[State]) -> None:
        """Where a run is asked for part of a vector (some of its numbers, a
        projection of it), have it bring the vector, when all of theirs take
        little: a look at the next number then finds it here. More than that, a
        sweep or whole rows of logits, and only what was asked for travels."""
        parts = [(st, ck, vector) for st in todo for ck in st.fetch or ()
                 if (ck.cols is not None or ck.transform is not None) and (vector := whole(ck)) is not None
                 and ck.module not in TORCH_ONLY_MODULES]
        size = getattr(self.dtype, "itemsize", 4)
        if sum(st.fetch[ck].count * self.spec.width(ck.module) * size for st, ck, _ in parts) > WHOLE_BYTES:
            return
        for st, ck, vector in parts:
            pos, also = st.fetch.pop(ck), st.fetch.get(vector)
            if also is not None and also is not pos:
                cover = _Coverage()
                cover.add(pos)
                cover.add(also)
                pos = cover.positions()
            st.fetch[vector] = pos

    # -- stages ----------------------------------------------------------------
    def _run_stage(self, todo: List[State], prompts, grads, out: Outcome,
                   live: Optional[LiveReads] = None) -> None:
        """Every state of a stage: one batched call per backend."""
        t0 = time.perf_counter()
        reader, memo = self._reader(prompts, grads, out.plan), {}

        def evaluate(v, detach=False):
            return evaluate_value(v, reader, memo, detach)

        batches: Dict[int, Tuple[Backend, List[Tuple[State, BackendRequest]]]] = {}
        for st in todo:
            backend = self.torch if st.on_torch else self.forward
            if backend is None:
                raise CompileError(f"{fmt_state(st.key)} needs the torch backend, and none "
                                   "is configured")
            names = frozenset() if live is None else frozenset(live.captures.get(st.key, ()))
            request = self._request(st, prompts, evaluate, names)
            if request is None:                  # its records decide every entry it is read at
                out.reused.append(st.key)
                continue
            batches.setdefault(id(backend), (backend, []))[1].append((st, request))
        out.timings["lower"] = out.timings.get("lower", 0.0) + time.perf_counter() - t0
        for backend, items in batches.values():
            t0 = time.perf_counter()
            reqs = [req for _, req in items]
            if live is not None and any(rd.live for r in reqs for rd in r.program.reads):
                results = backend.execute(reqs, on_rows=lambda i, rows: live.deliver(
                    items[i][0].key, _by_layer(reqs[i].program, rows)))
            else:
                results = backend.execute(reqs)
            name = type(getattr(backend, "backend", backend)).__name__
            out.timings[name] = out.timings.get(name, 0.0) + time.perf_counter() - t0
            for (st, req), res in zip(items, results):
                self._keep(st, req.program, res, prompts, grads, out)

    def _request(self, st: State, prompts, evaluate,
                 live: frozenset = frozenset()) -> Optional[BackendRequest]:
        """A state as a backend request; None when it need not run after all
        (``_decide``). A replay continues its run's tokens; a kept sample asked
        for new reads is replayed as a prefill of its own tokens (the same
        positions; it is never resampled). In both, a latent run's fed inputs
        come back as recorded constants. A run for blank entries ends at the
        last token and the last layer they depend on."""
        P = len(st.prompt.input_ids)
        ids, new_tokens, fed = list(st.prompt.input_ids), st.max_new_tokens, None
        if st.extends is not None:
            run = self.filing.sample(prompts[st.extends[0]], st.extends)
            ids += run.output_ids
            if run.fed is not None:
                fed = (P, run.fed)
        own = self.filing.sample(st.prompt, st.key)
        if new_tokens and own is not None:
            ids, new_tokens = ids + own.output_ids[:-1], 0
            if own.fed is not None:
                fed = (P, own.fed)
        ops, latent = lower_ops(st, prompts, self.spec, evaluate,
                                feedback=bool(st.latent and new_tokens), fed=fed)
        if st.fetch and not new_tokens:          # it runs for the blank entries alone
            if self._decide(st, ops, prompts):
                return None
            ids = ids[:st.tokens_needed(len(ids), self.spec)]
            deepest = st.deepest_layer(ops)
            ops = [o for o in ops if o.layer <= deepest]
        program = WireProgram(ops=ops, reads=lower_reads(st, live) + latent, spec=self.spec.to_dict())
        return BackendRequest(input_ids=ids, program=program, max_new_tokens=new_tokens,
                              sampling=st.sampling if new_tokens else GREEDY,
                              stop=st.stop if new_tokens else ())

    def _decide(self, st: State, ops: List[WireOp], prompts) -> bool:
        """File the entries a ``set`` decides: where the trace of a unit ends
        in a set, the model holds the set value there whatever came before, so
        the entry is known from the records. Returns whether nothing is left
        for a run to return. Only what a run returns to the store is decided
        here (``st.fetch``): a state on an autograd graph, or a watched one,
        runs in full."""
        sites = {(o.layer, o.module) for o in ops if o.kind == "set" and o.cols is None}
        if not sites:
            return False
        for ck in [k for k in st.fetch if (k.layer, k.module) in sites
                   and k.cols is None and k.transform is None and not k.grad]:
            known = decided(ops, ck.layer, ck.module, st.fetch[ck])
            if known is None:
                continue
            positions, rows = known
            if self.dtype is not None:
                rows = rows.to(self.dtype)       # as the model holds them
            self.filing.fill(prompts, st.prompt, st.key, (ck,), positions, rows[None])
            lacking = self.filing.blank(prompts, st.prompt, st.key, (ck,), st.fetch.pop(ck))
            st.fetch.update(lacking)
        return not st.fetch

    def _keep(self, st: State, program: WireProgram, res: BackendResult, prompts, grads, out: Outcome) -> None:
        """Take a state's result: its entries into the store (or, when
        differentiable, kept for this call on the autograd graph), its sample
        and fed inputs kept while its prompt lives."""
        if st.max_new_tokens > 0 and res.output_ids:
            st.max_new_tokens = len(res.output_ids)      # it may have stopped before its last
        latent, own = None, {}
        for rd in program.reads:
            positions, rows = res.result.reads[rd.name]
            if rd.name == LATENT_READ:
                latent = rows
                continue
            cks = read_keys(rd)
            layers = rows[None] if isinstance(rd.layer, int) else rows
            if not (st.differentiable or st.parametric):
                self.filing.fill(prompts, st.prompt, st.key, cks, positions, layers)
                continue
            for i, ck in enumerate(cks):                 # of this call only: never kept
                own[ck] = Capture(positions, layers[i]) if positions.numel() else _empty(
                    self.spec, ck, st.computed_limit())
            if rd.name in res.result.probes:
                out._probes[(st.key, cks[0])] = Capture(positions, res.result.probes[rd.name])
        if st.differentiable or st.parametric:
            grads[st.key] = own
        if st.max_new_tokens > 0 and res.output_ids:
            fed = latent.detach() if latent is not None and latent.numel() else None
            self.filing.keep_sample(st.prompt, st.key, res.output_ids, fed)
        out.executed.append(st.key)

    # -- reading back ------------------------------------------------------------------
    def _reader(self, prompts, grads, plan: Plan) -> Callable[[Read], torch.Tensor]:
        def rows(key: StateKey, cks: Sequence[CaptureKey], pos: Positions, what) -> torch.Tensor:
            key = plan.resolve(key)
            own = grads.get(key)
            if own is not None:                          # of this call, on its graph
                return torch.stack([_select(own.get(ck) or _empty(self.spec, ck, None), pos, what) for ck in cks])
            st = plan.states[key]
            if not pos.is_explicit and pos.stop is None:
                pos = _to_the_end(pos, st)
            return self.filing.read(prompts, st.prompt, key, cks, pos, what)

        def read(rd: Read) -> torch.Tensor:
            return _assemble(rd, prompts, self.spec, rows)
        return read


def _to_the_end(pos: Positions, st: State) -> Positions:
    """An open-ended range up to the last token its run computes: none of them,
    when a generation stopped before the range begins."""
    return Positions.range(pos.start, max(pos.start, st.computed_limit()))


# ---------------------------------------------------------------------------
# Reading entries back into the frontend's shape
# ---------------------------------------------------------------------------

Captured = Callable[[StateKey, CaptureKey], Capture]
#: (state, a read's capture at each of its layers, positions, what it is called in
#: an error) -> (layers, positions, width)
RowsAt = Callable[[StateKey, Sequence[CaptureKey], Positions, object], torch.Tensor]


def materialize(rd: Read, prompts: Dict[str, Prompt], spec: ModelSpec,
                captured: Captured) -> torch.Tensor:
    """A Read as a tensor of shape (token?, layer?, d), from captures:
    ``captured(state, capture key)`` gives each. Scalar selectors drop their
    axis, as in the frontend's shape contract. ``captured`` may also return
    probes (for gradients): the shape logic is the same."""
    return _assemble(rd, prompts, spec,
                     lambda key, cks, pos, what: torch.stack([_select(captured(key, ck), pos, what) for ck in cks]))


def _assemble(rd: Read, prompts: Dict[str, Prompt], spec: ModelSpec, rows: RowsAt) -> torch.Tensor:
    """In the frontend's shape, as a view of what ``rows`` gives."""
    region = rd.region
    pos = token_positions(region.tokens, len(prompts[region.prompt]))
    x = rows(state_key(rd), capture_keys(rd, spec), pos, _Named(rd))
    if region.tokens.is_scalar:
        x = x[:, 0]
        return x[0] if region.layers.is_scalar else x
    return x[0] if region.layers.is_scalar else x.transpose(0, 1)


class _Named:
    """What a read is called in an error: said only there."""

    __slots__ = ("rd",)

    def __init__(self, rd: Read):
        self.rd = rd

    def __str__(self) -> str:
        return f"{self.rd.region.module}[{fmt(self.rd.region.layers)}] of {fmt_state(state_key(self.rd))}"


def _by_layer(program: WireProgram, rows: Dict[str, Tuple[torch.Tensor, torch.Tensor]]) -> Rows:
    """One forward's live rows by capture, a read of several layers as one of each."""
    out: Rows = {TOKENS: rows[TOKENS]} if TOKENS in rows else {}
    for rd in program.reads:
        if rd.name in rows:
            positions, x = rows[rd.name]
            out.update((ck, (positions, layer)) for ck, layer in zip(
                read_keys(rd), (x,) if isinstance(rd.layer, int) else x.unbind(0)))
    return out


def evaluate_value(v: Value, read: Callable[[Read], torch.Tensor],
                   memo: Optional[Dict[Any, torch.Tensor]] = None, detach: bool = False) -> torch.Tensor:
    """A value as a tensor. ``memo`` (one per stage) evaluates each node once;
    ``detach`` gives it as a constant, detached once, so every program of the
    stage that uses it gets the same tensor (one upload, one op group).

    The graph is walked with an explicit stack, operands before the operation
    that uses them: a value accumulated in a loop (``total = total + x``) is
    thousands of operations deep, more than Python's call stack."""
    memo = {} if memo is None else memo
    if detach:
        key = ("const", id(v))
        if key not in memo:
            out = evaluate_value(v, read, memo)
            memo[key] = out.detach() if isinstance(out, torch.Tensor) and out.requires_grad else out
        return memo[key]
    if isinstance(v, Read):
        return read(v)                                   # as it is kept: whoever takes it copies it

    def done(a):
        """An argument with every value in it replaced by its tensor."""
        if isinstance(a, Value):
            return memo[id(a)]
        if isinstance(a, (list, tuple)):
            return type(a)(done(b) for b in a)
        if isinstance(a, dict):
            return {k: done(b) for k, b in a.items()}
        return a

    stack = [v]
    while stack:
        x = stack[-1]
        if id(x) in memo:
            stack.pop()
        elif isinstance(x, Const):
            memo[id(x)] = x.current()
        elif isinstance(x, Read):
            memo[id(x)] = read(x).contiguous()           # for an operation, laid out as its shape says
        elif isinstance(x, Apply):
            waiting = [c for c in children(x) if id(c) not in memo]
            if waiting:
                stack.extend(waiting)
            else:
                memo[id(x)] = x.fn(*_meet([done(a) for a in x.args]),
                                   **{k: done(a) for k, a in x.kwargs.items()})
        else:
            raise CompileError(f"not a value: {type(x).__name__}")
    return memo[id(v)]


def _meet(args):
    """Operands meet on one device and one floating dtype. Backends deliver reads
    on different devices (the engine on the CPU, the torch backend on its GPU
    when gradients are kept) and in their own dtype (a bf16 engine, an fp32
    constant): the GPU, and the widest dtype, win."""
    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    devices = {a.device for a in tensors if a.dim() > 0}
    target = next((d for d in devices if d.type != "cpu"), None) if len(devices) > 1 else None
    floats = {a.dtype for a in tensors if a.is_floating_point()}
    dtype = None
    if len(floats) > 1:
        dtype = functools.reduce(torch.promote_types, floats)
    if target is None and dtype is None:
        return args
    return [a.to(device=target or a.device, dtype=dtype if dtype and a.is_floating_point() else a.dtype)
            if isinstance(a, torch.Tensor) else a for a in args]
