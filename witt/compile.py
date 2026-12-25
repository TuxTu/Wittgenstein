"""
Compile: frontend edits (IR) -> backend edits (wire programs).

Two pure functions, so the translation can be inspected and tested on its own:

    plan(prompts, wants, runs, spec) -> Plan
        Which states must execute, in which stages, on which kind of backend,
        capturing what. Validates every address before anything runs.

    lower(state, prompts, spec, evaluate, feedback=, fed=) -> WireProgram
        One state's patches as canonical, absolute, concrete wire ops, once the
        states it depends on have run and their reads can be evaluated.

The executor (``witt/execute.py``) runs the plan and reads results back into
the frontend's shapes.

What the compiler decides, so no backend has to:

* **States.** ``(prompt, version, run)``: the prompt with its first *version*
  patches applied, run as generation *run* (None: the prompt version's one
  shared state). Every state is one backend request.
* **Dependencies.** A state depends on every state its patch values read, and a
  replay prompt on the generation it extends. Reads snapshot existing versions,
  so the graph is acyclic by construction; the compiler still checks.
* **Stages.** Topological levels. A stage is one batched call per backend.
* **Differentiability.** A state is *parametric* when a patch value requires
  grad (a constant that does, or a read of a parametric state): its result
  follows a tensor the caller trains, so it is computed anew every time. It is
  *differentiable* when it is parametric or serves a gradient read, and grad
  mode is on. Differentiable states run on the torch backend and stay on the
  autograd graph, as do states reading a site only it serves
  (``State.on_torch``). A generation never is: its values are detached
  (rollout), and gradients come from replaying it.
* **Captures.** All reads of one state at one site (and transform) are unioned
  into one capture; later states' patch values are served from it.
* **Canonical sites, positions, values.** As in docs/compile-interface.md. A
  region's value has shape (token?, layer?, d): the addressing order, with a
  scalar selector dropping its axis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import (Callable, Dict, FrozenSet, Iterable, List, Mapping, NamedTuple, Optional, Sequence,
                    Set, Tuple, Union)

import torch

from . import edits
from .errors import CompileError
from .core.sites import (TORCH_ONLY_MODULES, ModelSpec, canonical, check_site, cols_problem)
from .ir import (GREEDY, Const, Index, Patch, Prompt, Read, Run, Sampling, Sel, Slice, Value, reads_in,
                 requires_grad, resolve_layers)
from .packing import raw
from .resolve import resolve
from .transforms import Transform
from .wire import Positions, WireOp, WireProgram, WireRead, computed_limit

class StateKey(NamedTuple):
    """One state a plan runs: a prompt at a version, prefilled or (``run``) sampled."""
    prompt: str                          # prompt id
    version: int                         # patches applied
    run: Optional[str] = None            # a generation's id; None: the prompt's own run


class CaptureKey(NamedTuple):
    """One capture of a state: a canonical site, a feature slice, a reduction."""
    layer: int
    module: str                          # canonical (resid_pre[l+1] is resid_post[l])
    cols: Optional[Tuple[int, int]]
    transform: Optional[Transform]
    grad: bool                           # also a probe, for gradients
#: ``evaluate(value, detach=False)``: a value as a tensor. ``detach``: as a
#: constant, one tensor per stage, so programs that share a value share it.
Evaluate = Callable[..., torch.Tensor]


def state_key(rd: Read) -> StateKey:
    return StateKey(rd.region.prompt, rd.version, rd.run)


# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------

@dataclass
class _Coverage:
    """The union of positions one capture must cover."""

    explicit: Set[int] = field(default_factory=set)
    open_from: Optional[int] = None
    _cached: Optional[Positions] = None

    def add(self, p: Positions) -> None:
        self._cached = None
        if p.is_explicit:
            self.explicit.update(p.items.tolist())
        elif p.stop is None:
            self.open_from = p.start if self.open_from is None else min(self.open_from, p.start)
        else:
            self.explicit.update(range(p.start, p.stop))

    def merge(self, other: "_Coverage") -> None:
        self._cached = None
        self.explicit |= other.explicit
        if other.open_from is not None:
            self.open_from = other.open_from if self.open_from is None else min(self.open_from, other.open_from)

    def positions(self) -> Positions:
        if self._cached is None:
            self._cached = self._positions()
        return self._cached

    def _positions(self) -> Positions:
        if self.open_from is None and not self.explicit:
            return Positions.range(0, 0)                # an empty selection
        if self.open_from is not None:
            lo = min([self.open_from, *self.explicit]) if self.explicit else self.open_from
            return Positions.range(lo, None)
        items = sorted(self.explicit)
        if items == list(range(items[0], items[-1] + 1)):
            return Positions.range(items[0], items[-1] + 1)
        return Positions.list(items)


#: What a capture is read at: the one selection, as it is (the same object at
#: every layer it names), or the union of several.
Cover = Union[Positions, _Coverage]


def _cover(table: Dict[CaptureKey, Cover], keys: Iterable[CaptureKey], pos: Cover) -> None:
    """``keys`` are read at ``pos`` too."""
    for ck in keys:
        have = table.get(ck)
        if have is None:
            table[ck] = pos
        elif have is not pos:
            if isinstance(have, Positions):
                one, have = have, _Coverage()
                have.add(one)
                table[ck] = have
            have.add(pos) if isinstance(pos, Positions) else have.merge(pos)


def covered(cover: Cover) -> Positions:
    """The positions of a cover, ascending; of one selection always the same object."""
    return cover.ascending if isinstance(cover, Positions) else cover.positions()


@dataclass
class State:
    """One backend request: a prompt version, run as one generation (or prefill)."""

    key: StateKey
    prompt: Prompt
    patches: List[Patch]
    max_new_tokens: int = 0
    sampling: Sampling = GREEDY
    stop: Tuple[int, ...] = ()
    latent: int = 0
    latent_from: Optional[Tuple[int, str]] = None
    #: everything the plan may read of it
    coverage: Dict[CaptureKey, Cover] = field(default_factory=dict)
    #: of that, what is needed in this call: what the wants read, and (the
    #: executor adds it) what the edits' values of the states that run read
    asked: Dict[CaptureKey, Cover] = field(default_factory=dict)
    #: what its own edits' values read, each at all its layers: needed only when it runs
    sources: List[Tuple[StateKey, Tuple[CaptureKey, ...], Positions]] = field(default_factory=list)
    deps: Set[StateKey] = field(default_factory=set)
    differentiable: bool = False
    parametric: bool = False
    #: what a run of it returns: the entries the store lacks (the executor's;
    #: None: everything it is read at)
    fetch: Optional[Dict[CaptureKey, Positions]] = None

    def ask(self, keys: Iterable[CaptureKey], pos: Positions) -> None:
        """These entries are needed in this call."""
        _cover(self.asked, keys, pos)

    def absorb(self, other: "State") -> None:
        """Serve what is read of ``other`` too: a state of the same tokens and edits."""
        for mine, theirs in ((self.coverage, other.coverage), (self.asked, other.asked)):
            for ck, cover in theirs.items():
                _cover(mine, (ck,), cover)
        self.sources += other.sources
        self.deps |= other.deps

    def sample_as(self, r: Run) -> None:
        """Generate as the run says."""
        self.max_new_tokens = max(self.max_new_tokens, r.max_new_tokens)
        self.sampling, self.stop = r.sampling, r.stop
        self.latent, self.latent_from = r.latent, r.latent_from

    @property
    def torch_only(self) -> bool:
        """Reads or edits a site only the torch backend serves (attention
        patterns), or replays a latent run with its feedback live."""
        return (any(k[1] in TORCH_ONLY_MODULES for k in self.coverage)
                or any(p.region.module in TORCH_ONLY_MODULES for p in self.patches)
                or self.chained)

    @property
    def chained(self) -> bool:
        """Replays a latent run with its feedback live: positions in sequence."""
        e = self.prompt.extends
        return self.prompt.through_latent and e is not None and bool(e.latent)

    @property
    def on_torch(self) -> bool:
        return self.differentiable or self.torch_only

    @property
    def extends(self) -> Optional[StateKey]:
        e = self.prompt.extends
        return None if e is None else (e.prompt, e.version, e.id)

    @property
    def captures(self) -> Dict[CaptureKey, Positions]:
        """Every entry the plan reads of this state."""
        return {k: covered(c) for k, c in self.coverage.items()}

    @property
    def returns(self) -> Dict[CaptureKey, Positions]:
        """The entries a run of it returns: those it is read at that are not kept already."""
        return self.captures if self.fetch is None else self.fetch

    def computed_limit(self) -> int:
        """Positions [0, limit) are computed by this state's run."""
        return computed_limit(len(self.prompt), self.max_new_tokens)

    def tokens_needed(self, n: int, spec: ModelSpec) -> int:
        """How many of its ``n`` input tokens a run for the blank entries
        (``fetch``) has to compute: up to the last one an entry depends on. It
        is the rectangular rule read backwards: a unit at token T depends on
        the tokens <= T alone, so the tokens after the last one asked for change
        nothing that is returned. All n when they do: an attention pattern is
        as wide as the run, and see ``ModelSpec.rope_by_length``."""
        need, last = 1, None
        for ck, pos in self.fetch.items():
            if pos is last and ck.transform is None:         # as at the layer before
                continue
            if pos.last is None or ck.module == "attn_pattern" or spec.rope_by_length:
                return n
            scored = ck.transform is not None and ck.transform.needs_next_token
            need, last = max(need, pos.last + 1 + scored), pos       # ... and the token a score is of
        return min(need, n)

    def deepest_layer(self, ops: Sequence[WireOp]) -> int:
        """The last layer the blank entries (``fetch``) depend on: the same rule
        along the layers. An edit after it changes nothing that is returned,
        and a run may end there. A state fed back is read too, at its source."""
        return max([ck.layer for ck in self.fetch] + [o.source[0] for o in ops if o.kind == "feedback"])


@dataclass
class Plan:
    states: Dict[StateKey, State]
    stages: List[List[State]]
    #: a prompt-only state served by a generation of the same version
    alias: Dict[StateKey, StateKey] = field(default_factory=dict)
    #: every prompt it involves, by id: those of the merged states too
    prompts: Dict[str, Prompt] = field(default_factory=dict)

    def resolve(self, key: StateKey) -> StateKey:
        return self.alias.get(key, key)

    def describe(self) -> str:
        """One line per state, by stage: ``p3@v1#g4`` is prompt p3 at version 1
        (one patch applied), sampled as generation g4. Captures are
        ``module.layer[.cols][~transform][!grad]``; merged states are listed last."""
        lines = []
        for i, stage in enumerate(self.stages):
            lines.append(f"stage {i}:")
            for st in stage:
                caps = ", ".join(capture_name(k).rsplit("@", 1)[0] if "~" in capture_name(k)
                                 else capture_name(k) for k in st.coverage)
                where = "torch/grad  " if st.differentiable else "torch  " if st.torch_only else ""
                deps = ", ".join(sorted(fmt_state(d) for d in st.deps)) or "-"
                lines.append(f"  {fmt_state(st.key)}  patches={len(st.patches)}  "
                             f"new_tokens={st.max_new_tokens}  {where}captures=[{caps}]  "
                             f"deps=[{deps}]")
        if self.alias:
            lines.append("merged (run as the state after the arrow): " + ", ".join(
                f"{fmt_state(a)} -> {fmt_state(b)}" for a, b in self.alias.items()))
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------

def plan(prompts: Mapping[str, Prompt], wants: Sequence[Value], runs: Sequence[Run],
         spec: ModelSpec, known_runs: Union[Sequence[Run], Mapping[str, Run]] = (),
         differentiable: bool = True) -> Plan:
    """``runs`` execute; ``known_runs`` (named generations, or a mapping from
    their ids) execute only when a want or a patch value reads them.
    ``differentiable=False``: no state is kept on an autograd graph (the caller
    is under ``torch.no_grad()``). ``prompts`` and ``known_runs`` are looked up
    by id, only those the plan involves: a plan costs nothing for the rest."""
    p = _Planner(prompts, spec, runs, known_runs)
    for r in runs:
        p.state(StateKey(r.prompt, r.version, r.id)).sample_as(r)
    p.close([(None, rd) for w in wants for rd in reads_in(w)])
    states = p.states
    stages = _stages(states)
    _mark_differentiable(stages, states, differentiable)
    alias = _ride_along(states)
    if alias:
        stages = _stages(states)
    _check_computed(states)
    return Plan(states, stages, alias, p.involved)


class _Planner:
    """The states a set of reads needs: theirs, and every state their patch
    values read, transitively."""

    def __init__(self, prompts: Mapping[str, Prompt], spec: ModelSpec, runs: Sequence[Run],
                 known_runs: Union[Sequence[Run], Mapping[str, Run]] = ()):
        self.prompts, self.spec = prompts, spec
        self.states: Dict[StateKey, State] = {}
        self.involved: Dict[str, Prompt] = {}
        self.named: Dict[str, Run] = {r.id: r for r in runs if r.id is not None}
        self.known = known_runs if isinstance(known_runs, Mapping) else {r.id: r for r in known_runs}

    def state(self, key: StateKey) -> State:
        if key in self.states:
            return self.states[key]
        pid, version, run = key
        p = self.prompts.get(pid)
        if p is None:
            raise CompileError(f"unknown prompt {pid!r}")
        self.involved[pid] = p
        if not 0 <= version <= p.version:
            raise CompileError(f"{pid}@v{version} does not exist (latest is v{p.version})")
        st = self.states[key] = State(key, p, list(p.patches[:version]))
        if run is not None:
            r = self.named.get(run) or self.known.get(run)
            if r is None:
                raise CompileError(f"generation {run!r} of {pid} is unknown")
            st.sample_as(r)
        if p.extends is not None:                  # a replay depends on the run it extends
            self.named.setdefault(p.extends.id, p.extends)
            st.deps.add(self.state(StateKey(p.extends.prompt, p.extends.version, p.extends.id)).key)
        return st

    def close(self, reads: List[Tuple[Optional[State], Read]]) -> None:
        """Capture ``reads`` (with the state whose edit's value reads it; None:
        a want), then the reads inside every needed state's patch values, until
        no new state appears."""
        seen: Set[StateKey] = set()
        while True:
            for by, rd in reads:
                _add_capture(self.state(state_key(rd)), rd, self.spec, by)
            reads = []
            for key, st in list(self.states.items()):
                if key in seen:
                    continue
                seen.add(key)
                for patch in st.patches:
                    if not patch.mark.checked:           # once an edit, whichever prompt has it
                        _check_patch(patch, self.prompts, self.spec)
                        patch.mark.checked = True
                    for rd in reads_in(patch.value) if patch.value is not None else ():
                        dep = state_key(rd)
                        if (dep[0], dep[1]) == (key[0], key[1]):
                            raise CompileError(f"{fmt_state(key)} reads itself at its own version")
                        st.deps.add(dep)
                        reads.append((st, rd))
            if not reads:                            # every state is seen: none was added
                return


def _stages(states: Dict[StateKey, State]) -> List[List[State]]:
    """Topological levels: a stage depends only on earlier ones. A depth-first
    walk with an explicit stack, so a chain of thousands of states (a relay of
    patches through prompts) plans without recursion; a cycle is named whole."""
    level: Dict[StateKey, int] = {}
    on_path: Dict[StateKey, int] = {}               # state -> its index in path
    for root in states:
        if root in level:
            continue
        path, stack = [root], [(root, iter(states[root].deps))]
        on_path[root] = 0
        while stack:
            k, deps = stack[-1]
            for d in deps:
                if d in level:
                    continue
                if d in on_path:
                    cycle = path[on_path[d]:] + [d]
                    raise CompileError("dependency cycle: " + " -> ".join(
                        f"{c[0]}@v{c[1]}" for c in cycle))
                on_path[d] = len(path)
                path.append(d)
                stack.append((d, iter(states[d].deps)))
                break
            else:                                    # every dependency has a level
                stack.pop()
                path.pop()
                del on_path[k]
                level[k] = 1 + max((level[d] for d in states[k].deps), default=-1)
    stages: List[List[State]] = [[] for _ in range(max(level.values(), default=-1) + 1)]
    for k, st in states.items():
        stages[level[k]].append(st)
    return stages


def _mark_differentiable(stages: List[List[State]], states: Dict[StateKey, State],
                         enabled: bool = True) -> None:
    """A state is parametric when a patch value requires grad (a constant that
    does, or a read of a parametric state); differentiable when it is
    parametric, serves a gradient read or reads a differentiable state, and
    grad mode is on (``enabled``). A generation never is differentiable:
    gradients come from replaying it."""
    for stage in stages:                         # dependencies are in earlier stages
        for st in stage:
            wants_grad = any(ck.grad for ck in st.coverage)
            if st.max_new_tokens > 0 and wants_grad:
                raise CompileError(
                    f"{fmt_state(st.key)} is a generation: its activations are "
                    "a sample, not differentiable. Take gradients through a replay of its tokens "
                    "(gen.logprob(), or a prompt of prompt + generated tokens)")
            sources = [states[state_key(rd)] for patch in st.patches if patch.value is not None
                       for rd in reads_in(patch.value)]
            st.parametric = any(s.parametric for s in sources) or any(
                patch.value is not None and requires_grad(patch.value) for patch in st.patches)
            st.differentiable = enabled and st.max_new_tokens == 0 and (
                wants_grad or st.parametric or any(s.differentiable for s in sources))


def _ride_along(states: Dict[StateKey, State]) -> Dict[StateKey, StateKey]:
    """A generation computes every prompt position too: a prompt-only state of
    the same version rides along instead of costing its own forward (when
    neither needs gradients). Returns the merged states' aliases."""
    generation: Dict[Tuple[str, int], StateKey] = {}         # first generation per version
    for k, s in states.items():
        if k[2] is not None and s.max_new_tokens > 0 and not s.differentiable:
            generation.setdefault(k[:2], k)
    alias: Dict[StateKey, StateKey] = {}
    for key in [k for k in states if k[2] is None]:
        st, target = states[key], generation.get(key[:2])
        # An attention pattern is as wide as the run's positions: not merged.
        if target is None or st.max_new_tokens or st.on_torch or st.prompt.extends is not None:
            continue
        states[target].absorb(st)
        alias[key] = target
        del states[key]
    if alias:
        for st in states.values():
            st.deps = {alias.get(d, d) for d in st.deps}
    return alias


def _check_computed(states: Dict[StateKey, State]) -> None:
    for st in states.values():
        limit, checked = st.computed_limit(), None
        for (layer, module, *_), cover in st.coverage.items():
            if cover is checked:                     # the same tokens as at the layer before
                continue
            checked, p = cover, covered(cover)
            if p.first >= limit or (p.last is not None and p.last >= limit):
                want = (f"token {p.first}" if p.count == 1 else f"tokens {p.first} to "
                        f"{'the end' if p.last is None else p.last}")
                has = (f"prompt {st.key.prompt} has {limit} tokens" if not st.max_new_tokens else
                       f"its {st.max_new_tokens}-token generation computes tokens 0 to {limit - 1}")
                raise CompileError(
                    f"a read of {module}[{layer}] asks for {want}, but {has}. Tokens past a "
                    f"prompt are read through the generation that produces them: "
                    f"g = p.generate(n); g[i][{layer}].{module}")


def fmt_state(key: StateKey) -> str:
    """``p3@v1`` (prompt p3 at version 1), ``p3@v1#g4`` (sampled as generation g4)."""
    return f"{key[0]}@v{key[1]}" + ("" if key[2] is None else f"#{key[2]}")   # any 3-tuple


def capture_keys(rd: Read, spec: ModelSpec) -> Tuple[CaptureKey, ...]:
    """What a read captures, at each of its layers."""
    keys = _capture_keys(spec, rd.region.module, rd.region.layers, rd.region.cols, rd.grad)
    return keys if rd.transform is None else tuple([k._replace(transform=rd.transform) for k in keys])


@lru_cache(maxsize=1 << 12)
def _capture_keys(spec: ModelSpec, module: str, layers: Sel, cols: Optional[Tuple[int, int]],
                  grad: bool) -> Tuple[CaptureKey, ...]:
    """Of a read without a transform (one holds tensors, which a cache would keep)."""
    out = []
    for layer in resolve_layers(layers, spec.n_layers):
        check_site(spec, layer, module)
        out.append(CaptureKey(*canonical(layer, module), cols, None, grad))
    return tuple(out)


def capture_name(key: CaptureKey) -> str:
    """The name a capture travels under: one per key, whichever of two equal
    keys asks (a transform is named by what it is and by its arguments, not by
    which object holds them)."""
    layer, module, cols, transform, grad = key
    return (f"{module}.{layer}" + ("" if cols is None else f".{cols[0]}:{cols[1]}")
            + ("" if transform is None else f"~{transform.describe()}@{hash(transform) & 0xffffffffffff:x}")
            + ("!grad" if grad else ""))


def _add_capture(st: State, rd: Read, spec: ModelSpec, by: Optional[State] = None) -> None:
    """``rd`` may be read of ``st``: asked for by a want, or (``by``) by an edit's
    value of a state, which needs it only when that state runs."""
    region, limit = rd.region, st.computed_limit()
    pos = token_positions(region.tokens, len(st.prompt))
    problem = cols_problem(spec, region.module, region.cols, limit)
    if problem is None and rd.transform is not None:
        problem = rd.transform.stale() or rd.transform.site_problem(
            region.module, region.cols) or rd.transform.check(
            spec.width(region.module, region.cols, limit), spec.vocab_size)
    if problem:
        raise CompileError(f"{region.module}: {problem}")
    keys = capture_keys(rd, spec)
    _cover(st.coverage, keys, pos)
    if by is None:
        st.ask(keys, pos)
    else:
        by.sources.append((st.key, keys, pos))


def _check_patch(patch: Patch, prompts: Dict[str, Prompt], spec: ModelSpec) -> None:
    region = patch.region
    problem = (edits.site_problem(region.module, patch.op, region.cols)
               or cols_problem(spec, region.module, region.cols))
    if problem:
        raise CompileError(problem)
    for layer in resolve_layers(region.layers, spec.n_layers):
        check_site(spec, layer, region.module)
    prompt_len = len(prompts[region.prompt])
    token_positions(region.tokens, prompt_len)
    if not isinstance(patch.value, Const):
        return                                     # a read: checked once it is evaluated
    v, width = patch.value.tensor, spec.width(region.module, region.cols)
    if patch.op in edits.ROW_VALUED:
        _check_split(patch, v.shape, spec, prompt_len)
    elif patch.op in edits.BASIS_VALUED:
        _orthonormal(v.detach(), width, patch.op)
    else:
        problem = edits.value_problem(patch.op, v, width, n_heads=spec.n_heads)
        if problem:
            raise CompileError(f"{patch.op} on {region.module}: {problem}")


@lru_cache(maxsize=1 << 16)
def token_positions(s: Sel, prompt_len: int) -> Positions:
    """Absolute positions. Negatives count back from the end of the prompt.
    Pure, so cached: a sweep resolves the same few selectors thousands of times."""
    def absolute(i: int) -> int:
        j = i + prompt_len if i < 0 else i
        if j < 0:
            raise CompileError(f"token {i} is before the start of a {prompt_len}-token prompt")
        return j

    if isinstance(s, Index):
        return Positions.list([absolute(s.i)])
    if isinstance(s, Slice):
        start = absolute(s.start)
        return Positions.range(start, None if s.stop is None else max(start, absolute(s.stop)))
    return Positions.list([absolute(i) for i in s.items])


# ---------------------------------------------------------------------------
# Lowering
# ---------------------------------------------------------------------------

#: The read a latent generation records its fed inputs under (the executor keeps them).
LATENT_READ = "__latent__"


def lower(st: State, prompts: Dict[str, Prompt], spec: ModelSpec, evaluate: Evaluate, *,
          feedback: bool = False, fed: Optional[Tuple[int, torch.Tensor]] = None,
          live: FrozenSet[CaptureKey] = frozenset()) -> WireProgram:
    """One state's patches as canonical, absolute, concrete wire ops, and its
    captures as reads. ``feedback``: the state generates with latent steps (the
    engine feeds its own states back, and records them under LATENT_READ).
    ``fed``: (first position, inputs) recorded from an earlier latent run, set
    as constants when that run is replayed as a prefill. ``live``: captures
    delivered as they are computed (a monitor's)."""
    ops, latent = lower_ops(st, prompts, spec, evaluate, feedback=feedback, fed=fed)
    return WireProgram(ops=ops, reads=lower_reads(st, live) + latent, spec=spec.to_dict())


def lower_ops(st: State, prompts: Dict[str, Prompt], spec: ModelSpec, evaluate: Evaluate, *,
              feedback: bool = False, fed: Optional[Tuple[int, torch.Tensor]] = None,
              ) -> Tuple[List[WireOp], List[WireRead]]:
    """The edits of a state: its records, one by one, as wire ops, then
    resolved (``witt.resolve``: what a later ``set`` hides is dropped, and
    ``set`` / ``add`` / ``scale`` on the same units compose). The records
    themselves are not touched: every state is resolved from its own. Also the
    read a latent generation records its fed inputs under."""
    ops, reads = _latent(st, feedback, fed)
    patches, prompt = st.patches, st.prompt
    # A plain state (no feedback, nothing on an autograd graph) whose edit
    # values are tensors builds on the newest such state lowered before it:
    # only the records added since are lowered, and resolved with what the
    # earlier ones resolved to. A loop of k edits, each read, lowers k records.
    plain = not ops and not st.differentiable and not st.parametric
    kept = prompt.lowered if plain else None
    done = 0
    if kept is not None and kept[0] <= len(patches):
        done, ops = kept[0], list(kept[1])
        for patch in patches[:done]:                 # their tensors must still hold what they held
            if patch.value is not None:
                patch.value.current()
    fresh: List[WireOp] = []
    for patch in patches[done:]:
        fresh.extend(_lower_patch(patch, st, prompts, spec, evaluate))
    if fresh or not done:
        ops = resolve([*ops, *fresh])
    # Kept for the next state when every value so far is a tensor (a value read
    # from another state is evaluated anew each time), and never over a newer state's.
    if plain and (kept is None or len(patches) >= kept[0]) and all(
            patch.value is None or type(patch.value) is Const for patch in patches[done:]):
        prompt.lowered = (len(patches), tuple(ops))
    return ops, reads


def lower_reads(st: State, live: FrozenSet[CaptureKey] = frozenset()) -> List[WireRead]:
    """What a run of a state returns (``State.returns``), as wire reads: the same
    tokens, columns and transform at several layers are one."""
    alike: Dict[Tuple, Tuple[Positions, List[CaptureKey]]] = {}
    for k, pos in st.returns.items():
        # Layers of one read share its selection and its transform; a gradient read has one layer.
        how = (k.module, id(pos), k.cols, id(k.transform), k.layer if k.grad else None, k in live)
        alike.setdefault(how, (pos, []))[1].append(k)
    reads = []
    for (*_, watched), (pos, keys) in alike.items():
        k, more = keys[0], len(keys) - 1
        reads.append(WireRead(capture_name(k) + (f"+{more}" if more else ""),
                              tuple([k.layer for k in keys]) if more else k.layer,
                              k.module, pos, k.cols, k.transform, k.grad, watched))
    return reads


def read_keys(rd: WireRead) -> Tuple[CaptureKey, ...]:
    """The captures a wire read (``lower_reads``) returns, in the order of its layers."""
    return tuple([CaptureKey(layer, rd.module, rd.cols, rd.transform, rd.grad) for layer in rd.layers])


def _latent(st: State, feedback: bool, fed) -> Tuple[List[WireOp], List[WireRead]]:
    """The feedback of continuous thoughts: live (a latent generation, or its
    replay through the chain), or the recorded inputs as constants."""
    P = len(st.prompt.input_ids)
    if st.chained:                                 # the fed states recomputed, on the graph
        run = st.prompt.extends
        return [WireOp(0, "embed", Positions.range(P, P + run.latent), "feedback",
                       source=canonical(*run.latent_from))], []
    if feedback:
        source = canonical(*st.latent_from)
        return ([WireOp(0, "embed", Positions.range(P, P + st.latent), "feedback", source=source)],
                [WireRead(LATENT_READ, *source, Positions.range(P - 1, P + st.latent - 1))])
    if fed is not None and fed[1].shape[0]:
        start, values = fed
        return [WireOp(0, "embed", Positions.range(start, start + values.shape[0]), "set",
                       value=values.detach())], []
    return [], []


def _lower_patch(patch: Patch, st: State, prompts: Dict[str, Prompt], spec: ModelSpec,
                 evaluate: Evaluate) -> List[WireOp]:
    region = patch.region
    prompt_len = len(prompts[region.prompt])
    pos = token_positions(region.tokens, prompt_len)
    if pos.count == 0:
        return []                                  # an empty selection edits nothing
    layers = resolve_layers(region.layers, spec.n_layers)
    constant = not st.differentiable               # a rollout or a plain run: values are constants
    if patch.op == "scale":
        values: List[Optional[torch.Tensor]] = [None] * len(layers)
    elif patch.op in edits.ROW_VALUED:
        values = _split(patch, evaluate(patch.value, detach=constant), spec, prompt_len)
    else:                                          # one matrix or mask, for every layer
        v = evaluate(patch.value, detach=constant or edits.KIND[patch.op].constant).float()
        if patch.op in edits.BASIS_VALUED:
            v = _orthonormal(v, spec.width(region.module, region.cols), patch.op)
        values = [v] * len(layers)
    return [WireOp(*canonical(layer, region.module), pos, patch.op, value=v, scale=patch.scale,
                   cols=region.cols) for layer, v in zip(layers, values)]


def _region_shape(patch: Patch, spec: ModelSpec, prompt_len: int) -> Tuple[List[int], bool, bool]:
    """The (token?, layer?, d) shape a row-valued patch's value broadcasts to (an
    open-ended token range counts one row: its value cannot vary along it), and
    whether it has a token and a layer axis."""
    region = patch.region
    pos = token_positions(region.tokens, prompt_len)
    has_l, has_t = not region.layers.is_scalar, not region.tokens.is_scalar
    shape = (([1 if pos.count is None else pos.count] if has_t else [])
             + ([len(resolve_layers(region.layers, spec.n_layers))] if has_l else [])
             + [spec.width(region.module, region.cols)])
    return shape, has_t, has_l


def _check_split(patch: Patch, value_shape, spec: ModelSpec, prompt_len: int) -> List[int]:
    """Raise unless a value of ``value_shape`` broadcasts to the patch's region;
    the region's shape. Shapes only: nothing is copied."""
    shape, has_t, _ = _region_shape(patch, spec, prompt_len)
    if not edits.broadcasts(tuple(value_shape), shape):
        open_ended = has_t and token_positions(patch.region.tokens, prompt_len).count is None
        hint = (" — an open-ended token range takes one value for every token, so the "
                "value must not vary along tokens" if open_ended else "")
        raise CompileError(
            f"{patch.op} value of shape {tuple(value_shape)} does not broadcast to region "
            f"shape {tuple(shape)} (token? layer? d) for {patch.region.module}{hint}")
    return shape


def _split(patch: Patch, value: torch.Tensor, spec: ModelSpec, prompt_len: int) -> List[torch.Tensor]:
    """Broadcast a value to the region's (token?, layer?, d) shape; one tensor per
    layer: (n, d) when it varies along the token axis, (d,) when it does not.
    No copies: a layer's value is a view of the value when it can be, so programs
    that share a value share its memory, and the wire stores it once
    (``packing.pack`` keys tensors by the memory they view).
    Differentiable values stay on the autograd graph."""
    value = torch.as_tensor(value)
    if value.dtype != torch.float32:
        value = value.to(torch.float32)
    shape = _check_split(patch, value.shape, spec, prompt_len)
    _, has_t, has_l = _region_shape(patch, spec, prompt_len)
    if has_t and shape[0] == 0:
        return []                                  # an empty selection: no value
    varies = has_t and value.dim() == len(shape) and value.shape[0] != 1
    b = torch.broadcast_to(value, shape)
    out = []
    for i in range(shape[-2] if has_l else 1):
        v = b.select(-2, i) if has_l else b
        if has_t and not varies:
            v = v[0]
        out.append(v if v.requires_grad else v.contiguous())
    return out


def _orthonormal(v: torch.Tensor, d: int, kind: str = "project_out") -> torch.Tensor:
    """An orthonormal basis (k, d) of the span of the given directions: as many
    rows as the directions have independent ones (a basis-valued edit's value)."""
    b = torch.as_tensor(v, dtype=torch.float32)
    b = b[None] if b.dim() == 1 else b.reshape(-1, b.shape[-1])
    if b.shape[-1] != d:
        raise CompileError(f"{kind} direction width {b.shape[-1]} != site width {d}")
    basis = _basis(bytes(raw(b.cpu())), d)
    if not len(basis):
        raise CompileError(f"{kind}: the directions are all zero")
    return basis.to(b.device)


@lru_cache(maxsize=32)
def _basis(directions: bytes, d: int) -> torch.Tensor:
    """Kept by the directions' numbers: a direction removed from every prompt of
    a batch is computed once, and is one tensor in all of their programs."""
    if not directions:
        return torch.empty(0, d)
    b = torch.frombuffer(bytearray(directions), dtype=torch.float32).view(-1, d)
    _, s, vh = torch.linalg.svd(b, full_matrices=False)
    return vh[s > s[0] * 1e-5].contiguous()
