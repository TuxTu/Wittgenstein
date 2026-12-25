"""
The in-engine runtime: executes wire programs inside a serving engine's forward
passes. Engine-neutral; an engine adapter (``sglang/plugin.py``,
``vllm/plugin.py``) subclasses ``Runtime`` and calls it from its hooks.

Lifecycle of one instrumented request (the client gave it a witt id):

1. first forward that contains it  -> take its program from the store, validate
   it against the loaded model, upload values to the device;
2. every forward containing it      -> map its program's absolute positions to
   this forward's rows, apply edits and capture reads at each site;
3. end of each forward               -> copy that forward's captures to pinned
   host memory in one transfer on the forward stream and record an event, so
   GPU memory never accumulates captures;
4. requests finished                 -> wait on those events and write the
   tensors to the store as they are, one file, with whose rows are where
   (``store.Rows``). The client cuts out each read.

Rows also leave while the engine runs. Those of live reads (a monitor's) do at
the end of each forward, with the input token at each of their positions; those
of the other reads each time there are ``AHEAD`` bytes of them, so that little
is left at the end and the host holds little. A background thread (``Sender``)
waits for their copies and writes them to the store. The engine never waits for
it; a finishing request waits until its rows are written, so they reach the
client before its result does. Every row leaves once.

What an adapter provides: the forward's layout (``begin_forward``: which witt
request each batch slot holds, and its first row, first position and row
count), when requests finish (``finish_many``), and, by overriding, how the
model's layers are found (``find_layers``), the tensor-parallel group
(``parallel``, ``gather``, ``agreed``), and how the engine records a decode
graph (``graph_sizes``, ``record_graph``, ``drop_graph``). Everything else is
here.

Hot path. A forward is planned on the CPU in plain integers, and its work
grouped across requests (``forward.py``, which also holds the in-place kernels).
A decode step like the one before it is not planned again, nor are its reads
handed out one by one (``Steady``, ``Tape``): it costs the same however much is
edited and read. A forward in which no request has work gets no context: the
engine runs it as if witt were not there. A decode step with work replays a CUDA
graph that holds its edits and reads (``graph.py``). All reads of a forward leave
the GPU in one copy.

Hard rule: nothing here may raise into the engine. A failure marks the affected
request as errored (it then runs unmodified) and is reported back to the client.
Index math is bounded by construction on the CPU before any GPU kernel sees it,
because a device-side assert would kill the engine. One exception, under
tensor parallelism: a read of a sharded site (``read``) and the
vocabulary-parallel LM head (``logits_site``) gather across ranks, and that
gather is not guarded. Every rank must enter a collective: one that caught an
error and skipped it would leave the others waiting, so an error there is
fatal either way.

Stopping early. A forward whose requests all only read (``WireProgram.output``
is False: nobody uses the engine's tokens) ends after the last layer they need:
the layers after it hand on what it returned (``hooks.Passable``), and the
engine samples from a state it then throws away. The depth is each request's
own, from its whole program: a prefill in chunks computes, in every chunk, the
layers a later chunk's reads attend through. The keys and values of the skipped
layers are never read: no other request can match this one's (its cache salt),
and its own reads need no layer that deep. One ordinary request, or one that
generates, and the forward runs whole.

No silent skips: every site with planned work must run exactly once per forward,
on a tensor holding the forward's full batch, or the requests with work there
fail. This is what turns an inactive hook, or a model path that bypasses one,
into an error.
"""
from __future__ import annotations

import logging
import os
import queue
import threading
import traceback
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from ... import edits, transforms
from ...core import arch
from ...core.sites import TORCH_ONLY_MODULES, ModelSpec
from ...packing import raw
from ...wire import TOKENS, Positions, WireProgram, validate
from .forward import (DevicePlan, DeviceTransform, ForwardCtx, LoadedOp, LoadedRead, ReadGroup,
                      RequestState, Site, SiteWork, Steady, apply_plain, apply_stream,
                      build_plan, places, plan_request)
from .forward import cols as _cols
from .graph import EditGraph, EditGraphs
from .hooks import Binding, Passable, install, stream_join
from .store import AHEAD, Rows, Store, bundle_of

log = logging.getLogger("witt.serving")

#: A transform runs once at least this many rows wait for it, or at the forward's end.
TOGETHER = 256
#: Where a final norm lives when the architecture table does not say (lens reads).
FINAL_NORMS = (arch.Anchor("/model.norm"), arch.Anchor("/transformer.ln_f"),
               arch.Anchor("/model.final_layernorm"))


class Runtime:
    """One per engine worker process. Subclasses set ``engine`` and the
    architecture table (``layouts``, ``default_layout``) and override the
    engine-specific methods below."""

    engine = "the engine"
    layouts: Dict[str, arch.Layout] = {}
    default_layout: Optional[arch.Layout] = None

    def __init__(self) -> None:
        self.ctx: Optional[ForwardCtx] = None       # the forward executing now, if instrumented
        self.states: Dict[str, RequestState] = {}
        self.store: Optional[Store] = None
        self.spec: Optional[ModelSpec] = None
        self.dtype: Optional[torch.dtype] = None
        self.device = None
        self.unsupported: Optional[str] = None
        #: the sites of this model, and the layer whose run reaches each (a fused
        #: norm completes the layer before it; n_layers: after the last layer)
        self.available: Dict[Site, int] = {}
        self.bindings: List[Binding] = []
        self.batch_first = False
        self._handles: List[Any] = []
        self._attached_model = None
        self.lm_head: Optional[torch.Tensor] = None
        self.final_norm: Optional[torch.nn.Module] = None     # for lens reads
        self.softcap: Optional[float] = None
        self.tp_rank, self.tp_size = 0, 1
        self.shards: Dict[str, Tuple[int, int]] = {}      # module -> (column offset, width) here
        self._bundles: Dict[str, Dict[str, Tuple[WireProgram, Dict[int, torch.Tensor]]]] = {}
        self._steps = 0
        self.graphs = EditGraphs()
        self._steady: Optional[Steady] = None
        self.plan_builds = 0
        self.plan_hits = 0
        self.sender = Sender()
        self._kept = 0                              # bytes read since the sender last took them

    # -- engine-specific -------------------------------------------------------
    def parallel(self) -> Tuple[int, int, Optional[str]]:
        """(tensor-parallel rank, size, the reason this parallel setup is
        unsupported or None)."""
        return 0, 1, None

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """All-gather column shards across the tensor-parallel group."""
        raise NotImplementedError

    def agreed(self, ok: bool) -> bool:
        """Whether every GPU of the tensor-parallel group says ``ok``."""
        return ok

    def graph_sizes(self) -> Sequence[int]:
        """The batch sizes the engine records decode graphs for, ascending; ():
        it decodes without them."""
        return ()

    def record_graph(self, graph: EditGraph) -> None:
        """Have the engine record a decode graph for ``graph.size`` requests,
        its forward run in ``graph.context()`` (``graph.begin_run`` first)."""
        raise NotImplementedError

    def drop_graph(self, graph: EditGraph) -> None:
        """Free what the engine holds for ``graph``, recorded whole or in part."""

    def find_layers(self, model, hf_config) -> Tuple[Optional[Sequence[torch.nn.Module]], arch.Layout]:
        """The decoder layers and where each site lives in them: by the model's
        class, else by the checkpoint's architecture (a generic wrapper class
        keeps the checkpoint's module tree), else the default layout. Raises
        ValueError when the model cannot be instrumented."""
        names = [type(model).__name__, *(getattr(hf_config, "architectures", None) or [])]
        layout = next((self.layouts[n] for n in names if n in self.layouts), self.default_layout)
        if layout is None:
            raise ValueError(f"{names[0]} is not described in witt's architecture table "
                             "(witt/core/arch.py)")
        return arch.resolve(model, model, arch.Anchor("/" + layout.layers)), layout

    # -- model attachment ----------------------------------------------------
    def attach(self, runner) -> None:
        """Find every site of the runner's model once and install the hooks of
        its anchors. ``runner`` has ``model``, ``device``, ``dtype`` and
        ``model_config.hf_config`` (SGLang's and vLLM's model runners both do)."""
        model = runner.model
        if self._attached_model is model:
            return
        for h in self._handles:
            h.remove()
        self._handles, self.bindings, self.available = [], [], {}
        self._attached_model, self.batch_first = model, False
        self.store = Store.from_env()
        self.device, self.dtype = runner.device, runner.dtype
        cfg = runner.model_config.hf_config
        try:
            self.spec = ModelSpec.from_hf_config(cfg)
        except Exception as e:  # noqa: BLE001
            self.unsupported = f"cannot read model config: {e}"
            return
        self.tp_rank, self.tp_size, self.unsupported = self.parallel()
        self.shards = {}
        try:
            layers, layout = self.find_layers(model, cfg)
        except ValueError as e:
            self.unsupported = self.unsupported or str(e)
            return
        if layers is None or len(layers) != self.spec.n_layers:
            self.unsupported = (f"found {0 if layers is None else len(layers)} decoder layers, "
                                f"config says {self.spec.n_layers}")
            return
        last = len(layers) - 1
        for i, layer in enumerate(layers):
            for module, alternatives in layout.sites.items():
                if (module == "final_norm" and i != last) or (module == "embed" and i != 0):
                    continue
                if module in TORCH_ONLY_MODULES:      # the engine's kernels never form them
                    continue
                found = arch.find(model, layer, alternatives)
                if found is not None:
                    self._bind(i, module, *found, last)
        head = getattr(model, "lm_head", None)
        weight = getattr(head, "weight", None)
        if weight is None:
            embed = getattr(getattr(model, "model", None), "embed_tokens", None)
            weight = getattr(embed, "weight", None)
        text_cfg = getattr(cfg, "text_config", None) or cfg
        self.softcap = getattr(text_cfg, "final_logit_softcapping", None)
        if weight is not None and weight.dim() == 2 and self.spec.vocab_size:
            # Under tensor parallelism this is the rank's vocabulary shard; logits
            # rows are gathered across ranks before anything else touches them.
            self.lm_head = weight if self.tp_size > 1 else weight[:self.spec.vocab_size]
            self.available[(last, "logits")] = last + 1
        found = arch.find(model, model, tuple(layout.sites.get("final_norm", ())) + FINAL_NORMS)
        self.final_norm = None if found is None else found[1]
        try:
            self._handles = install(self, self.bindings)
            self._handles += [Passable(self, i, layer) for i, layer in enumerate(layers)]
        except Exception as e:  # noqa: BLE001
            self.unsupported = f"installing hooks failed: {e}"
            return
        log.info("witt attached to %s in %s: %d layers, %d anchors (%s)", type(model).__name__,
                 self.engine, len(layers), len(self.bindings), self.unsupported or "ok")

    def _bind(self, i: int, module: str, anchor: arch.Anchor, m: torch.nn.Module,
              last: int) -> None:
        if anchor.kind != "fused":
            logits = (last, "logits") if module == "final_norm" else None
            self.bindings.append(Binding(m, anchor, (i, module), logits=logits,
                                         batch_first=self.batch_first))
            self.available[(i, module)] = last + 1 if module == "final_norm" else i
            local = getattr(m, "input_size_per_partition", None)
            if self.tp_size > 1 and module in ("attn_z", "mlp_act") and local:
                # A row-parallel projection's input is this rank's column shard.
                self.shards[module] = (self.tp_rank * int(local), int(local))
            return
        if module == "final_norm":                    # completes the last layer
            comp, site = stream_join("attn", last + 1)
            b = Binding(m, anchor, site, comp=comp, out=(last, "final_norm"), logits=(last, "logits"))
            i = last + 1
        else:                                         # resid_pre completes the previous layer
            comp, site = stream_join("attn" if module == "resid_pre" else "ffn", i)
            b = Binding(m, anchor, site, comp=comp)
        self.bindings.append(b)
        self.available.update({s: i for s in (b.site, b.comp, b.out) if s is not None})

    # -- request state ---------------------------------------------------------
    def _state(self, rid: str) -> RequestState:
        s = self.states.get(rid)
        if s is not None:
            return s
        s = RequestState(rid)
        self.states[rid] = s
        if self.unsupported:
            s.fail(self.unsupported)
            return s
        if self.store is None:
            s.fail(f"WITT_STORE is not set in the {self.engine} worker process")
            return s
        try:
            bundle = bundle_of(rid)
            programs = self._bundles.get(bundle)
            if programs is None:
                loaded = self.store.take_bundle(bundle, unlink=self.tp_size == 1)
                if loaded is not None:
                    programs = self._bundles[bundle] = self._upload(loaded)
            entry = None
            if programs is not None:
                entry = programs.pop(rid, None)
                if not programs:
                    del self._bundles[bundle]
            if entry is None:
                s.fail("no program found in the store for this request id")
                return s
            self._load(s, *entry)
        except Exception as e:  # noqa: BLE001
            s.fail(f"invalid program: {e}")
        return s

    def fail(self, rids: Sequence[Optional[str]], msg: str) -> None:
        """Fail these requests (None entries are ordinary requests)."""
        for rid in rids:
            if rid is not None:
                self._state(rid).fail(msg)

    def _upload(self, programs: Dict[str, WireProgram]) -> Dict[str, Tuple[WireProgram, Dict[int, torch.Tensor]]]:
        """Move every tensor of a bundle to the device in one copy per kind: what
        is written or added in the model dtype, factors, bases and transform
        arguments in fp32, indices as int64. Returns, per request, its program
        and id(tensor) -> device view."""
        groups: Dict[Tuple[torch.dtype, torch.dtype], List[torch.Tensor]] = {}
        seen: Set[int] = set()
        # Index arguments (token ids for logprob / gather) and the matrices of
        # edits are often made anew for each request: equal ones become one
        # device tensor, so that those reads, or edits, share one group.
        by_content: Dict[bytes, torch.Tensor] = {}
        alias: Dict[int, int] = {}

        def add(t: torch.Tensor, final: torch.dtype, share: bool = False) -> None:
            if id(t) in seen:                         # shared by several requests: once
                return
            seen.add(id(t))
            if share or not t.is_floating_point():
                k = _content_key(t)
                if k in by_content:
                    alias[id(t)] = id(by_content[k])
                    return
                by_content[k] = t
            key = (torch.int64, torch.int64) if not t.is_floating_point() else (torch.float32, final)
            groups.setdefault(key, []).append(t)

        for program in programs.values():
            for op in program.ops:
                if op.value is not None:
                    add(op.value, self.dtype if op.kind in ("set", "put", "add") else torch.float32,
                        share=op.kind in edits.DEPENDENT)
            for r in program.reads:
                for a in ([] if r.transform is None else r.transform.tensors()):
                    if a is not None:
                        add(a, torch.float32)
        on_device: Dict[int, torch.Tensor] = {}
        for (transfer, final), tensors in groups.items():
            flat = torch.cat([t.reshape(-1).to(transfer) for t in tensors])
            if flat.numel() * flat.element_size() > (1 << 20):
                flat = flat.pin_memory()
            dev = flat.to(self.device, non_blocking=True)
            if final != transfer:
                dev = dev.to(final)
            offset = 0
            for t in tensors:
                on_device[id(t)] = dev[offset:offset + t.numel()].view(t.shape)
                offset += t.numel()
        for i, j in alias.items():
            on_device[i] = on_device[j]
        return {rid: (p, on_device) for rid, p in programs.items()}

    def _load(self, s: RequestState, program: WireProgram, on_device: Dict[int, torch.Tensor]) -> None:
        validate(program, self.spec)
        if program.spec is not None:
            mine = self.spec.to_dict()
            for k in ("n_layers", "hidden_size", "n_heads", "head_dim", "intermediate_size",
                      "n_experts", "moe_layers", "attn_layers"):
                if program.spec.get(k) != mine[k]:
                    raise ValueError(f"program compiled for {k}={program.spec.get(k)}, "
                                     f"model has {mine[k]}")
        sites = program.sites()
        for site in sites:
            if site not in self.available:
                raise ValueError(f"{site[1]}[{site[0]}] cannot be reached on "
                                 f"{type(self._attached_model).__name__} in {self.engine}: "
                                 "no module anchors it")
        if not program.output:
            s.last_layer = max((self.available[site] for site in sites), default=0)
        for op in program.ops:
            if op.kind == "feedback":
                self._load_feedback(s, op)
                continue
            value = None if op.value is None else on_device[id(op.value)]
            cols = op.cols
            if op.module in self.shards:
                if op.kind in edits.DEPENDENT:
                    raise ValueError(f"{op.kind} on {op.module} is not supported under "
                                     "tensor parallelism (the site is sharded across GPUs)")
                off, w = self.shards[op.module]
                c0, c1 = op.cols or (0, self.spec.feature_dim(op.module))
                # An edit with no part here stays in the plan, as one of no column:
                # every GPU then has the same steps with work, and the same graphs.
                a = min(max(c0, off), off + w)
                b_ = max(a, min(c1, off + w))
                cols = (a - off, b_ - off)
                if value is not None:
                    value = value[..., a - c0:b_ - c0]
            s.ops.setdefault((op.layer, op.module), []).append(
                LoadedOp(op.kind, op.positions, value, op.scale, cols))
        for r in program.reads:
            dt = None
            if r.transform is not None:
                if r.transform.kind == "next_logprob":
                    raise ValueError(f"next_logprob reads are answered by {self.engine}'s own "
                                     "logprobs (the client strips them); the runtime cannot serve them")
                if r.transform.needs_next_token:
                    raise ValueError(f"{r.transform.describe()} needs the token after each "
                                     "row, which the engine does not track: use the torch engine")
                if r.transform.kind == "lens" and (self.final_norm is None or self.lm_head is None):
                    raise ValueError("no lens on this model: its final norm or LM head was not found")
                dt = DeviceTransform(r.transform, tuple(
                    None if a is None else on_device[id(a)] for a in r.transform.tensors()))
            if r.grad:
                raise ValueError("gradient reads need the torch backend")
            s.reads.append(LoadedRead(r.name, r.layer, r.module, r.positions, r.cols, dt, live=r.live))

    def _load_feedback(self, s: RequestState, op) -> None:
        """embed[p] = source[p − 1] while generating: a device buffer the source
        site writes in one forward and the embed edit reads in the next (a
        decode step computes one position, so one row is in flight)."""
        if tuple(op.source) not in self.available:
            raise ValueError(f"feedback source {op.source[1]}[{op.source[0]}] cannot be reached")
        buf = torch.zeros(self.spec.hidden_size, dtype=self.dtype, device=self.device)
        s.sinks.append(buf)
        s.ops.setdefault((0, "embed"), []).insert(0, LoadedOp("set", op.positions, buf, 1.0, None))
        layer, module = op.source
        s.reads.append(LoadedRead("", layer, module, op.positions.shift(-1), sink=buf))

    # -- forward ---------------------------------------------------------------
    def begin_forward(self, rids: Sequence[Optional[str]],
                      layout: Sequence[Tuple[int, int, int]]) -> Optional[ForwardCtx]:
        """Plan one forward: ``rids[i]`` is the witt id of batch slot i (None for
        an ordinary request), ``layout[i]`` its (first row, first absolute
        position, row count). Returns None when there is nothing to do in it:
        the engine then runs it untouched."""
        steady = self._steady
        if steady is not None and steady.goes_on(rids, layout):
            self.plan_hits += steady.plan is not None
            return self._context(layout, steady.slots, steady.plan, steady.stop_after, steady=steady)
        self._steady = None
        op_specs: Dict[Tuple, List[Tuple]] = {}
        read_specs: Dict[Tuple, List[Tuple]] = {}
        slots: List[Optional[RequestState]] = []         # None: ordinary, or run as an ordinary one
        for rid, (row0, pos0, n) in zip(rids, layout):
            s = None if rid is None else self._state(rid)
            if s is not None and s.error is None:
                try:
                    plan_request(s, row0, pos0, n, op_specs, read_specs)
                except Exception as e:  # noqa: BLE001
                    s.fail(f"planning failed: {e}\n{traceback.format_exc()}")
            slots.append(s if s is not None and s.error is None else None)
        states = [s for s in slots if s is not None]
        if not states:
            return None
        try:
            stop = self._stop_after([None if s is None else s.last_layer for s in slots])
            plan, positions = None, {}
            if op_specs or read_specs or stop is not None:
                plan = build_plan(op_specs, read_specs, self.device)
                self.plan_builds += 1
                positions = {id(rd): pos for items in read_specs.values() for _, rd, _, pos in items}
            self._steady = Steady.of(rids, layout, slots, plan, stop)
        except Exception as e:  # noqa: BLE001 — never raise into the engine; never skip silently
            for s in states:
                s.fail(f"planning this forward failed: {e}\n{traceback.format_exc()}")
            return None
        return self._context(layout, slots, plan, stop, positions, self._steady)

    @staticmethod
    def _context(layout: Sequence[Tuple[int, int, int]], slots: Sequence[Optional[RequestState]],
                 plan: Optional[DevicePlan], stop: Optional[int], positions: Optional[Dict] = None,
                 steady: Optional[Steady] = None) -> Optional[ForwardCtx]:
        states = [s for s in slots if s is not None]
        for s in states:
            s.forwards += 1
            s.short_forwards += stop is not None
        if plan is None:
            return None
        return ForwardCtx(sites=plan.sites, states=states, stop_after=stop, plan=plan, steady=steady,
                          rows=sum(n for _, _, n in layout), layout=layout, positions=positions or {},
                          live=[(s, *at) for s, at in zip(slots, layout) if s is not None and s.live and at[2]])

    def take_tokens(self, ctx: ForwardCtx, input_ids: Optional[torch.Tensor]) -> None:
        """``input_ids``: the forward's token rows on the device, which live reads
        report. Copied now, asynchronously, on the forward's stream (the engine may
        refill its input buffer later); end_forward's event covers it. No
        host-to-device index, which would synchronize the stream: rows are picked
        on the host."""
        if not ctx.live:
            return
        if input_ids is None:
            for s, *_ in ctx.live:
                s.fail(f"live reads report each position's token, and this {self.engine} "
                       "adapter gives no input ids")
            return
        top = max(r0 + n for _, r0, _, n in ctx.live)
        cuda = input_ids.device.type == "cuda"
        ctx.tokens = torch.empty(top, dtype=input_ids.dtype, pin_memory=cuda)
        ctx.tokens.copy_(input_ids[:top], non_blocking=cuda)

    def graph_for(self, ctx: ForwardCtx, n: int) -> Optional[EditGraph]:
        """The graph that replays this decode step of ``n`` requests, its buffers
        filled; None: the step runs eagerly."""
        try:
            graph = self.graphs.serve(self, ctx, n)
            if graph is not None:
                graph.fill(ctx)
            return graph
        except Exception as e:  # noqa: BLE001 — never raise into the engine
            ctx.graph = None
            for s in ctx.states:
                s.fail(f"preparing a decode graph failed: {e}\n{traceback.format_exc()}")
            return None

    def _stop_after(self, depths: Sequence[Optional[int]]) -> Optional[int]:
        """The last layer a forward has to run, given the last each request
        needs; None when that is all of them. Not under tensor parallelism:
        every rank must run the same layers, and a rank that failed to load a
        program would not know to stop."""
        if self.tp_size > 1 or None in depths:
            return None
        last = max(depths)
        return last if last < self.spec.n_layers - 1 else None

    def end_forward(self, ctx: ForwardCtx) -> None:
        """Take the reads a graph kept, fail the requests whose planned work did
        not run, then move this forward's captures to pinned host memory: one copy
        per (dtype, width), asynchronous on the forward stream, one event."""
        if ctx.graph is not None:
            ctx.graph.finish(ctx, self)
        for key in list(ctx.waiting):
            self._transform(ctx, key)
        for site, work in ctx.sites.items():
            edits_missed, reads_missed = ((site, part) not in ctx.done for part in ("edit", "read"))
            if edits_missed or reads_missed:
                work.fail(f"{site[1]}[{site[0]}] was not reached in this forward: a witt hook "
                          f"is inactive (see the {self.engine} log) or the model bypasses it",
                          edits=edits_missed, reads=reads_missed)
        if self.tp_rank != 0:
            ctx.stash.clear()                     # rank 0 alone returns results
        if not ctx.stash:
            return
        try:
            by_shape: Dict[Tuple, List[Tuple[torch.Tensor, List[Tuple[ReadGroup, int]]]]] = {}
            for dev, of in ctx.stash:
                by_shape.setdefault((dev.dtype, dev.shape[1]), []).append((dev, of))
            hosts, cuda = [], torch.device(self.device).type == "cuda"
            for (dtype, width), items in by_shape.items():
                dev = items[0][0] if len(items) == 1 else torch.cat([d for d, _ in items])
                hosts.append(torch.empty(dev.shape, dtype=dtype, pin_memory=cuda))
                hosts[-1].copy_(dev, non_blocking=cuda)
            event = torch.cuda.Event() if cuda else _Copied()
            event.record()
            parts = [[at for _, of in items for at in of] for items in by_shape.values()]
            if ctx.steady is not None and not ctx.live:
                ctx.steady.keep(parts, hosts, [pos for _, pos, _ in ctx.layout], event)
            else:
                positions, live = ctx.positions or ctx.steady.positions(ctx.layout), []
                for (s, rd, _), i, firsts in places(parts):
                    chunk = (positions[id(rd)], hosts[i:i + 1], firsts, [event])
                    if rd.live:
                        live.append((s.rid, _key(rd), *chunk))
                    else:
                        rd.chunks.append(chunk)
                if live:
                    mine = {rid for rid, *_ in live}   # tokens: on the host once the event completes
                    live += [(s.rid, (TOKENS, False), [(p0, p0 + n)], [ctx.tokens], [r0], [event])
                             for s, r0, p0, n in ctx.live if s.rid in mine and ctx.tokens is not None]
                    self.sender.put(self.store, live)
            self._kept += sum(h.nbytes for h in hosts)
            if self._kept >= AHEAD:
                self._kept = 0
                self.sender.put(self.store, [(s.rid, _key(rd), *chunk) for s in self.states.values()
                                             for rd in s.reads for chunk in rd.take()])
        except Exception as e:  # noqa: BLE001
            for st in ctx.states:
                st.fail(f"capture transfer failed: {e}")

    # -- site execution (called from the hooks) ----------------------------------
    # While the engine records a graph (``ctx.recording``), the graph's own work
    # runs instead: its arithmetic on static buffers, for the replays to fill.

    def plain_site(self, ctx: ForwardCtx, site: Site, x: torch.Tensor) -> None:
        """Edits then reads on a tensor that *is* the site's value."""
        if ctx.recording is not None:
            ctx.recording.plain(site, x)
            return
        work = self._enter(ctx, site, x, "edit", "read")
        if work is None:
            return
        self._guard(work, lambda g: apply_plain(x, g))
        self.read(ctx, site, work, x)

    def stream_pre(self, ctx: ForwardCtx, site: Site, c: torch.Tensor, r: torch.Tensor) -> None:
        """Edits on a residual-stream site held as contribution c + residual r."""
        if ctx.recording is not None:
            ctx.recording.stream_pre(site, c, r)
            return
        work = self._enter(ctx, site, c, "edit")
        if work is not None:
            self._guard(work, lambda g: apply_stream(c, r, g))

    def stream_post(self, ctx: ForwardCtx, site: Site, written: torch.Tensor) -> None:
        """Reads of a residual-stream site from the residual the engine just wrote."""
        if ctx.recording is not None:
            ctx.recording.stream_post(site, written)
            return
        work = self._enter(ctx, site, written, "read")
        if work is not None:
            self.read(ctx, site, work, written)

    @staticmethod
    def _enter(ctx: ForwardCtx, site: Site, x: torch.Tensor, *parts: str) -> Optional[SiteWork]:
        """The site's work, if it may run on x now: once per forward, and only on
        the full batch, since the planned rows index the whole forward."""
        work = ctx.work(site)
        if work is None:
            return None
        if any((site, part) in ctx.done for part in parts):
            work.fail(f"{site[1]}[{site[0]}] was reached twice in one forward")
            return None
        ctx.done.update((site, part) for part in parts)
        if x.shape[0] < ctx.rows:
            work.fail(f"{site[1]}[{site[0]}] holds {x.shape[0]} rows, the forward has {ctx.rows}")
            return None
        return work

    def _guard(self, work: SiteWork, fn) -> None:
        for g in work.groups:
            try:
                fn(g)
            except Exception as e:  # noqa: BLE001
                for st in g.members:
                    st.fail(f"edit failed ({g.kind}): {e}")

    def read(self, ctx: ForwardCtx, site: Site, work: SiteWork, x: torch.Tensor, stays: bool = False) -> None:
        """``stays``: ``ReadGroup.of``."""
        layer, module = site
        if module in self.shards:
            # Every rank must take part in the gather, whatever its requests' state.
            for rg in work.read_groups:
                self._take(ctx, rg, layer, _cols(self.gather(x.index_select(0, rg.rows)), rg.cols))
            return
        for rg in work.read_groups:
            if all(slot.state.error is not None for slot in rg.slots):
                continue
            try:
                rows = rg.of(_cols(x, rg.cols), stays)
                if rg.sink is not None:               # a fed-back state: stays on the device
                    rg.sink.copy_(rows[-1])
                    continue
                self._take(ctx, rg, layer, rows)
            except Exception as e:  # noqa: BLE001
                rg.fail(f"capture failed: {e}")

    def logits_site(self, ctx: ForwardCtx, normed: torch.Tensor) -> None:
        """Logits reads, from the final norm's output: only the read rows go
        through the LM head (and the model's final soft-capping)."""
        site = (self.spec.n_layers - 1, "logits")
        if ctx.recording is not None:
            ctx.recording.plain(site, normed)
            return
        work = self._enter(ctx, site, normed, "edit", "read")
        if work is not None:
            self.read_logits(ctx, site, work, normed)

    def read_logits(self, ctx: ForwardCtx, site: Site, work: SiteWork, normed: torch.Tensor,
                    stays: bool = False) -> None:
        for rg in work.read_groups:
            if self.tp_size > 1:          # vocabulary-parallel head: gather on every rank
                z = self._unembed(normed.index_select(0, rg.rows))
                ctx.stash.append((self._reduce(rg.transform, _cols(z, rg.cols)), [(rg, site[0])]))
                continue
            if all(slot.state.error is not None for slot in rg.slots):
                continue
            try:
                rows = rg.of(normed, stays)
                dt = rg.transform
                ids = None if dt is None else transforms.head_rows(dt.t, dt.args, rg.cols)
                if ids is not None:                # only the gathered tokens' logits
                    out = self._unembed(rows, ids)
                else:
                    out = self._reduce(dt, _cols(self._unembed(rows), rg.cols))
                ctx.stash.append((out, [(rg, site[0])]))
            except Exception as e:  # noqa: BLE001
                rg.fail(f"logits capture failed: {e}")

    def _unembed(self, normed: torch.Tensor, ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """LM head (vocabulary-parallel under TP: every rank takes part) and the
        model's final soft-capping. ``ids``: only those tokens' logits (n, k),
        from just their rows of the head on one rank."""
        if ids is not None and self.tp_size == 1:
            z = F.linear(normed, self.lm_head.index_select(0, ids))
        else:
            z = F.linear(normed, self.lm_head)
            if self.tp_size > 1:
                z = self.gather(z)[:, :self.spec.vocab_size]
            if ids is not None:
                z = z.index_select(1, ids)
        if self.softcap:
            z = torch.tanh(z / self.softcap) * self.softcap
        return z

    def _lens(self, rows: torch.Tensor, translator: Optional[torch.Tensor],
              ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Logits of residual-stream rows (``ids``: only those tokens'). ``forward``,
        not the module call: the final norm's hooks belong to the real stream."""
        normed = self.final_norm.forward(transforms.translate(rows, translator))
        return self._unembed(normed[0] if isinstance(normed, tuple) else normed, ids)

    def _reduce(self, dt: Optional[DeviceTransform], rows: torch.Tensor) -> torch.Tensor:
        return rows if dt is None else transforms.apply(dt.t, rows, args=dt.args, lens=self._lens)

    def _take(self, ctx: ForwardCtx, rg: ReadGroup, layer: int, rows: torch.Tensor) -> None:
        """A group's rows at a layer. Without a transform that is what was read;
        else they wait for the rows of the layers after it, until there are
        enough to fill the device: a transform takes each row by itself, and a
        few rows cost it as much as many."""
        if rg.transform is None:
            ctx.stash.append((rows, [(rg, layer)]))
            return
        key = (rg.transform, rows.shape[1])
        waiting = ctx.waiting.setdefault(key, [])
        waiting.append((rows, rg, layer))
        if sum(len(r) for r, _, _ in waiting) >= TOGETHER:
            self._transform(ctx, key)

    def _transform(self, ctx: ForwardCtx, key: Tuple[DeviceTransform, int]) -> None:
        """Run a transform on the rows that wait for it."""
        waiting = ctx.waiting.pop(key)
        try:
            rows = waiting[0][0] if len(waiting) == 1 else torch.cat([r for r, _, _ in waiting])
            ctx.stash.append((self._reduce(key[0], rows), [(rg, layer) for _, rg, layer in waiting]))
        except Exception as e:  # noqa: BLE001
            for _, rg, _ in waiting:
                rg.fail(f"capture failed: {e}")

    # -- finish ------------------------------------------------------------------
    def has(self, rid: Optional[str]) -> bool:
        return rid in self.states

    def finish_many(self, done: Sequence[Tuple[str, int]]) -> List[Dict[str, Any]]:
        """Hand over what finished requests read, and drop their states. ``done``:
        (witt id, computed positions: [0, limit) were computed). A manifest for
        each says how it ran and in which of the store's files its rows are, one
        for all of this step."""
        if not done:
            return []                              # SGLang asks after every step
        self.sender.drain()                        # what it has is with the client first
        self._steady = None                        # its tape ends here
        if self.tp_rank == 0:                      # which returns the captures
            manifests = self._manifests(done)
        else:
            manifests = [{"rid": rid, "error": getattr(self.states.pop(rid, None), "error", None)} for rid, _ in done]
        if not self.states:                        # hold no values of requests that are gone
            self.graphs.forget()
            self._kept = 0
        return manifests

    def _manifests(self, done: Sequence[Tuple[str, int]]) -> List[Dict[str, Any]]:
        # this engine process's counts since it started, shared by every request
        totals = {"plan_builds": self.plan_builds, "plan_hits": self.plan_hits,
                  "graphs_recorded": self.graphs.recorded, "graphs_recorded_s": round(self.graphs.seconds, 3)}
        manifests, rows, events = [], Rows(), {}
        for rid, limit in done:
            s = self.states.pop(rid, None)
            if s is None:
                manifests.append({"rid": rid, "error": f"{self.engine} never ran this request "
                                                       "through an instrumented forward"})
                continue
            if rid in self.sender.errors:
                s.fail(self.sender.errors.pop(rid))
            manifests.append({"rid": rid, "error": s.error, "computed": limit, "forwards": s.forwards,
                              "short_forwards": s.short_forwards, "eager_forwards": s.eager_forwards,
                              "graph_forwards": s.graph_forwards, "runtime_totals": totals})
            if s.error is None and s.reads:
                try:
                    events.update(_collect(s, limit, rows))
                except Exception as e:  # noqa: BLE001
                    rows.index.pop(rid, None)
                    manifests[-1]["error"] = f"collecting captures failed: {e}"
        if rows.index:
            self._steps += 1
            try:
                for event in events.values():
                    event.synchronize()            # the copies to the host are done
                result = {"path": self.store.put_results(f"step{os.getpid()}-{self._steps}", rows)}
            except Exception as e:  # noqa: BLE001
                result = {"error": f"writing results failed: {e}"}
            for m in manifests:
                if m["rid"] in rows.index:
                    m.update(result)
        return manifests

    def drop(self, rid: str) -> None:
        self._steady = None
        self.states.pop(rid, None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _key(rd: LoadedRead) -> Tuple[str, bool]:
    """What a read is in ``Rows``: its name, and whether it is of several layers."""
    return rd.name, not isinstance(rd.layer, int)


def _collect(s: RequestState, limit: int, rows: Rows) -> Dict[int, Any]:
    """Put into ``rows`` what a request's reads still hold, without the positions
    at or past ``limit`` (computed beyond the run). Returns the events of the
    forwards they are from, by id."""
    events, mine = {}, rows.index.setdefault(s.rid, {})
    for rd in s.reads:
        if rd.sink is not None:
            continue
        mine[_key(rd)] = []                        # also of a read that holds nothing
        for ranges, block, firsts, copied in rd.take():
            if ranges[-1][1] > limit:
                ranges = [(a, min(b, limit)) for a, b in ranges if a < limit]       # ascending: the first rows
            if ranges:
                rows.add(s.rid, _key(rd), ranges, block, firsts)
                events.update((id(event), event) for event in copied)
    return events


class Sender:
    """Rows on their way to the client while the engine runs, written to the
    store by a background thread once their copies to the host are done (their
    events), so the engine's thread never waits for it. What is queued by then
    goes into one file (fewer writes when steps are fast); files are written in
    forward order."""

    def __init__(self) -> None:
        self.errors: Dict[str, str] = {}           # rid -> why its rows were not delivered
        self._queue: "queue.Queue" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._seq = 0

    def put(self, store: Store, chunks: List[Tuple]) -> None:
        """``chunks``: what ``Rows.add`` takes, and the events."""
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="witt-sender", daemon=True)
            self._thread.start()
        self._seq += 1
        self._queue.put((store, f"{os.getpid()}-{self._seq:012d}", chunks))

    def drain(self) -> None:
        """Wait until everything queued is written."""
        if self._thread is not None:
            self._queue.join()

    def _run(self) -> None:
        while True:
            items = [self._queue.get()]
            while True:                                # whatever else is queued already
                try:
                    items.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            chunks = [chunk for _, _, of_item in items for chunk in of_item]
            try:
                for event in {id(e): e for *_, events in chunks for e in events}.values():
                    event.synchronize()
                rows = Rows()
                for *where, _ in chunks:
                    rows.add(*where)
                items[-1][0].put_events(items[-1][1], rows)
            except Exception as e:  # noqa: BLE001
                for rid, *_ in chunks:
                    self.errors.setdefault(rid, f"rows could not be delivered: {e}")
            finally:
                n, items, chunks, rows = len(items), None, None, None       # the host memory is free again
                for _ in range(n):
                    self._queue.task_done()


class _Copied:
    """The event of a synchronous copy (an engine running on the CPU)."""

    def record(self) -> None:
        pass

    def synchronize(self) -> None:
        pass


def _content_key(t: torch.Tensor) -> bytes:
    return f"{t.dtype}{tuple(t.shape)}".encode() + bytes(raw(t.cpu()))
