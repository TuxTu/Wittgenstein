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
4. request finished                  -> wait on those events, assemble the
   captures in position order, return them inline or via the store.

Live reads (a monitor's) also leave as they are computed: at the end of each
forward their rows, and the input token at each of their positions, go to a
background thread (``LiveStream``) that waits for that forward's copy and
writes them to the store as one file. The engine never waits for it; a
finishing request waits until its rows are written, so they reach the client
before its result does.

What an adapter provides: the forward's layout (``begin_forward``: which witt
request each batch slot holds, and its first row, first position and row
count), when requests finish (``finish_many``), and, by overriding, how the
model's layers are found (``find_layers``), the tensor-parallel group
(``parallel``, ``gather``). Everything else is here.

Hot path. Each forward is planned once, on the CPU in plain integers, and its
work grouped across requests (``forward.py``, which also holds the in-place
kernels). All reads of a forward leave the GPU in one copy.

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
import time
import traceback
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from ... import edits, transforms
from ...core import arch
from ...core.sites import TORCH_ONLY_MODULES, ModelSpec
from ...wire import WireProgram, keep_latest, ranges_index, validate
from .forward import (DevicePlan, DeviceTransform, ForwardCtx, LoadedOp, LoadedRead, ReadGroup,
                      RequestState, Site, SiteWork, apply_plain, apply_stream, build_plan,
                      plan_request)
from .forward import cols as _cols
from .graph import ResidentSites
from .hooks import Binding, Passable, install, stream_join
from .store import Store, bundle_of, to_inline

log = logging.getLogger("witt.serving")

#: Results up to this size travel inline in the engine's response; larger ones
#: go through one store file per finishing step.
INLINE_LIMIT_BYTES = 1 << 16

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
        self.graph = ResidentSites()
        self._plan: Optional[DevicePlan] = None
        self.plan_builds = 0
        self.plan_hits = 0
        self.live = LiveStream()

    # -- engine-specific -------------------------------------------------------
    def parallel(self) -> Tuple[int, int, Optional[str]]:
        """(tensor-parallel rank, size, the reason this parallel setup is
        unsupported or None)."""
        return 0, 1, None

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """All-gather column shards across the tensor-parallel group."""
        raise NotImplementedError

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
        """Move every tensor of a bundle to the device in one copy per kind: edit
        values in the model dtype, bases and transform arguments in fp32, indices
        as int64. Returns, per request, its program and id(tensor) -> device view."""
        groups: Dict[Tuple[torch.dtype, torch.dtype], List[torch.Tensor]] = {}
        seen: Set[int] = set()
        # Index arguments (token ids for logprob / gather) are rebuilt per request:
        # equal ones become one device tensor, so their reads share one group.
        by_content: Dict[bytes, torch.Tensor] = {}
        alias: Dict[int, int] = {}

        def add(t: torch.Tensor, final: torch.dtype) -> None:
            if id(t) in seen:                         # shared by several requests: once
                return
            seen.add(id(t))
            if not t.is_floating_point():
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
                    add(op.value, self.dtype if op.kind in edits.ROW_VALUED else torch.float32)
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
                a, b_ = max(c0, off), min(c1, off + w)
                if a >= b_:
                    continue                          # no part of this edit lives on this rank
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
            s.reads.setdefault((r.layer, r.module), []).append(
                LoadedRead(r.name, r.positions, r.cols, dt))
            if r.live:
                s.live.add(r.name)
            s.read_names.append(r.name)
            s.chunks[r.name] = []

    def _load_feedback(self, s: RequestState, op) -> None:
        """embed[p] = source[p − 1] while generating: a device buffer the source
        site writes in one forward and the embed edit reads in the next (a
        decode step computes one position, so one row is in flight)."""
        if tuple(op.source) not in self.available:
            raise ValueError(f"feedback source {op.source[1]}[{op.source[0]}] cannot be reached")
        buf = torch.zeros(self.spec.hidden_size, dtype=self.dtype, device=self.device)
        name = f"__feedback__{len(s.sinks)}"
        s.sinks[name] = buf
        s.ops.setdefault((0, "embed"), []).insert(0, LoadedOp("set", op.positions, buf, 1.0, None))
        s.reads.setdefault(tuple(op.source), []).append(
            LoadedRead(name, op.positions.shift(-1), None, sink=buf))

    # -- forward ---------------------------------------------------------------
    def begin_forward(self, rids: Sequence[Optional[str]],
                      layout: Sequence[Tuple[int, int, int]],
                      input_ids: Optional[torch.Tensor] = None) -> Optional[ForwardCtx]:
        """Plan one forward: ``rids[i]`` is the witt id of batch slot i (None for
        an ordinary request), ``layout[i]`` its (first row, first absolute
        position, row count), ``input_ids`` the forward's token rows on the
        device (live reads report them). Returns None when no request has work
        in it."""
        op_specs: Dict[Tuple, List[Tuple]] = {}
        read_specs: Dict[Tuple, List[Tuple]] = {}
        states: List[RequestState] = []
        spans: List[Tuple[RequestState, int, int, int]] = []     # live: (state, row0, pos0, n)
        depths: List[Optional[int]] = []                 # the last layer each needs; None: all
        for rid, (row0, pos0, n) in zip(rids, layout):
            s = None if rid is None else self._state(rid)
            if s is None or s.error is not None:         # ordinary, or run as an ordinary one
                depths.append(None)
                continue
            depths.append(s.last_layer)
            try:
                plan_request(s, row0, pos0, n, op_specs, read_specs)
            except Exception as e:  # noqa: BLE001
                s.fail(f"planning failed: {e}\n{traceback.format_exc()}")
                continue
            s.forwards += 1
            states.append(s)
            if s.live and n:
                spans.append((s, row0, pos0, n))
        if not states:
            return None
        try:
            tokens = None
            if spans and input_ids is None:
                for s, *_ in spans:
                    s.fail(f"live reads report each position's token, and this {self.engine} "
                           "adapter gives no input ids")
            elif spans:
                # Copied now, asynchronously, on the forward's stream (the engine may refill its
                # input buffer later); end_forward's event covers it. No host-to-device index,
                # which would synchronize the stream: rows are picked on the host.
                top = max(r0 + n for _, r0, _, n in spans)
                cuda = input_ids.device.type == "cuda"
                host = torch.empty(top, dtype=input_ids.dtype, pin_memory=cuda)
                host.copy_(input_ids[:top], non_blocking=cuda)
                tokens = (host, [(s, r0, p0, n) for s, r0, p0, n in spans])
            # The device half (index and value tensors) depends only on which rows
            # each op touches and with which value rows — not on absolute positions.
            # In steady-state decode it is identical step after step: reuse it.
            signature = (
                tuple((k, tuple((lo, hi, id(v), v0, id(st)) for lo, hi, v, v0, st in items))
                      for k, items in op_specs.items()),
                tuple((k, tuple((id(st), name, tuple(rows)) for st, name, rows, _ in items))
                      for k, items in read_specs.items()),
            )
            plan = self._plan
            if plan is None or plan.signature != signature:
                plan = self._plan = build_plan(signature, op_specs, read_specs, self.device)
                self.plan_builds += 1
            else:
                self.plan_hits += 1
            positions = {id(plan.read_groups[k]): [pos for _, _, _, pos in items]
                         for k, items in read_specs.items()}
            stop = self._stop_after(depths)
            for s in states:
                s.short_forwards += stop is not None
            return ForwardCtx(sites=plan.sites, states=states, stop_after=stop,
                              rows=sum(n for _, _, n in layout), positions=positions, tokens=tokens)
        except Exception as e:  # noqa: BLE001 — never raise into the engine; never skip silently
            for s in states:
                s.fail(f"planning this forward failed: {e}\n{traceback.format_exc()}")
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
        """Fail the requests whose planned work did not run, then move this
        forward's captures to pinned host memory: one copy per (dtype, width),
        asynchronous on the forward stream, one event."""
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
            by_shape: Dict[Tuple, List[Tuple[torch.Tensor, ReadGroup]]] = {}
            for dev, rg in ctx.stash:
                by_shape.setdefault((dev.dtype, dev.shape[1]), []).append((dev, rg))
            placed, cuda = [], torch.device(self.device).type == "cuda"
            for (dtype, width), items in by_shape.items():
                dev = items[0][0] if len(items) == 1 else torch.cat([d for d, _ in items])
                host = torch.empty(dev.shape, dtype=dtype, pin_memory=cuda)
                host.copy_(dev, non_blocking=cuda)
                offset = 0
                for _, rg in items:
                    for slot, pos in zip(rg.slots, ctx.positions[id(rg)]):
                        placed.append((slot, pos, host[offset:offset + slot.count]))
                        offset += slot.count
            live = self._live_rows(ctx, placed)
            event = torch.cuda.Event() if cuda else _Copied()
            event.record()
            for slot, pos, view in placed:
                slot.state.chunks[slot.name].append((pos, view, event))
            if live:
                self.live.put(self.store, event, live)
        except Exception as e:  # noqa: BLE001
            for st in ctx.states:
                st.fail(f"capture transfer failed: {e}")

    @staticmethod
    def _live_rows(ctx: ForwardCtx, placed) -> Optional[Tuple]:
        """This forward's live rows: [(rid, name, position ranges, host view)],
        and its token buffer with [(rid, first row, first position, rows)] of
        the requests that have some."""
        rows = [(slot.state.rid, slot.name, pos, view) for slot, pos, view in placed
                if slot.name in slot.state.live and slot.state.error is None]
        if not rows:
            return None
        if ctx.tokens is None:
            return rows, None, []
        host, spans = ctx.tokens                       # on the host once the event completes
        mine = {rid for rid, *_ in rows}
        return rows, host, [(st.rid, r0, p0, n) for st, r0, p0, n in spans if st.rid in mine]

    # -- site execution (called from the hooks) ----------------------------------
    # Under a graph capture (``ctx.capture``) a resident site's work is fixed
    # (graph.py): add its static delta, copy the result into its capture buffer.

    def plain_site(self, ctx: ForwardCtx, site: Site, x: torch.Tensor) -> None:
        """Edits then reads on a tensor that *is* the site's value."""
        if ctx.capture:
            self.graph.record_plain(site, x)
            return
        work = self._enter(ctx, site, x, "edit", "read")
        if work is None:
            return
        self._guard(work, lambda g: apply_plain(x, g))
        self.read(ctx, work, x, site[1])

    def stream_pre(self, ctx: ForwardCtx, site: Site, c: torch.Tensor, r: torch.Tensor) -> None:
        """Edits on a residual-stream site held as contribution c + residual r."""
        if ctx.capture:
            self.graph.record_stream_pre(site, c)
            return
        work = self._enter(ctx, site, c, "edit")
        if work is not None:
            self._guard(work, lambda g: apply_stream(c, r, g))

    def stream_post(self, ctx: ForwardCtx, site: Site, written: torch.Tensor) -> None:
        """Reads of a residual-stream site from the residual the engine just wrote."""
        if ctx.capture:
            self.graph.record_stream_post(site, written)
            return
        work = self._enter(ctx, site, written, "read")
        if work is not None:
            self.read(ctx, work, written)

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

    def read(self, ctx: ForwardCtx, work: SiteWork, x: torch.Tensor,
             module: Optional[str] = None) -> None:
        if module in self.shards:
            # Every rank must take part in the gather, whatever its requests' state.
            for rg in work.read_groups:
                full = self.gather(x.index_select(0, rg.rows))
                ctx.stash.append((self._reduce(rg, _cols(full, rg.cols)), rg))
            return
        for rg in work.read_groups:
            if all(slot.state.error is not None for slot in rg.slots):
                continue
            try:
                rows = _cols(x, rg.cols).index_select(0, rg.rows)
                if rg.sink is not None:               # a fed-back state: stays on the device
                    rg.sink.copy_(rows[-1])
                    continue
                ctx.stash.append((self._reduce(rg, rows), rg))
            except Exception as e:  # noqa: BLE001
                for slot in rg.slots:
                    slot.state.fail(f"capture failed: {e}")

    def logits_site(self, ctx: ForwardCtx, normed: torch.Tensor) -> None:
        """Logits reads, from the final norm's output: only the read rows go
        through the LM head (and the model's final soft-capping)."""
        site = (self.spec.n_layers - 1, "logits")
        work = self._enter(ctx, site, normed, "edit", "read")
        if work is None:
            return
        for rg in work.read_groups:
            if self.tp_size > 1:          # vocabulary-parallel head: gather on every rank
                z = self._unembed(normed.index_select(0, rg.rows))
                ctx.stash.append((self._reduce(rg, _cols(z, rg.cols)), rg))
                continue
            if all(slot.state.error is not None for slot in rg.slots):
                continue
            try:
                rows = normed.index_select(0, rg.rows)
                dt = rg.transform
                ids = None if dt is None else transforms.head_rows(dt.t, dt.args, rg.cols)
                if ids is not None:                # only the gathered tokens' logits
                    ctx.stash.append((self._unembed(rows, ids), rg))
                else:
                    ctx.stash.append((self._reduce(rg, _cols(self._unembed(rows), rg.cols)), rg))
            except Exception as e:  # noqa: BLE001
                for slot in rg.slots:
                    slot.state.fail(f"logits capture failed: {e}")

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

    def _reduce(self, rg: ReadGroup, rows: torch.Tensor) -> torch.Tensor:
        dt = rg.transform
        return rows if dt is None else transforms.apply(dt.t, rows, args=dt.args, lens=self._lens)

    # -- finish ------------------------------------------------------------------
    def has(self, rid: Optional[str]) -> bool:
        return rid in self.states

    def finish_many(self, done: Sequence[Tuple[str, int]]) -> List[Dict[str, Any]]:
        """Assemble finished requests' captures and drop their states. ``done``:
        (witt id, computed positions: [0, limit) were computed). Small results
        travel inline; the rest of this step's results share one store file."""
        manifests, large = [], {}
        self.live.drain()                          # their live rows reach the client first
        if self.tp_rank != 0:                      # rank 0 returns the captures
            return [{"rid": rid, "error": getattr(self.states.pop(rid, None), "error", None)}
                    for rid, _ in done]
        for rid, limit in done:
            s = self.states.pop(rid, None)
            if s is None:
                manifests.append({"rid": rid, "error": f"{self.engine} never ran this request "
                                                       "through an instrumented forward"})
                continue
            t0 = time.perf_counter()
            if rid in self.live.errors:
                s.fail(self.live.errors.pop(rid))
            manifest: Dict[str, Any] = {"rid": s.rid, "error": s.error, "forwards": s.forwards,
                                        "short_forwards": s.short_forwards,
                                        "eager_forwards": s.eager_forwards,
                                        "graph_forwards": s.graph_forwards,
                                        # this engine process's counts since it started
                                        # (shared by every request), not this request's
                                        "runtime_totals": {"plan_builds": self.plan_builds,
                                                           "plan_hits": self.plan_hits,
                                                           "graph_bypasses": self.graph.bypasses}}
            manifests.append(manifest)
            if s.error is not None:
                continue
            try:
                reads, nbytes = {}, 0
                for name in s.read_names:
                    pos, data = _assemble(s.chunks[name], limit)
                    reads[name] = (pos, data)
                    nbytes += data.numel() * data.element_size()
                manifest["bytes"] = nbytes
                if nbytes <= INLINE_LIMIT_BYTES or self.store is None:
                    manifest["reads"] = {k: (to_inline(p), to_inline(d)) for k, (p, d) in reads.items()}
                else:
                    large[s.rid] = reads
            except Exception as e:  # noqa: BLE001
                manifest["error"] = f"assembling captures failed: {e}"
            manifest["finish_ms"] = (time.perf_counter() - t0) * 1e3
        if large:
            self._steps += 1
            try:
                path = self.store.put_results(f"step{os.getpid()}-{self._steps}", large)
                for m in manifests:
                    if m["rid"] in large:
                        m["path"] = path
            except Exception as e:  # noqa: BLE001
                for m in manifests:
                    if m["rid"] in large:
                        m["error"] = f"writing results failed: {e}"
        return manifests

    def prepare_graph(self, runner, max_bs: int) -> None:
        """Before the engine captures its decode graphs (graph.py)."""
        self.attach(runner)
        self.graph = ResidentSites()
        if not self.unsupported:
            self.graph.prepare(self.spec.n_layers, self.spec.hidden_size, max_bs, self.dtype, self.device)

    def drop(self, rid: str) -> None:
        self.states.pop(rid, None)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _assemble(chunks, limit: int):
    """Concatenate captures in position order; for a recomputed position keep the
    most recent capture (retraction or preemption can recompute a prefix).
    Positions at or past ``limit`` (computed beyond the run) are dropped.

    chunks: (position ranges, host rows, event) per forward, in forward order;
    the event says when a chunk's device-to-host copy is complete. Returns
    (positions, rows) that own their memory: a trimmed view must be cloned,
    because pickling a view (to send it to the client) ships its whole storage,
    and a single chunk is a view of the forward's shared pinned buffer.
    """
    kept = [(r, d, ev) for r, d, ev in chunks if r and r[0][0] < limit]
    for ev in {id(ev): ev for _, _, ev in kept}.values():
        ev.synchronize()
    if not kept:
        return torch.empty(0, dtype=torch.int64), torch.empty(0)
    ranges = [r for rs, _, _ in kept for r in rs]
    pos = ranges_index(ranges)
    data = kept[0][1].clone() if len(kept) == 1 else torch.cat([d for _, d, _ in kept])
    if all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:])):
        # The normal case: prefill chunks, then decode steps, in position order.
        # (A trimmed view must be cloned: pickling a view ships its whole storage.)
        k = int(torch.searchsorted(pos, torch.tensor(limit)))
        if k == pos.numel():
            return pos, data
        return pos[:k].clone(), data[:k].clone()
    pos, data = keep_latest(pos, data)
    keep = pos < limit
    return pos[keep], data[keep]


class LiveStream:
    """Live rows on their way to the client, written to the store by a
    background thread once each forward's copy to the host is done (its event),
    so the engine's thread never waits for it. The forwards queued by then go
    into one file (fewer writes when steps are fast); files are written in
    forward order."""

    def __init__(self) -> None:
        self.errors: Dict[str, str] = {}           # rid -> why its rows were not delivered
        self._queue: "queue.Queue" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._seq = 0

    def put(self, store: Store, event, rows: Tuple) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="witt-live", daemon=True)
            self._thread.start()
        self._seq += 1
        self._queue.put((store, f"{os.getpid()}-{self._seq:012d}", event, rows))

    def drain(self) -> None:
        """Wait until every queued forward's rows are written."""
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
            try:
                header, tensors = self._pack(items)
                items[-1][0].put_events(items[-1][1], header, tensors)
            except Exception as e:  # noqa: BLE001
                for _, _, _, (rows, _, _) in items:
                    for rid, *_ in rows:
                        self.errors.setdefault(rid, f"live rows could not be delivered: {e}")
            finally:
                for _ in items:
                    self._queue.task_done()

    @staticmethod
    def _pack(items):
        """The queued forwards' rows as one tensor per (dtype, width) and one of
        tokens, and a header saying whose rows are where: Python per request
        here is a list entry, not a tensor."""
        groups: Dict[Tuple, List] = {}                 # (dtype, width) -> [index, views, rows]
        entries, tok_parts, tok_entries, tok_at = [], [], [], 0
        for _, _, event, (rows, host, spans) in items:
            event.synchronize()
            for rid, name, pos, view in rows:
                g = groups.setdefault((view.dtype, view.shape[-1]), [len(groups), [], 0])
                entries.append([rid, name, g[0], g[2], view.shape[0], pos])
                g[1].append(view)
                g[2] += view.shape[0]
            for rid, r0, p0, n in spans:
                tok_entries.append([rid, tok_at, p0, n])
                tok_parts.append(host[r0:r0 + n])
                tok_at += n
        tensors = [torch.cat(views) if len(views) > 1 else views[0]
                   for _, views, _ in sorted(groups.values(), key=lambda g: g[0])]
        tokens = torch.cat(tok_parts).long() if tok_parts else torch.empty(0, dtype=torch.long)
        return {"entries": entries, "tokens": tok_entries}, tensors + [tokens]


class _Copied:
    """The event of a synchronous copy (an engine running on the CPU)."""

    def record(self) -> None:
        pass

    def synchronize(self) -> None:
        pass


def _content_key(t: torch.Tensor) -> bytes:
    return str(tuple(t.shape)).encode() + t.detach().cpu().contiguous().numpy().tobytes()
