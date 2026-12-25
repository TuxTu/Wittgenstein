"""
The SGLang plugin: the SGLang adapter of the engine-neutral runtime
(``serving/runtime.py``). Installed through SGLang's own plugin framework:

    [project.entry-points."sglang.srt.plugins"]
    witt = "witt.backends.sglang.plugin:register"

SGLang calls ``load_plugins()`` first thing in every process (engine, scheduler,
detokenizer), so ``register`` runs before any model is loaded. It modifies no
SGLang source. It registers AROUND hooks with ``HookRegistry``:

=====================================================  ==========================================
target                                                 role
=====================================================  ==========================================
``ModelRunner.forward``                                open/close the per-forward context
``StageBoundary.prepare``                              resid_pre/mid/post, attn_out, mlp_out
``layer_boundary.residual.batch.final_norm``           last layer's mlp_out/resid_post, final_norm
``DecodeCudaGraphRunner.can_run_graph``                a step with work: a graph that holds it, else eager
``DecodeCudaGraphRunner._resolve_lora_variant``        name that graph, for the replay (``graphs.py``)
``PrefillCudaGraphRunner.can_run_graph``               a prefill with work runs eagerly
``SchedulerOutputStreamer.build_additional_...``       return captures in ``meta_info["witt"]``
``SchedulerOutputStreamer.is_request_level_...``       emit them once, at finish
=====================================================  ==========================================

and, when a model is first instrumented, PyTorch hooks on the module instances
``witt/core/arch.py`` anchors (``serving/hooks.py``): attn_z, router_logits,
mlp_act everywhere, and the residual stream of models without stage boundaries.

An instrumented request's SGLang ``rid`` is its witt id. A forward in which it
has nothing to edit or read is not instrumented: SGLang runs it as its own.
Every hook's fast path for such a forward is one attribute read
(``RUNTIME.ctx``): the
scheduler runs forwards on one thread (overlap scheduling uses CUDA streams, not
threads), so a plain attribute is correct — and, unlike a ContextVar, safe for
graph capture to trace.
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import torch

from ...core import arch
from ...wire import computed_limit
from ..serving import hooks
from ..serving.forward import ForwardCtx
from ..serving.runtime import Runtime
from ..serving.store import is_witt_rid
from . import RESULT_KEY, graphs

log = logging.getLogger("witt.sglang")


class SGLangRuntime(Runtime):
    engine = "SGLang"
    layouts = arch.SGL

    def __init__(self) -> None:
        super().__init__()
        self.decoder = None                      # SGLang's decode runner, once a step asked it
        self.replay: Optional[graphs.Replay] = None     # it, set up for this forward's graph

    def find_layers(self, model, hf_config):
        """Models built on stage boundaries: their decoder layers carry
        ``attn_boundary``/``ffn_boundary``, whose ``prepare`` hook reads and edits
        the residual stream the same way for every such model. Others: the
        architecture table."""
        layers = _staged_layers(model)
        if layers is None:
            return super().find_layers(model, hf_config)
        seen = set()
        for i, layer in enumerate(layers):
            for attr, tag in (("attn_boundary", ("attn", i)), ("ffn_boundary", ("ffn", i))):
                b = getattr(layer, attr)
                if id(b) in seen:
                    raise ValueError("stage boundaries are shared across layers")
                seen.add(id(b))
                b._witt_tag = tag
        n = len(layers)
        joins = [(hooks.stream_join(stage, i), i) for i in range(n) for stage in ("attn", "ffn")]
        joins += [(hooks.stream_join("attn", n), n), (((n - 1, "final_norm"),), n)]
        self.available.update({site: i for sites, i in joins for site in sites if site is not None})
        return layers, arch.SGL_STAGED

    def parallel(self) -> Tuple[int, int, Optional[str]]:
        """Tensor parallelism is supported; pipeline, data and DP-attention are not."""
        try:
            from sglang.srt.runtime_context import get_parallel
            p = get_parallel()
        except Exception:  # noqa: BLE001
            return 0, 1, None
        problems = []
        for attr, name in (("pp_size", "pipeline parallelism"), ("dp_size", "data parallelism")):
            v = getattr(p, attr, 1)
            if v not in (None, 1):
                problems.append(f"{name}={v}")
        tp, attn_tp = getattr(p, "tp_size", 1) or 1, getattr(p, "attn_tp_size", None)
        if attn_tp not in (None, tp):
            problems.append(f"DP attention (attn_tp_size={attn_tp} != tp_size={tp})")
        problem = ("witt supports tensor parallelism only; got " + ", ".join(problems)) if problems else None
        return int(getattr(p, "tp_rank", 0) or 0), int(tp), problem

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        from sglang.srt.distributed.communication_op import tensor_model_parallel_all_gather
        return tensor_model_parallel_all_gather(x.contiguous(), dim=-1)

    def agreed(self, ok: bool) -> bool:
        if self.tp_size == 1:
            return ok
        from sglang.srt.distributed.parallel_state import get_tp_group
        failed = torch.tensor([0 if ok else 1])
        torch.distributed.all_reduce(failed, group=get_tp_group().cpu_group)
        return int(failed) == 0

    def graph_sizes(self):
        return graphs.sizes(self.decoder)

    def record_graph(self, graph) -> None:
        graphs.record(self, self.decoder, graph)

    def drop_graph(self, graph) -> None:
        graphs.drop(graph)

    def begin(self, runner, fb) -> Optional[ForwardCtx]:
        rids = getattr(fb, "rids", None)
        if not rids or not any(is_witt_rid(r) for r in rids):
            return None
        self.attach(runner)
        wids = [r if is_witt_rid(r) else None for r in rids]
        try:
            layout = _layout(fb)
        except Exception as e:  # noqa: BLE001
            self.fail(wids, f"unsupported forward mode: {e}")
            return None
        ctx = self.begin_forward(wids, layout)
        if ctx is not None:
            self.take_tokens(ctx, getattr(fb, "input_ids", None))
        return ctx


RUNTIME = SGLangRuntime()


# ---------------------------------------------------------------------------
# Forward context
# ---------------------------------------------------------------------------

def _model_runner_forward(orig, self, forward_batch, *args, **kwargs):
    if RUNTIME.ctx is not None or getattr(self, "is_draft_worker", False):
        return orig(self, forward_batch, *args, **kwargs)
    try:
        ctx = RUNTIME.begin(self, forward_batch)
    except Exception:  # noqa: BLE001 — never break the engine
        log.exception("witt: begin_forward failed; running this forward unmodified")
        ctx = None
    if ctx is None:
        return orig(self, forward_batch, *args, **kwargs)
    RUNTIME.ctx = ctx
    try:
        out = orig(self, forward_batch, *args, **kwargs)
    finally:
        RUNTIME.ctx = None
        if RUNTIME.replay is not None:
            RUNTIME.replay.close()
            RUNTIME.replay = None
    RUNTIME.end_forward(ctx)
    return out


def _eager(ctx) -> bool:
    for st in ctx.states:
        st.eager_forwards += 1
    return False


def _prefill_graph_gate(orig, self, forward_batch, *args, **kwargs):
    ctx = RUNTIME.ctx
    if ctx is not None:
        return _eager(ctx)
    return orig(self, forward_batch, *args, **kwargs)


def _decode_graph_gate(orig, self, forward_batch, *args, **kwargs):
    """May this decode step replay a CUDA graph? With work, one that holds it,
    recorded here if its kind of step keeps coming, and filled with its values."""
    ctx = RUNTIME.ctx
    if ctx is None:
        return orig(self, forward_batch, *args, **kwargs)
    if not orig(self, forward_batch, *args, **kwargs):
        return _eager(ctx)
    RUNTIME.decoder = self
    graph = RUNTIME.graph_for(ctx, forward_batch.batch_size)
    if graph is None:
        return _eager(ctx)
    RUNTIME.replay = graphs.Replay(self, graph)
    return True


def _graph_variant(orig, self, *args, **kwargs):
    ctx = RUNTIME.ctx
    if ctx is not None and ctx.graph is not None:
        return ctx.graph.engine.label
    return orig(self, *args, **kwargs)


# ---------------------------------------------------------------------------
# Residual-stream sites at stage boundaries
# ---------------------------------------------------------------------------

def _pre(ctx: ForwardCtx, stream, hidden, comp_site, stream_site):
    """Apply component edits/reads and stream edits before SGLang's add+norm.

    Returns (hidden, read_done): read_done means the stream site was already
    read here (no separate contribution exists), so the post-read is skipped.
    """
    pending = getattr(stream, "pending", None) if stream is not None else None
    if pending is None:
        # The stream is a single tensor: the embedding at layer 0, or a stream a
        # producer already wrote. Its components are not separable here.
        hooks.not_separable(ctx, comp_site)
        RUNTIME.plain_site(ctx, stream_site, hidden)
        return hidden, True
    if pending.owed is not None:
        hidden = stream.complete(hidden)  # finish an outstanding reduction first
    if not pending.update.is_plain_add:
        for site in (comp_site, stream_site):
            work = ctx.work(site) if site else None
            if work is not None:
                work.fail(f"{site[1]}[{site[0]}]: residual update is not a plain add")
        return hidden, True
    return hidden, hooks.join(RUNTIME, ctx, comp_site, stream_site, pending.value, stream.residual)


def _stage_prepare(orig, self, hidden_states, forward_batch, *args, **kwargs):
    ctx = RUNTIME.ctx
    tag = getattr(self, "_witt_tag", None)
    if ctx is None or tag is None:
        return orig(self, hidden_states, forward_batch, *args, **kwargs)
    comp_site, stream_site = hooks.stream_join(*tag)
    if ctx.work(stream_site) is None and (comp_site is None or ctx.work(comp_site) is None):
        return orig(self, hidden_states, forward_batch, *args, **kwargs)
    hidden_states, read_done = _pre(
        ctx, forward_batch.residual_stream, hidden_states, comp_site, stream_site)
    out = orig(self, hidden_states, forward_batch, *args, **kwargs)
    if not read_done:
        stream = forward_batch.residual_stream
        if stream is not None and stream.residual is not None:
            RUNTIME.stream_post(ctx, stream_site, stream.residual)
    return out


def _final_norm(orig, hidden_states, forward_batch, layernorm, capture=None, **kwargs):
    ctx = RUNTIME.ctx
    spec = RUNTIME.spec
    if ctx is None or spec is None:
        return orig(hidden_states, forward_batch, layernorm, capture, **kwargs)
    last = spec.n_layers - 1
    comp_site, stream_site = hooks.stream_join("attn", spec.n_layers)
    out_site, logits_site = (last, "final_norm"), (last, "logits")
    if all(ctx.work(s) is None for s in (comp_site, stream_site, out_site, logits_site)):
        return orig(hidden_states, forward_batch, layernorm, capture, **kwargs)
    hidden_states, read_done = _pre(
        ctx, forward_batch.residual_stream, hidden_states, comp_site, stream_site)

    def read_then_capture(value, *a, **k):          # the stream, as SGLang writes it
        RUNTIME.stream_post(ctx, stream_site, value)
        if capture is not None:
            capture(value, *a, **k)

    cap = capture
    if not read_done and ctx.work(stream_site) is not None:
        if kwargs.get("finalize_norm") is not None:
            ctx.work(stream_site).fail("resid_post at the last layer is fused into a MoE finalize",
                                       edits=False)
        else:
            cap = read_then_capture
    out = orig(hidden_states, forward_batch, layernorm, cap, **kwargs)
    if isinstance(out, torch.Tensor):
        if ctx.work(out_site) is not None:
            RUNTIME.plain_site(ctx, out_site, out)
        if ctx.work(logits_site) is not None:
            RUNTIME.logits_site(ctx, out)
    return out


# ---------------------------------------------------------------------------
# Returning captures
# ---------------------------------------------------------------------------

def _build_additional_customized_info(orig, self, reqs):
    out = orig(self, reqs) or {}
    if not any(RUNTIME.has(r.rid) for r in reqs):
        return out
    done = [r for r in reqs if RUNTIME.has(r.rid) and r.finished()]
    try:
        manifests = {m["rid"]: m for m in RUNTIME.finish_many(
            [(r.rid, _computed_positions(r)) for r in done])}
    except Exception as e:  # noqa: BLE001
        for r in done:
            RUNTIME.drop(r.rid)
        manifests = {r.rid: {"rid": r.rid, "error": f"finish failed: {e}"} for r in done}
    out[RESULT_KEY] = [[manifests[r.rid]] if r.rid in manifests else [] for r in reqs]
    return out


def _is_request_level_key(orig, self, key):
    return key == RESULT_KEY or orig(self, key)


# ---------------------------------------------------------------------------
# SGLang's batch
# ---------------------------------------------------------------------------

def _layout(fb) -> List[Tuple[int, int, int]]:
    """(first row, first absolute position, row count) per request, in rid order."""
    mode = fb.forward_mode
    if mode.is_idle():
        return [(0, 0, 0)] * len(fb.rids)
    if mode.is_decode():
        seq = fb.seq_lens_cpu if fb.seq_lens_cpu is not None else fb.seq_lens
        return [(i, n - 1, 1) for i, (n, _) in enumerate(zip(seq.tolist(), fb.rids))]
    if mode.is_target_verify() or getattr(mode, "is_draft_extend", lambda: False)():
        raise RuntimeError("speculative decoding is not supported")
    if mode.is_extend():
        ext = fb.extend_seq_lens_cpu
        pre = fb.extend_prefix_lens_cpu
        if ext is None:
            ext = fb.extend_seq_lens.tolist()
            pre = fb.extend_prefix_lens.tolist()
        out, row = [], 0
        for e, p in zip(ext, pre):
            out.append((row, int(p), int(e)))
            row += int(e)
        return out
    raise RuntimeError(f"forward mode {mode}")


def _computed_positions(req) -> int:
    """Positions [0, limit) were computed for this request.

    The last generated token is never fed back, so a request with prompt length
    P and n outputs computed positions [0, P + n - 1). Overlap scheduling may run
    one extra decode step after the finish; its capture is excluded here so the
    result does not depend on the scheduler mode.
    """
    out = getattr(req, "output_ids_through_stop", None)
    if out is None:
        out = req.output_ids
    return computed_limit(len(req.origin_input_ids), len(out))


def _staged_layers(model):
    """The ModuleList whose entries carry attn/ffn stage boundaries."""
    for module in model.modules():
        if isinstance(module, torch.nn.ModuleList) and len(module) > 0:
            first = module[0]
            if hasattr(first, "attn_boundary") and hasattr(first, "ffn_boundary"):
                return module
    return None


# ---------------------------------------------------------------------------

#: SGLang target -> AROUND hook. The targets are SGLang internals: check them
#: after every SGLang upgrade with scripts/check_hooks.py.
HOOKS = {
    "sglang.srt.model_executor.model_runner.ModelRunner.forward": _model_runner_forward,
    "sglang.srt.layers.layer_boundary.stage.StageBoundary.prepare": _stage_prepare,
    "sglang.srt.layers.layer_boundary.residual.batch.final_norm": _final_norm,
    "sglang.srt.model_executor.runner.decode_cuda_graph_runner."
    "DecodeCudaGraphRunner.can_run_graph": _decode_graph_gate,
    "sglang.srt.model_executor.runner.decode_cuda_graph_runner."
    "DecodeCudaGraphRunner._resolve_lora_variant": _graph_variant,
    "sglang.srt.model_executor.runner.prefill_cuda_graph_runner."
    "PrefillCudaGraphRunner.can_run_graph": _prefill_graph_gate,
    "sglang.srt.managers.scheduler_components.output_streamer."
    "SchedulerOutputStreamer.build_additional_customized_info": _build_additional_customized_info,
    "sglang.srt.managers.scheduler_components.output_streamer."
    "SchedulerOutputStreamer.is_request_level_customized_info_key": _is_request_level_key,
}


def register() -> None:
    """Entry point for SGLang's plugin loader. Runs in every SGLang process."""
    from sglang.srt.managers.scheduler_components import output_streamer
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    output_streamer.SchedulerOutputStreamer.has_additional_customized_info = True
    for target, fn in HOOKS.items():
        HookRegistry.register(target, fn, HookType.AROUND)
