"""
The vLLM plugin: the vLLM adapter of the engine-neutral runtime
(``serving/runtime.py``), for vLLM's V2 model runner (its default).

The client starts vLLM with ``worker_extension_cls`` set to ``WorkerExtension``,
vLLM's own way to add collective-RPC methods to its workers. ``witt_install``
(one RPC at start) wraps the worker's model runner:

==================================  ===============================================
wrapped                             role
==================================  ===============================================
``GPUModelRunner.execute_model``    a step that schedules a witt request runs
                                    instrumented; its captures go to host memory
``GPUModelRunner.prepare_inputs``   the batch layout: ``Runtime.begin_forward``
``dispatch_cg_and_sync_dp``         ``need_eager``: no CUDA graph for such a step,
                                    unless all its work is graph-resident
``set_forward_context``             ``skip_compiled``: run the model's Python forward,
                                    not its torch.compile'd graph, so hooks run
==================================  ===============================================

Such a step runs the CUDA kernels vLLM runs when it does not compile
(``EagerKernels``). At the first one, PyTorch hooks go on the module instances
``witt/core/arch.py`` anchors (``serving/hooks.py``). A step without witt
requests is untouched: compiled and CUDA-graphed, and the hooks never run (the
compiled graph was traced before they existed). A request
is a witt request when its ``SamplingParams.extra_args`` carries its witt id
(``KEY``).

Graph-resident sites (``graph_sites``, ``serving/graph.py``) need the forward
vLLM captures to contain the hooks: no torch.compile, FULL decode graphs, which
``witt_install`` captures again once the hooks are in. vLLM picks a step's graph
before laying out its batch, so the choice is per program: a step whose witt
requests only add and read at resident sites replays its graph.

``witt_take`` (one RPC after ``generate`` returns) assembles the captures of
the call's requests.

The wrapped names are vLLM internals: check them after every vLLM upgrade with
scripts/check_hooks.py.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ...core import arch
from ..serving.forward import ForwardCtx
from ..serving.runtime import Runtime

log = logging.getLogger("witt.vllm")

#: SamplingParams.extra_args key holding a request's witt id.
KEY = "witt"
#: What the client passes as vLLM's ``worker_extension_cls``.
EXTENSION = f"{__name__}.WorkerExtension"
#: The V2 model runner's module; its two functions below are wrapped there.
RUNNER_MODULE = "vllm.v1.worker.gpu.model_runner"
WRAPPED = ("GPUModelRunner.execute_model", "GPUModelRunner.prepare_inputs",
           "dispatch_cg_and_sync_dp", "set_forward_context")


class VLLMRuntime(Runtime):
    engine = "vLLM"
    layouts = arch.VLLM
    default_layout = arch.VLLM_DEFAULT

    def __init__(self) -> None:
        super().__init__()
        self.ids: Dict[str, str] = {}      # vLLM request id -> witt id
        self.active = False                # the current step schedules a witt request
        self.eager = False                 # ... and runs eagerly, instrumented
        self.full_graph = False            # ... or replays a FULL graph with resident work

    def find_layers(self, model, hf_config):
        # vLLM's Transformers backend runs transformers' modules on (1, tokens, d).
        self.batch_first = type(model).__name__.startswith("Transformers")
        return super().find_layers(model, hf_config)

    def parallel(self) -> Tuple[int, int, Optional[str]]:
        from vllm.distributed import parallel_state as ps
        problems = [f"{name}={g().world_size}" for name, g in (
            ("pipeline parallelism", ps.get_pp_group), ("data parallelism", ps.get_dp_group),
            ("decode context parallelism", ps.get_dcp_group),
            ("prefill context parallelism", ps.get_pcp_group)) if g().world_size > 1]
        problem = ("witt supports tensor parallelism only; got " + ", ".join(problems)) if problems else None
        return ps.get_tensor_model_parallel_rank(), ps.get_tensor_model_parallel_world_size(), problem

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        from vllm.distributed import tensor_model_parallel_all_gather
        return tensor_model_parallel_all_gather(x.contiguous(), dim=-1)

    def admit(self, so) -> bool:
        """Note this step's new witt requests; True when the step schedules any."""
        for new in so.scheduled_new_reqs:
            sp = new.sampling_params
            wid = (sp.extra_args or {}).get(KEY) if sp is not None else None
            if wid:
                self.ids[new.req_id] = wid
        for rid in so.finished_req_ids:
            self.ids.pop(rid, None)
        return bool(self.ids) and any(r in self.ids for r in so.num_scheduled_tokens)

    def begin(self, runner, batch) -> Optional[ForwardCtx]:
        """InputBatch: request i's tokens are rows query_start_loc[i].. of the
        forward, at positions num_computed_tokens[i].."""
        self.attach(runner)
        n = batch.num_reqs
        wids = [self.ids.get(r) for r in batch.req_ids[:n]]
        qsl, nct, nst = batch.query_start_loc_np, batch.num_computed_tokens_np, batch.num_scheduled_tokens
        ctx = self.begin_forward(wids, [(int(qsl[i]), int(nct[i]), int(nst[i])) for i in range(n)],
                                 getattr(batch, "input_ids", None))
        if ctx is not None:
            for st in ctx.states:
                if self.eager and not runner.model_config.enforce_eager:
                    st.eager_forwards += 1         # this step left the compiled, graphed path
                elif not self.eager and not self.full_graph:
                    self.graph.bypasses += 1       # resident work, run eagerly (a prefill)
        return ctx

    def resident(self, so) -> bool:
        """Whether every witt request this step schedules has only graph-resident
        work (adds and reads at resident sites), wherever its positions fall."""
        if not self.graph:
            return False
        sites = self.graph.sites
        for rid in so.num_scheduled_tokens:
            wid = self.ids.get(rid)
            if wid is None:
                continue
            s = self._state(wid)
            if s.error is not None or any(
                    site not in sites or any(op.kind != "add" for op in ops) for site, ops in s.ops.items()) \
                    or any(site not in sites or any(r.sink is not None for r in reads)
                           for site, reads in s.reads.items()):
                return False
        return True


RUNTIME = VLLMRuntime()


class WorkerExtension:
    """Mixed into vLLM's worker class (``worker_extension_cls``)."""

    def witt_install(self) -> str:
        """Wrap this worker's model runner. Returns "ok" or why it cannot be."""
        return install(self.model_runner)

    def witt_take(self, done: Sequence[Tuple[str, int]]) -> List[Dict]:
        """Manifests of finished requests: (witt id, computed positions) each."""
        return RUNTIME.finish_many([(wid, int(limit)) for wid, limit in done])


def install(runner) -> str:
    import importlib
    try:
        mr = importlib.import_module(RUNNER_MODULE)
    except ImportError as e:
        return f"vLLM's V2 model runner is not available: {e}"
    if not isinstance(runner, mr.GPUModelRunner):
        return (f"witt needs vLLM's V2 model runner (VLLM_USE_V2_MODEL_RUNNER=1); this worker "
                f"runs {type(runner).__module__}.{type(runner).__name__}")
    if runner.vllm_config.speculative_config is not None:
        return "speculative decoding is not supported"
    if getattr(runner, "_witt", False):
        return "ok"
    _wrap_module(mr)
    execute_model, prepare_inputs = runner.execute_model, runner.prepare_inputs
    kernels = EagerKernels(runner.model)
    problem = _capture_resident_sites(runner)
    if problem:
        return problem

    def instrumented_execute_model(scheduler_output, *args, **kwargs):
        if kwargs.get("dummy_run") or not RUNTIME.admit(scheduler_output):
            return execute_model(scheduler_output, *args, **kwargs)
        # vLLM picks this step's CUDA graph before it lays the batch out, so the
        # choice is made here, from the programs alone: the step keeps its graph
        # only if every witt request in it does nothing but graph-resident work.
        RUNTIME.eager = not RUNTIME.resident(scheduler_output)
        RUNTIME.active, RUNTIME.full_graph = True, False
        if RUNTIME.eager:
            kernels.__enter__()
        try:
            out = execute_model(scheduler_output, *args, **kwargs)
        finally:
            ctx, RUNTIME.ctx = RUNTIME.ctx, None
            if RUNTIME.eager:
                kernels.__exit__(None, None, None)
            RUNTIME.active = RUNTIME.eager = RUNTIME.full_graph = False
        if ctx is not None:
            if ctx.graph:
                RUNTIME.graph.finish(ctx, RUNTIME.read)
            RUNTIME.end_forward(ctx)
        return out

    def instrumented_prepare_inputs(*args, **kwargs):
        batch = prepare_inputs(*args, **kwargs)
        if RUNTIME.active:
            try:
                RUNTIME.ctx = RUNTIME.begin(runner, batch)
                if RUNTIME.ctx is not None and RUNTIME.full_graph:
                    RUNTIME.graph.fill(RUNTIME.ctx)   # the replay reads these buffers
            except Exception:  # noqa: BLE001 — never break the engine
                log.exception("witt: begin_forward failed; running this forward unmodified")
        return batch

    runner.execute_model = instrumented_execute_model
    runner.prepare_inputs = instrumented_prepare_inputs
    runner._witt = True
    return "ok"


def _capture_resident_sites(runner) -> Optional[str]:
    """CUDA-graph-resident sites (``WITT_GRAPH_SITES``, ``serving/graph.py``): the
    hooks must be in the forward vLLM captures, so the model must not be
    torch.compile'd and its decode graphs must be FULL. vLLM captured them at
    start, before the hooks existed: capture them again, with the resident
    sites' kernels in."""
    import os
    from vllm.config import CompilationMode
    from ..serving.graph import ENV_GRAPH_SITES
    if not os.environ.get(ENV_GRAPH_SITES):
        return None
    cc = runner.compilation_config
    if cc.mode != CompilationMode.NONE or cc.cudagraph_mode.has_piecewise_cudagraphs() \
            or not cc.cudagraph_mode.has_full_cudagraphs():
        return ("graph-resident sites need compilation_config={'mode': 0, 'cudagraph_mode': "
                f"'FULL_DECODE_ONLY'}} (the hooks must be in the captured forward); got mode "
                f"{cc.mode}, cudagraph_mode {cc.cudagraph_mode}")
    if runner.cudagraph_manager is None or not runner.cudagraph_manager.needs_capture():
        return "graph-resident sites: this engine captures no decode CUDA graphs"
    RUNTIME.prepare_graph(runner, cc.max_cudagraph_capture_size)
    if not RUNTIME.graph:
        return None
    runner.cudagraph_manager.release_graphs()
    RUNTIME.ctx = RUNTIME.graph.capture_ctx()
    try:
        runner.capture_model()
    finally:
        RUNTIME.ctx = None
    log.info("witt: %d CUDA-graph-resident sites captured", len(RUNTIME.graph.sites))
    return None


class EagerKernels:
    """While a step runs uncompiled: the kernels vLLM itself runs when it does
    not compile. Compiling, it leaves its custom ops on their PyTorch code and
    its IR ops on their native implementations, for Inductor to fuse; run
    eagerly, that code is many small kernels (decode 2.2x slower than vLLM's
    own eager mode). Restored after the step, so compiled steps are untouched.
    Nothing to switch when vLLM does not compile."""

    def __init__(self, model) -> None:
        import vllm.ir as ir
        from vllm.model_executor.custom_op import CustomOp
        from vllm.platforms import current_platform

        self.ops: List[Tuple[torch.nn.Module, object]] = []
        self.priorities: List[Tuple[object, List[str]]] = []
        self._saved: List = []
        self._stack = None
        import os
        if not current_platform.is_cuda() or os.environ.get("WITT_VLLM_EAGER_KERNELS", "1") == "0":
            return
        for m in model.modules():
            if (isinstance(m, CustomOp) and type(m).forward_cuda is not CustomOp.forward_cuda
                    and m._forward_method != m.forward_cuda and not _picks_own_kernel(type(m))):
                self.ops.append((m, m.forward_cuda))
        for name in dir(ir.ops):
            op = getattr(ir.ops, name)
            if isinstance(op, ir.op.IrOp):
                eager = [p for p in ("vllm_c", "native") if p in op.impls and op.impls[p].supported]
                if eager != op.get_priority():
                    self.priorities.append((op, eager))
        log.info("witt: eager steps switch %d custom ops to forward_cuda (%s) and %d IR ops",
                 len(self.ops), ", ".join(sorted({type(m).__name__ for m, _ in self.ops})),
                 len(self.priorities))

    def __enter__(self):
        import contextlib
        self._stack = contextlib.ExitStack()
        for op, priority in self.priorities:
            self._stack.enter_context(op.set_priority(priority))
        self._saved = [(m, m._forward_method) for m, _ in self.ops]
        for m, fast in self.ops:
            m._forward_method = fast
        return self

    def __exit__(self, *exc) -> None:
        for m, method in self._saved:
            m._forward_method = method
        self._stack.close()


def _picks_own_kernel(cls) -> bool:
    """A custom op that sets its implementation itself when constructed (e.g.
    Qwen3-Next's ChunkGatedDeltaRule: FlashInfer on Hopper, Triton elsewhere)
    keeps it: its ``forward_cuda`` need not run on this GPU."""
    import inspect
    from vllm.model_executor.custom_op import CustomOp
    for c in cls.__mro__:
        if c is CustomOp:
            return False
        init = c.__dict__.get("__init__")
        if init is not None:
            try:
                if "_forward_method" in inspect.getsource(init):
                    return True
            except (OSError, TypeError):
                return True                    # unknown: leave it as vLLM set it
    return False


def _wrap_module(mr) -> None:
    """Steps that schedule a witt request: no CUDA graph, no compiled graph."""
    if getattr(mr, "_witt", False):
        return
    dispatch, forward_context = mr.dispatch_cg_and_sync_dp, mr.set_forward_context

    def dispatch_cg_and_sync_dp(*args, **kwargs):
        if RUNTIME.eager:
            kwargs["need_eager"] = True
        desc, sync = dispatch(*args, **kwargs)
        if RUNTIME.active and not RUNTIME.eager:
            from vllm.config import CUDAGraphMode
            # FULL: the graph replays, resident deltas from the static buffers.
            # Otherwise (a prefill) the uncompiled forward runs the hooks.
            RUNTIME.full_graph = desc.cg_mode == CUDAGraphMode.FULL
        return desc, sync

    def set_forward_context(*args, **kwargs):
        if RUNTIME.eager:
            kwargs["skip_compiled"] = True
        return forward_context(*args, **kwargs)

    mr.dispatch_cg_and_sync_dp = dispatch_cg_and_sync_dp
    mr.set_forward_context = set_forward_context
    mr._witt = True
