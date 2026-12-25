"""
The vLLM plugin: the vLLM adapter of the engine-neutral runtime
(``serving/runtime.py``), for vLLM's V2 model runner (its default).

The client starts vLLM with ``worker_extension_cls`` set to ``WorkerExtension``,
vLLM's own way to add collective-RPC methods to its workers. ``witt_install``
(one RPC at start) wraps the worker's model runner:

=========================================  ========================================
wrapped                                    role
=========================================  ========================================
``GPUModelRunner.execute_model``           notes the step's witt requests; after it,
                                           their captures go to host memory
``GPUModelRunner.gather_batch_req_state``  the batch layout: ``Runtime.begin_forward``
``dispatch_cg_and_sync_dp``                a step with work: a decode graph that holds
                                           it (``graphs.py``), else no CUDA graph
``GPUModelRunner.prepare_inputs``          the step's input tokens, for live reads
``set_forward_context``                    ``skip_compiled``, eagerly: run the model's
                                           Python forward, not its torch.compile'd
                                           graph, so hooks run
=========================================  ========================================

A request is a witt request when its ``SamplingParams.extra_args`` carries its
witt id (``KEY``). A step in which none has something to edit or read is
untouched: compiled and CUDA-graphed, and witt's hooks never run (the compiled
forward was traced before they existed). An eager step runs the CUDA kernels
vLLM runs when it does not compile (``EagerKernels``), and so does the recording
of a graph with edits and reads. At the first step with a witt request, PyTorch
hooks go on the module instances ``witt/core/arch.py`` anchors
(``serving/hooks.py``).

``witt_take`` (one RPC after ``generate`` returns) hands over the captures of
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
from . import graphs

log = logging.getLogger("witt.vllm")

#: SamplingParams.extra_args key holding a request's witt id.
KEY = "witt"
#: What the client passes as vLLM's ``worker_extension_cls``.
EXTENSION = f"{__name__}.WorkerExtension"
#: The V2 model runner's module; its two functions below are wrapped there.
RUNNER_MODULE = "vllm.v1.worker.gpu.model_runner"
WRAPPED = ("GPUModelRunner.execute_model", "GPUModelRunner.gather_batch_req_state",
           "GPUModelRunner.prepare_inputs", "dispatch_cg_and_sync_dp", "set_forward_context")


class VLLMRuntime(Runtime):
    engine = "vLLM"
    layouts = arch.VLLM
    default_layout = arch.VLLM_DEFAULT

    def __init__(self) -> None:
        super().__init__()
        self.ids: Dict[str, str] = {}      # vLLM request id -> witt id
        self.runner = None
        self.kernels: Optional[EagerKernels] = None
        self.active = False                # the current step schedules a witt request
        self.eager = False                 # ... with work, and runs eagerly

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

    def agreed(self, ok: bool) -> bool:
        if self.tp_size == 1:
            return ok
        from vllm.distributed import parallel_state as ps
        failed = torch.tensor([0 if ok else 1])
        torch.distributed.all_reduce(failed, group=ps.get_tp_group().cpu_group)
        return int(failed) == 0

    def graph_sizes(self):
        return graphs.sizes(self.runner.cudagraph_manager)

    def record_graph(self, graph) -> None:
        graphs.record(self, self.runner, self.kernels, graph)

    def drop_graph(self, graph) -> None:
        graphs.drop(graph)

    def _lens(self, *args) -> torch.Tensor:
        if self.eager:
            return super()._lens(*args)
        with self.kernels:                         # after a replay: the kernels of an eager step
            return super()._lens(*args)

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

    def begin(self, batch) -> Optional[ForwardCtx]:
        """``batch`` (BatchReqState): the scheduled requests in batch order. Each
        one's tokens are the next rows of the forward, from its first position
        not computed yet."""
        self.attach(self.runner)
        firsts = self.runner.req_states.num_computed_tokens_np[batch.idx_mapping_np]
        layout, row = [], 0
        for first, n in zip(firsts.tolist(), batch.num_scheduled_tokens.tolist()):
            layout.append((row, first, n))
            row += n
        return self.begin_forward([self.ids.get(r) for r in batch.req_ids], layout)

    def go_eager(self, ctx: ForwardCtx) -> None:
        self.eager = True
        self.kernels.__enter__()
        if not self.runner.model_config.enforce_eager:
            for st in ctx.states:
                st.eager_forwards += 1             # this step left the compiled, graphed path

    def finish_step(self) -> Optional[ForwardCtx]:
        ctx, self.ctx, self.active = self.ctx, None, False
        if self.eager:
            self.kernels.__exit__(None, None, None)
            self.eager = False
        return ctx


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
    RUNTIME.runner, RUNTIME.kernels = runner, EagerKernels(runner.model)
    execute_model, gather, prepare_inputs = (runner.execute_model, runner.gather_batch_req_state,
                                             runner.prepare_inputs)

    def instrumented_execute_model(scheduler_output, *args, **kwargs):
        if kwargs.get("dummy_run") or not RUNTIME.admit(scheduler_output):
            return execute_model(scheduler_output, *args, **kwargs)
        RUNTIME.active = True
        try:
            out = execute_model(scheduler_output, *args, **kwargs)
        finally:
            ctx = RUNTIME.finish_step()
        if ctx is not None:
            RUNTIME.end_forward(ctx)
        return out

    def instrumented_gather(*args, **kwargs):
        """The first thing a step does, before it picks a graph: so the choice
        can follow from the work this very step has."""
        batch, uniform = gather(*args, **kwargs)
        if RUNTIME.active and batch is not None:
            try:
                RUNTIME.ctx = RUNTIME.begin(batch)
            except Exception:  # noqa: BLE001 — never break the engine
                log.exception("witt: begin_forward failed; running this forward unmodified")
        return batch, uniform

    def instrumented_prepare_inputs(*args, **kwargs):
        batch = prepare_inputs(*args, **kwargs)
        if RUNTIME.ctx is not None:
            RUNTIME.take_tokens(RUNTIME.ctx, getattr(batch, "input_ids", None))
        return batch

    runner.execute_model = instrumented_execute_model
    runner.gather_batch_req_state = instrumented_gather
    runner.prepare_inputs = instrumented_prepare_inputs
    runner._witt = True
    return "ok"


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

        self.tables = OwnTables(model)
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
        self.tables.put()
        return self

    def __exit__(self, *exc) -> None:
        self.tables.take()
        for m, method in self._saved:
            m._forward_method = method
        self._stack.close()


class OwnTables:
    """While a step runs uncompiled: tables of its own for the model's modules.

    Run uncompiled, a module may convert one of its tables (gpt-oss's rotary
    embedding has it in fp32) to the dtype it meets and keep the copy instead.
    vLLM's graphs, recorded before, still read the memory of the first, which is
    free then: wrong tokens, or a crash. So the model gets its tables back after
    the step, and the next uncompiled step those of the last one, which witt's
    graphs read."""

    def __init__(self, model) -> None:
        self.theirs = [(m._buffers, name, table) for m in model.modules()
                       for name, table in m._buffers.items() if table is not None]
        self.ours: Dict[int, torch.Tensor] = {}              # index in ``theirs`` -> what a step made of it

    def put(self) -> None:
        for i, table in self.ours.items():
            tables, name, _ = self.theirs[i]
            tables[name] = table

    def take(self) -> None:
        for i, (tables, name, theirs) in enumerate(self.theirs):
            if tables.get(name) is not theirs:
                self.ours[i] = tables[name]
                tables[name] = theirs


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
    """A step with work: a decode graph that holds it, or neither CUDA graph nor
    compiled forward."""
    if getattr(mr, "_witt", False):
        return
    dispatch, forward_context = mr.dispatch_cg_and_sync_dp, mr.set_forward_context

    def dispatch_cg_and_sync_dp(manager, num_reqs, *args, **kwargs):
        ctx = RUNTIME.ctx
        desc, sync = dispatch(manager, num_reqs, *args, **kwargs)
        if ctx is None:
            return desc, sync
        if desc in graphs.descriptors(manager).values():       # vLLM would replay a graph here
            graph = RUNTIME.graph_for(ctx, num_reqs)
            if graph is not None:
                return graph.engine.desc, sync
        RUNTIME.go_eager(ctx)
        return dispatch(manager, num_reqs, *args, **{**kwargs, "need_eager": True})

    def set_forward_context(*args, **kwargs):
        if RUNTIME.eager:
            kwargs["skip_compiled"] = True
        return forward_context(*args, **kwargs)

    mr.dispatch_cg_and_sync_dp = dispatch_cg_and_sync_dp
    mr.set_forward_context = set_forward_context
    mr._witt = True
