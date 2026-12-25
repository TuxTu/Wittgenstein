"""
witt's decode graphs (``serving/graph.py``) in vLLM's graph manager.

``ModelCudaGraphManager`` keeps one CUDA graph per ``BatchExecutionDescriptor``:
a batch size, and what else its graphs vary in. A graph of witt's has a
descriptor of its own, vLLM's for that batch size plus a label. ``capture``
records it exactly as vLLM records its own at start, on the same dummy batch
(its block tables point at the null block), except that the forward runs in the
graph's context and uncompiled: vLLM's compiled forward does not contain witt's
hooks. To replay it, the step's dispatch answers with its descriptor
(``plugin.py``).
"""
from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Sequence

from ..serving.graph import EditGraph, free, keeping

_labels = itertools.count()


@dataclass
class Recorded:
    """``EditGraph.engine``: where vLLM's manager has the graph."""
    manager: Any
    desc: Any
    made: List[Any] = field(default_factory=list)    # PyTorch's object for it


def descriptors(manager) -> Dict[int, Any]:
    """Batch size -> vLLM's descriptor of a plain decode step: one token a
    request, no LoRA adapter, no microbatches. {}: it decodes without graphs."""
    from vllm.config.compilation import CUDAGraphMode
    descs = manager._capture_descs.get(CUDAGraphMode.FULL, ()) if manager is not None else ()
    return {d.num_reqs: d for d in descs
            if d.uniform_token_count == 1 and d.num_active_loras == 0 and d.num_ubatches == 1}


def sizes(manager) -> Sequence[int]:
    return sorted(descriptors(manager))


def record(rt, runner, kernels, graph: EditGraph) -> None:
    """Record ``graph``, as ``GPUModelRunner.capture_model`` does for each of its sizes."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu import cudagraph_utils

    manager = runner.cudagraph_manager
    theirs = descriptors(manager)[graph.size]
    desc = _descriptor()(**{f.name: getattr(theirs, f.name) for f in fields(theirs)},
                         witt=f"witt-{next(_labels)}")
    graph.engine = Recorded(manager, desc)
    forward_context, progress = cudagraph_utils.set_forward_context, cudagraph_utils.tqdm

    def uncompiled(*args, **kwargs):                 # vLLM opens one around every run
        graph.begin_run()
        return forward_context(*args, **{**kwargs, "skip_compiled": True})

    descs, manager._capture_descs = manager._capture_descs, {CUDAGraphMode.FULL: [desc]}
    cudagraph_utils.set_forward_context = uncompiled
    cudagraph_utils.tqdm = lambda one, **_: one      # no progress bar for a single graph
    ctx, rt.ctx = rt.ctx, graph.context()
    try:
        with keeping(graph.engine.made), kernels:
            manager.capture(runner.model, runner.model_state, runner.input_buffers,
                            runner.intermediate_tensors, runner.block_tables, runner.attn_groups,
                            runner.kv_cache_config,
                            use_aux_hidden_state_outputs=runner.use_aux_hidden_state_outputs)
    finally:
        rt.ctx = ctx
        manager._capture_descs = descs
        cudagraph_utils.set_forward_context, cudagraph_utils.tqdm = forward_context, progress


def drop(graph: EditGraph) -> None:
    import torch
    at = graph.engine
    if at is None:
        return
    torch.cuda.synchronize()                         # it may still be running
    at.manager.graphs.pop(at.desc, None)
    free(at.made)
    graph.engine = None


@functools.lru_cache(maxsize=None)
def _descriptor():
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

    @dataclass(frozen=True)
    class WittDescriptor(BatchExecutionDescriptor):
        witt: str = ""                               # two graphs of one size are two descriptors
    return WittDescriptor
