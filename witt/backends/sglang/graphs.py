"""
witt's decode graphs (``serving/graph.py``) in SGLang's decode runner.

``DecodeCudaGraphRunner`` keeps one CUDA graph per ``ShapeKey``: a batch size
and variants (with LoRA, ``variant_label`` tells its graphs apart). A graph of
witt's is one more variant. ``capture_one_shape`` records it exactly as SGLang
records its own at start, on the same dummy batch (row 0 of its pools, which it
keeps free for this), except that the forward runs in the graph's context. To
replay it, ``_resolve_lora_variant`` answers with its label.

One thing must be kept apart. Some attention backends hold a batch size's
attention plan in objects created when its graph was recorded (FlashInfer's
wrappers), found by batch size alone: ``decode_cuda_graph_metadata[bs]``. While
a graph of witt's replays, its own are there; then SGLang's again (``Replay``).
"""
from __future__ import annotations

import functools
import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

from ..serving.graph import EditGraph, free, keeping

_labels = itertools.count()


@dataclass
class Recorded:
    """``EditGraph.engine``: where SGLang's runner has the graph."""
    runner: Any
    label: str
    plans: List[Tuple[Dict, int, Any]]          # (table, batch size, the graph's own entry)
    made: List[Any] = field(default_factory=list)    # PyTorch's object for it


def sizes(runner) -> Sequence[int]:
    """The batch sizes ``runner`` records, or none when its graphs vary in more
    than the batch size (LoRA variants, attention variants, prefill-decode
    multiplexing, several tokens a request): those steps stay eager."""
    plain = (runner is not None and runner.captured_req_width == 1
             and not (runner.disable_padding or runner.record_nolora_graph or runner.enable_pdmux
                      or runner.ragged_verify_mode or runner.enable_two_batch_overlap)
             and runner.attention_graph_variants is None
             and isinstance(getattr(runner.backend, "_graphs", None), dict))
    return runner.capture_bs if plain else ()


def record(rt, runner, graph: EditGraph) -> None:
    """Record ``graph``, as ``DecodeCudaGraphRunner.capture`` does for each of its sizes."""
    from sglang.srt.distributed.parallel_state import graph_capture
    from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
    from sglang.srt.model_executor.runner_utils.pool import get_or_create_global_graph_capture_stream

    forward = runner.model_runner.model.forward

    @functools.wraps(forward)                    # SGLang looks at its signature
    def recorded(*args, **kwargs):
        graph.begin_run()
        return forward(*args, **kwargs)

    label = f"witt-{next(_labels)}"
    tables = _tables(runner.attn_backend)
    theirs = [(t, graph.size, t.get(graph.size)) for t in tables]
    graph.engine = Recorded(runner, label, [])
    # The recorded forward really runs: on the values a graph starts from, not
    # on what the last batch left in the input buffers.
    runner.buffers.seq_lens.fill_(runner.seq_len_fill_value)
    runner.buffers.seq_lens_cpu.fill_(runner.seq_len_fill_value)
    runner.buffers.reset_index_buffers()
    ctx, rt.ctx = rt.ctx, graph.context()
    try:
        with keeping(graph.engine.made), model_capture_mode(), \
                graph_capture(stream=get_or_create_global_graph_capture_stream()) as capture, \
                runner.backend.capture_session(capture.stream):
            runner.capture_one_shape(graph.size, recorded, None, label, None)
    finally:
        rt.ctx = ctx
        graph.engine.plans = [(t, graph.size, t.get(graph.size)) for t in tables]
        _put(theirs)


def drop(graph: EditGraph) -> None:
    import torch
    at = graph.engine
    if at is None:
        return
    torch.cuda.synchronize()                     # it may still be running
    backend = at.runner.backend
    for kept in (backend._graphs, backend._outputs):
        for key in [k for k in kept if k.variant_label == at.label]:
            del kept[key]
    free(at.made)
    for table, size, plans in at.plans:
        if plans is table.get(size):             # this backend makes none of its own: SGLang's
            continue
        for plan in plans if isinstance(plans, (list, tuple)) else [plans]:
            # SGLang ties ``partial(fast_plan, plan)`` to the plan itself: a cycle,
            # so its 8 MB would wait for a garbage collection.
            for name in ("begin_forward", "plan"):
                getattr(plan, "__dict__", {}).pop(name, None)
    graph.engine = None


class Replay:
    """For one forward, SGLang's runner set up for ``graph``: padded to its batch
    size, with its attention plans, and those prepared step by step (the option
    ``SGLANG_ENABLE_METADATA_GLUE_GRAPH`` records that per batch size too)."""

    def __init__(self, runner, graph: EditGraph):
        self.runner = runner
        self.theirs = [(t, size, t.get(size)) for t, size, _ in graph.engine.plans]
        self.bs, self.glue = runner.capture_bs, runner._metadata_glue
        runner.capture_bs, runner._metadata_glue = [graph.size], None
        _put(graph.engine.plans)

    def close(self) -> None:
        self.runner.capture_bs, self.runner._metadata_glue = self.bs, self.glue
        _put(self.theirs)


def _put(plans) -> None:
    for table, size, entry in plans:
        if entry is None:
            table.pop(size, None)
        else:
            table[size] = entry


def _tables(backend) -> List[Dict]:
    """The per-batch-size tables of an attention backend and of those inside it."""
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    found, seen, todo = [], set(), [backend]
    while todo:
        b = todo.pop()
        if id(b) in seen:
            continue
        seen.add(id(b))
        for name, value in vars(b).items():
            if name == "decode_cuda_graph_metadata" and isinstance(value, dict):
                found.append(value)
            inner = value if isinstance(value, (list, tuple)) else (value,)
            todo.extend(v for v in inner if isinstance(v, AttentionBackend))
    return found
