"""Trace steered generations through a serving engine (the A11 lab).

    sbatch -q devel --gpus=1 -t 20 -o logs/trace-%j.out \
        --wrap "source scripts/env.sh && witt_python scripts/trace_request.py"
    WITT_SERVING=vllm sbatch ...                      # the same on vLLM

Runs three requests through the backend directly (as tests/test_serving.py
does) and prints each one's manifest (``res.meta``): how many forwards it took
part in, how many ran eagerly and how many inside CUDA graphs, and the
runtime's totals (``runtime_totals``: counts since the engine started, shared
by every request: plans built and reused, graphs recorded and used). The first
steps of a kind run eagerly; when it keeps coming, a graph with it is recorded
and the rest replay that (``serving/graph.py``). ``WITT_GRAPH_AFTER=never`` in
the environment: never.

    witt_python scripts/trace_request.py [model]
"""
import json
import logging
import os
import sys

import torch

import witt
from witt.backends import serving_engine
from witt.backends.base import BackendRequest
from witt.wire import Positions, WireOp, WireProgram, WireRead


def show(label: str, res) -> None:
    meta = {k: v for k, v in res.meta.items() if k != "reads"}
    print(f"\n### {label}\noutput_ids={res.output_ids}\n{json.dumps(meta, indent=1, default=str)}")


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    model = args[0] if args else "models/tiny/qwen3"
    engine = os.environ.get("WITT_SERVING", "sglang")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("witt").setLevel("DEBUG")
    Serving = serving_engine(engine)
    engine_args = {Serving.MEMORY_ARG: 0.4, **({"log_level": "info"} if engine == "sglang" else {})}
    m = witt.load(model, engine=engine, engine_args=engine_args)
    ids = m.prompt("The Eiffel Tower is in the city of").token_ids
    P, l = len(ids), m.n_layers // 2
    v = torch.randn(m.d_model, generator=torch.Generator().manual_seed(0))
    read = [WireRead("h", l, "resid_post", Positions.range(0, None))]
    add = WireProgram(ops=[WireOp(l, "resid_post", Positions.range(P, None), "add", value=v)], reads=read)
    put = WireProgram(ops=[WireOp(l, "resid_post", Positions.range(P, None), "set", value=v)], reads=read)
    where = f"resid_post[{l}]"
    for label, program in ((f"add at {where}, read it, 8 new tokens", add),
                           (f"set at {where}, read it", put),
                           ("the add again: in the graph from its first new token on", add)):
        show(f"{engine}: {label}", m.engine.execute([BackendRequest(ids, program, max_new_tokens=8)])[0])
    m.engine.close()


if __name__ == "__main__":
    main()
