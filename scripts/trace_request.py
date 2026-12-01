"""Trace steered generations through a serving engine (the A11 lab).

    sbatch -q devel --gpus=1 -t 20 -o logs/trace-%j.out \
        --wrap "source scripts/env.sh && witt_python scripts/trace_request.py"
    WITT_SERVING=vllm sbatch ...                      # the same on vLLM

Runs three requests through the backend directly (as tests/test_serving.py
does) and prints each one's manifest (``res.meta``): how many forwards it took
part in, how many ran eagerly and how many inside CUDA graphs, and the
runtime's plan cache (``runtime_totals``: counts since the engine started,
shared by every request). Then the same with ``graph_sites``, where a
decode-time add stays inside the graphs.

    witt_python scripts/trace_request.py [model] [--graph]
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
    graph = "--graph" in sys.argv
    model = args[0] if args else "models/tiny/qwen3"
    engine = os.environ.get("WITT_SERVING", "sglang")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("witt").setLevel("DEBUG")
    Serving = serving_engine(engine)
    engine_args = {Serving.MEMORY_ARG: 0.4, **({"log_level": "info"} if engine == "sglang" else {})}
    m = witt.load(model, engine=engine, engine_args=engine_args,
                  graph_sites={"resid_post": "all"} if graph else None)
    ids = m.prompt("The Eiffel Tower is in the city of").token_ids
    P, l = len(ids), m.n_layers // 2
    v = torch.randn(m.d_model, generator=torch.Generator().manual_seed(0))
    read = [WireRead("h", l, "resid_post", Positions.range(0, None))]
    add = WireProgram(ops=[WireOp(l, "resid_post", Positions.range(P, None), "add", value=v)], reads=read)
    put = WireProgram(ops=[WireOp(l, "resid_post", Positions.range(P, None), "set", value=v)], reads=read)
    where = f"resid_post[{l}]" + (" (graph-resident)" if graph else "")
    for label, program in ((f"add at {where}, read it, 8 new tokens", add),
                           (f"set at {where}, read it", put),
                           ("the add again: the device plan comes from the cache", add)):
        show(f"{engine}: {label}", m.engine.execute([BackendRequest(ids, program, max_new_tokens=8)])[0])
    m.engine.close()


if __name__ == "__main__":
    main()
