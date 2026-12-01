"""Throughput of clean vs instrumented requests on one serving engine
(WITT_SERVING=sglang|vllm).

    witt_python scripts/bench.py [model] [--batch 32] [--prompt 128] [--new 64]

Every measured run uses fresh random prompts: clean requests may hit the prefix
cache, salted (instrumented) ones never do, and identical prompts would flatter
the clean baseline.
"""
import argparse
import time

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--prompt", type=int, default=128)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--engine", default="{}", help="extra engine args as JSON")
    args = ap.parse_args()

    import json
    import os

    from witt.backends import serving_engine
    from witt.backends.base import BackendRequest
    from witt.wire import Positions, WireOp, WireProgram, WireRead

    serving = os.environ.get("WITT_SERVING", "sglang")
    cls = serving_engine(serving)
    engine_args = {"dtype": "bfloat16", cls.MEMORY_ARG: 0.6, **cls.QUIET}
    if serving == "vllm":
        engine_args["max_model_len"] = 4096
    engine_args.update(json.loads(args.engine))
    with cls(args.model, **engine_args) as b:
        spec, L = b.spec, b.spec.n_layers
        steer = torch.randn(spec.hidden_size)
        open_all = Positions.range(0, None)

        def programs(P):
            return {
                "clean": lambda: WireProgram(),
                "witt, 1-row read": lambda: WireProgram(
                    reads=[WireRead("r", 0, "resid_post", Positions.list([0]))]),
                "steer 1 layer, all pos": lambda: WireProgram(
                    ops=[WireOp(L // 2, "resid_post", open_all, "add", value=steer)]),
                "steer every layer": lambda: WireProgram(
                    ops=[WireOp(l, "resid_post", open_all, "add", value=steer * 0.01)
                         for l in range(L)]),
                "read 4 layers, gen pos": lambda: WireProgram(
                    reads=[WireRead(f"r{l}", l, "resid_post", Positions.range(P - 1, None))
                           for l in (L // 4, L // 2, 3 * L // 4, L - 1)]),
                "read all layers, all pos": lambda: WireProgram(
                    reads=[WireRead(f"r{l}", l, "resid_post", open_all) for l in range(L)]),
            }

        last_runtime = {}

        def measure(name, make, prompt_len, n_new):
            def batch():
                return [BackendRequest(torch.randint(100, 20000, (prompt_len,)).tolist(),
                                       make(), max_new_tokens=n_new) for _ in range(args.batch)]
            b.execute(batch())                                  # warm up this shape
            times, nbytes = [], 0
            for _ in range(args.reps):
                reqs = batch()
                t0 = time.perf_counter()
                out = b.execute(reqs)
                times.append(time.perf_counter() - t0)
                nbytes = sum(o.meta.get("bytes", 0) for o in out)
                for o in out:
                    last_runtime.update(o.meta.get("runtime", {}))
            t = sorted(times)[len(times) // 2]
            toks = args.batch * (prompt_len + n_new)
            return t, toks / t, nbytes

        for label, (P, n) in {"decode-heavy": (args.prompt, args.new),
                              "prefill-only": (4 * args.prompt, 0)}.items():
            print(f"\n{label}: batch {args.batch}, prompt {P}, new tokens {n}")
            print(f"  {'scenario':28s} {'time':>8s} {'tok/s':>9s} {'vs clean':>9s} {'captured':>10s}")
            base = None
            for name, make in programs(P).items():
                t, tps, nbytes = measure(name, make, P, n)
                base = base or t
                print(f"  {name:28s} {t * 1e3:7.0f}ms {tps:9.0f} {t / base:8.2f}x "
                      f"{nbytes / 2**20:8.1f}MB")
        print("\nscheduler runtime counters:", last_runtime)


if __name__ == "__main__":
    main()
