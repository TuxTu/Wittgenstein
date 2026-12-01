"""Where a many-small-request call spends its time on a serving engine
(WITT_SERVING=sglang|vllm): the same short prefills as plain requests, with one
read each, and with a patch and a read each. The differences are witt's
per-request cost.

    witt_python scripts/bench_engine.py [MODEL] [--n 300] [--tokens 9]
"""
import argparse
import os
import time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--tokens", type=int, default=9)
    args = ap.parse_args()
    from witt.backends import serving_engine
    from witt.backends.base import BackendRequest
    from witt.transforms import Transform
    from witt.wire import Positions, WireOp, WireProgram, WireRead

    serving = os.environ.get("WITT_SERVING", "sglang")
    cls = serving_engine(serving)
    extra = {"max_model_len": 4096} if serving == "vllm" else {}
    eng = cls(args.model, dtype="bfloat16", **{cls.MEMORY_ARG: 0.5}, **cls.QUIET, **extra)
    s, P, n = eng.spec, args.tokens, args.n
    last, mid = s.n_layers - 1, s.n_layers // 2
    ids = [[100 + (7 * i + j) % 5000 for j in range(P)] for i in range(n)]
    v = torch.randn(s.hidden_size)
    read = WireRead("m", last, "logits", Positions.list([P - 1]), transform=Transform.gather([11, 12]))
    programs = {
        "plain": lambda i: WireProgram(),
        "read": lambda i: WireProgram(reads=[read]),
        "patch+read": lambda i: WireProgram(
            ops=[WireOp(mid, "resid_post", Positions.list([i % P]), "set", value=v)], reads=[read]),
    }
    for label, make in programs.items():
        reqs = [BackendRequest(x, make(i)) for i, x in enumerate(ids)]
        eng.execute(reqs)                                   # warm up
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            eng.execute(reqs)
            times.append(time.perf_counter() - t0)
        best = min(times)
        print(f"{label:12s} {n} requests x {P} tokens: {best * 1e3:7.1f} ms  "
              f"({n / best:.0f} req/s, {best / n * 1e3:.2f} ms/request)", flush=True)
    eng.close()


if __name__ == "__main__":
    main()
