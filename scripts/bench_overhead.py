"""Framework overhead per variant, with a backend that does no model work.

    witt_python scripts/bench_overhead.py [models/tiny/qwen3] [--sizes 100 1000 4000]

An activation-patching sweep builds N prompts, each with one patch reading the
clean prompt, and one metric read per variant. The null backend fabricates
results instantly, so every second measured is the frontend, planner, lowering
and materialization. Engine time per variant on a GPU is ~1 ms (short prefill),
so overhead must stay well below that.
"""
import argparse
import cProfile
import pstats
import time

import torch


class NullBackend:
    """Returns zeros of the right shape for every read; generates token 0."""

    def __init__(self, spec):
        self.spec = spec

    def execute(self, requests):
        from witt.backends.base import BackendResult
        from witt.wire import WireResult
        out = []
        for r in requests:
            reads = {}
            limit = len(r.input_ids) + max(r.max_new_tokens, 1) - 1
            for rd in r.program.reads:
                p = rd.positions
                pos = p.items if p.is_explicit else torch.arange(p.start, limit if p.stop is None else p.stop)
                width = self.spec.feature_dim(rd.module) if rd.cols is None else rd.cols[1] - rd.cols[0]
                if rd.transform is not None:
                    width = rd.transform.width(width)
                reads[rd.name] = (pos, torch.zeros(len(pos), width))
            out.append(BackendResult(output_ids=[0] * r.max_new_tokens, result=WireResult(reads=reads)))
        return out


def sweep(m, n_layers, n_tokens):
    import witt
    clean = m.prompt(list(range(100, 100 + n_tokens)))
    corrupt = m.prompt(list(range(200, 200 + n_tokens)))
    t0 = time.perf_counter()
    metrics = []
    for t in range(n_tokens):
        for l in range(n_layers):
            v = m.prompt(corrupt.token_ids)
            v[t][l].resid_post = clean[t][l].resid_post
            metrics.append(v[-1].logits[11] - v[-1].logits[12])
    build = time.perf_counter() - t0
    t0 = time.perf_counter()
    witt.compute(*metrics)
    return build, time.perf_counter() - t0, dict(m.last.timings)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default="models/tiny/qwen3")
    ap.add_argument("--sizes", nargs="*", type=int, default=[100, 1000, 4000])
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    import witt
    from witt.execute import Executor
    m = witt.load(args.model, engine="torch", dtype=torch.float32, device="cpu")
    m.executor = Executor(m.spec, NullBackend(m.spec), NullBackend(m.spec))
    for n in args.sizes:
        layers = min(m.spec.n_layers, 28)
        tokens = max(1, n // layers)
        if args.profile:
            prof = cProfile.Profile()
            prof.enable()
        build, total, t = sweep(m, layers, tokens)
        if args.profile:
            prof.disable()
            pstats.Stats(prof).sort_stats("cumulative").print_stats(18)
        k = layers * tokens
        parts = " ".join(f"{a}={b * 1e3:.0f}ms" for a, b in t.items())
        print(f"{k:5d} variants: build {build * 1e6 / k:5.0f}us/variant  compute {total * 1e6 / k:5.0f}us/variant  ({parts})")


if __name__ == "__main__":
    main()
