"""Research workloads end to end: where the time goes.

    witt_python scripts/bench_workloads.py MODEL [--engine sglang|vllm|torch] [--only NAME ...]

Each workload reports wall time split into: building the frontend objects
(Python), planning, lowering, each backend, and materializing values.
"""
import argparse
import json
import time

import torch


def split(m, build_s, total_s):
    t = dict(getattr(m, "last", None).timings) if getattr(m, "last", None) else {}
    parts = " ".join(f"{k}={v * 1e3:.0f}ms" for k, v in t.items())
    return f"total {total_s:6.2f}s  build {build_s * 1e3:.0f}ms  {parts}"


def patching(m, args):
    from witt.methods.patching import activation_patching
    clean, corrupt = "The Eiffel Tower is located in the city of", "The Colosseum is located in the city of"
    t0 = time.perf_counter()
    res = activation_patching(m, clean, corrupt, lambda p: p[-1].logits[11] - p[-1].logits[12])
    total = time.perf_counter() - t0
    n = res.effects.numel()
    return f"{n} variants ({n / total:.0f}/s)  " + split(m, 0, total)


def attribution(m, args):
    from witt.methods.patching import attribution_patching
    t0 = time.perf_counter()
    attribution_patching(m, "The Eiffel Tower is located in the city of",
                         "The Colosseum is located in the city of",
                         lambda p: p[-1].logits[11] - p[-1].logits[12])
    total = time.perf_counter() - t0
    tb = getattr(m.executor.torch, "backend", m.executor.torch)
    return f"checkpointed={getattr(tb, 'checkpointed', None)}  " + split(m, 0, total)


def rl_step(m, args):
    import witt
    B, n = args.batch, args.new
    w = torch.zeros(m.spec.hidden_size, requires_grad=True)
    t0 = time.perf_counter()
    g = m.prompts([f"Story {i}: once upon a time" for i in range(B)])
    g[:][witt.GEN][m.spec.n_layers // 2].resid_post += w
    gens = g.generate(n, temperature=1.0)
    build = time.perf_counter() - t0
    gens.token_ids                                          # the rollout runs here
    rollout = time.perf_counter() - t0 - build
    lp = witt.compute(gens.logprob())
    (-lp.sum()).backward()
    total = time.perf_counter() - t0
    return f"B={B} n={n} rollout {rollout:.2f}s  replay+backward {total - build - rollout:.2f}s  " + split(m, build, total)


def rl_memory(m, args):
    """Replay + backward of 8x longer rollouts, with decoder layers checkpointed
    or not: peak GPU memory of the gradient stage, and its time."""
    import witt
    B, n = args.batch, args.new * 8
    w = torch.zeros(m.spec.hidden_size, requires_grad=True)
    g = m.prompts([f"Story {i}: once upon a time" for i in range(B)])
    g[:][witt.GEN][m.spec.n_layers // 2].resid_post += w
    gens = g.generate(n, temperature=1.0)
    gens.token_ids                                       # the rollout, outside the measurement
    tb = getattr(m.executor.torch, "backend", m.executor.torch)
    out = [f"B={B} n={n}"]
    for ckpt in (False, True):
        tb.checkpoint = ckpt
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t0 = time.perf_counter()
        try:
            (-witt.compute(gens.logprob()).sum()).backward()
        except torch.cuda.OutOfMemoryError:
            out.append(f"checkpoint={ckpt}: out of memory")
            continue
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - base) / 2**30
        out.append(f"checkpoint={ckpt}: {time.perf_counter() - t0:.2f}s peak +{peak:.2f} GiB")
    tb.checkpoint = "auto"
    torch.cuda.empty_cache()
    return "  ".join(out)


def collection(m, args):
    from witt.methods.collect import collect
    import tempfile
    texts = [" ".join(f"word{(i * 7 + j) % 97}" for j in range(args.prompt)) for i in range(args.collect)]
    L, d = m.spec.n_layers, m.spec.hidden_size
    layers = [L // 4, L // 2, 3 * L // 4, L - 1]
    basis = torch.linalg.qr(torch.randn(d, 8))[0].T
    out = []
    for label, select in (("full", {f"h{l}": (lambda l: lambda p: p[:, l].resid_post)(l) for l in layers}),
                          ("proj8", {f"h{l}": (lambda l: lambda p: p[:, l].resid_post @ basis.T)(l)
                                     for l in layers})):
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.perf_counter()
            collect(m, texts, select, tmp, batch=args.batch * 8)
            total = time.perf_counter() - t0
        tokens = len(texts) * args.prompt
        out.append(f"{label}: {tokens / total:.0f} tok/s")
    return "  ".join(out)


def steer_decode(m, args):
    """Generation through the frontend: clean, steered at one layer, steered and
    reading every generated position. The gap is the cost of decoding eagerly."""
    import witt
    B, n, L = 32, 64, m.spec.n_layers
    v = torch.randn(m.spec.hidden_size) * 0.5
    out = []
    for label in ("clean", "steer", "steer+read"):
        g = m.prompts([f"Story {i}: once upon a time" for i in range(B)])
        if label != "clean":
            g[:][witt.GEN][L // 2].resid_post += v
        t0 = time.perf_counter()
        gens = g.generate(n)
        if label == "steer+read":
            witt.compute(*[gen[:][L - 1].resid_post for gen in gens])
        else:
            gens.token_ids
        dt = time.perf_counter() - t0
        out.append(f"{label} {B * n / dt:.0f} tok/s")
    return "  ".join(out)


def lens_decode(m, args):
    """Latent-reasoning readout: the logit lens's top-5 tokens at every layer for
    every generated position, reduced on the device, against plain generation."""
    import witt
    B, n = 32, 64
    out = []
    for label in ("generate", "lens top-5, all layers"):
        g = m.prompts([f"Question {i}: what is the capital of France? Answer:" for i in range(B)])
        t0 = time.perf_counter()
        gens = g.generate(n)
        if label == "generate":
            gens.token_ids
        else:
            tops = [gen[:][:].resid_post.lens().topk(5)[1] for gen in gens]   # (n-1, L, 5) each
            witt.compute(*tops)
        dt = time.perf_counter() - t0
        out.append(f"{label} {B * n / dt:.0f} tok/s")
    return "  ".join(out)


WORKLOADS = {"patching": patching, "attribution": attribution, "rl_step": rl_step,
             "rl_memory": rl_memory, "collection": collection, "steer_decode": steer_decode,
             "lens_decode": lens_decode}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--engine", default="torch")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--new", type=int, default=16)
    ap.add_argument("--prompt", type=int, default=64)
    ap.add_argument("--collect", type=int, default=512)
    ap.add_argument("--engine-args", default="{}")
    ap.add_argument("--graph-sites", default=None, help='e.g. {"resid_post": "all"}')
    args = ap.parse_args()
    import witt
    kw = {}
    if args.engine != "torch":
        from witt.backends import serving_engine
        cls = serving_engine(args.engine)
        engine_args = {cls.MEMORY_ARG: 0.5, **cls.QUIET}
        if args.engine == "vllm":
            engine_args["max_model_len"] = 4096
        kw = dict(engine_args={**engine_args, **json.loads(args.engine_args)},
                  graph_sites=json.loads(args.graph_sites) if args.graph_sites else None)
    m = witt.load(args.model, engine=args.engine, **kw)
    for name in args.only or WORKLOADS:
        WORKLOADS[name](m, args)                     # warm up: compile, graphs, caches
        print(f"{name:12s} {WORKLOADS[name](m, args)}", flush=True)


if __name__ == "__main__":
    main()
