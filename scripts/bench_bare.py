"""witt against the bare machine: the same generation by the engine alone and
through witt, with nothing edited, one prompt token edited, every token steered in
several ways, and every new token read (at one layer, at all, and through the
logit lens at all). Then prompts only, of which the bare engine makes one new
token each. One process per WHO:

    witt_python scripts/bench_bare.py WHO MODEL [--batch 32 1] [--prompts 256 1] [--prompt 128] [--new 128] [--reps 5]

    sglang, vllm             the engine alone: no witt in the process
    witt-sglang, witt-vllm   witt as a person writes it, the engine at its defaults
    witt-torch               the same on the PyTorch engine

Every repetition has fresh random prompts (no prefix is ever cached). "first" is
the first call, in which an edit's decode graph is recorded; then the median of
the others, the fastest and the slowest. Run both WHOs on the same GPU.
"""
import argparse
import statistics
import time

import torch


def ids(n, length):
    return torch.randint(100, 20000, (n, length)).tolist()


def report(args, case, fn, b):
    if args.only and not any(case.startswith(o) for o in args.only):
        return
    times = []
    for _ in range(args.reps + 1):
        t0 = time.perf_counter()
        steps = fn(b)
        times.append((time.perf_counter() - t0) * 1e3)
    first, *rest = times
    print(f"ROW {args.who:12s} {b:3d} prompts  {case:38s} {statistics.median(rest):8.1f} ms "
          f"({min(rest):.1f}-{max(rest):.1f})   first {first:8.1f} ms   {steps if type(steps) is str else ''}",
          flush=True)


def alone(args):
    if args.who == "sglang":
        import sglang as sgl
        e = sgl.Engine(model_path=args.model, mem_fraction_static=0.6, log_level="error", dtype="bfloat16")

        def generate(b, new=args.new):
            out = e.generate(input_ids=ids(b, args.prompt), sampling_params={
                "max_new_tokens": new, "temperature": 0, "ignore_eos": True})
            assert all(len(o["output_ids"]) == new for o in out)
        stop = e.shutdown
    else:
        from vllm import LLM, SamplingParams
        e = LLM(model=args.model, gpu_memory_utilization=0.6, max_model_len=4096, disable_log_stats=True,
                dtype="bfloat16")

        def generate(b, new=args.new):
            out = e.generate([{"prompt_token_ids": p} for p in ids(b, args.prompt)], SamplingParams(
                max_tokens=new, temperature=0, ignore_eos=True, detokenize=False), use_tqdm=False)
            assert all(len(o.outputs[0].token_ids) == new for o in out)
        stop = e.llm_engine.engine_core.shutdown
    for b in args.batch:
        report(args, "warm-up", generate, b)
        report(args, "generate", generate, b)
    for b in args.prompts:
        report(args, "prompts only", lambda b: generate(b, 1), b)
    stop()


def watched(engine):
    """A list that receives, for every run of the engine from now on, how it ran the first request."""
    runs, execute = [], engine.execute

    def watching(requests, *args, **kw):
        out = execute(requests, *args, **kw)
        meta = out[0].meta
        if "graph_forwards" in meta:
            runs.append(f"{meta['graph_forwards']} in a graph, {meta['eager_forwards']} eager, "
                        f"{meta['runtime_totals']['graphs_recorded']} graphs recorded")
        return out
    engine.execute = watching
    return runs


def with_witt(args):
    import witt
    engine = args.who.split("-")[1]
    m = witt.load(args.model, engine=engine, engine_args={
        "sglang": {"mem_fraction_static": 0.6, "log_level": "error"},
        "vllm": {"gpu_memory_utilization": 0.6, "max_model_len": 4096, "disable_log_stats": True}}.get(engine))
    mid, v = m.n_layers // 2, torch.randn(m.d_model) * 0.5
    B = torch.linalg.qr(torch.randn(m.d_model, 1))[0].T
    runs = watched(m.engine)

    def one_layer(gen):
        return gen[:][mid].resid_post.norm(dim=-1)

    def every_state(gen):
        return gen[:][:].resid_post

    def lens(at):
        return at.resid_post.lens().topk(5).indices

    def run(edit=None, read=None):
        def call(b):
            runs.clear()
            g = m.prompts(ids(b, args.prompt))
            if edit is not None:
                edit(g[:])
            out = g.generate(args.new)
            if read is not None:
                assert len(witt.compute([read(gen) for gen in out])) == b
            got = out.token_ids
            assert len(got) == b and all(len(t) == args.new for t in got)
            return "; ".join(runs)
        return call

    def one(h):
        h[4][mid].resid_post += v

    def add(h):
        h[witt.ALL, mid].resid_post += v

    def scale(h):
        h[witt.ALL, mid].resid_post *= 1.1

    def feature(h):
        h[witt.ALL, mid].resid_post[..., 7] = 0

    def ablate(h):
        h[witt.ALL, mid].resid_post.project_out_(B)

    def every_layer(h):
        h[witt.ALL, :].resid_post += 0.05 * v

    def prompts(edit=None, read=None):
        def call(b):
            g = m.prompts(ids(b, args.prompt))
            if edit is not None:
                edit(g[:])
            if read is None:
                return len(g.generate(1).token_ids) == b or "too few"
            assert len(witt.compute([read(p) for p in g])) == b
        return call

    for b in args.batch:
        report(args, "warm-up", run(), b)
        report(args, "generate", run(), b)
        report(args, "one prompt token += v", run(one), b)
        report(args, "every token += v", run(add), b)
        report(args, "every token *= 1.1", run(scale), b)
        report(args, "every token, one feature = 0", run(feature), b)
        report(args, "every token, a direction removed", run(ablate), b)
        report(args, "every token, every layer += v", run(every_layer), b)
        report(args, "every new token read", run(read=one_layer), b)
        report(args, "every token += v, new ones read", run(add, one_layer), b)
        report(args, "every new token read, every layer", run(read=every_state), b)
        report(args, "every new token, lens at every layer", run(read=lambda gen: lens(gen[:][:])), b)
    for b in args.prompts:
        report(args, "prompts only", prompts(), b)
        report(args, "prompts, one token += v", prompts(one), b)
        report(args, "prompts, next words read", prompts(read=lambda p: p[-1].logits.topk(5).indices), b)
        report(args, "prompts, last token read", prompts(read=lambda p: p[-1][mid].resid_post), b)
        report(args, "prompts, last token, every layer", prompts(read=lambda p: p[-1][:].resid_post), b)
        report(args, "prompts, last token, lens at every one", prompts(read=lambda p: lens(p[-1][:])), b)
        report(args, "prompts, every token read", prompts(read=lambda p: p[:][mid].resid_post), b)
    if engine != "torch":
        m.engine.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("who", choices=("sglang", "vllm", "witt-sglang", "witt-vllm", "witt-torch"))
    ap.add_argument("model")
    ap.add_argument("--batch", type=int, nargs="*", default=[32, 1])
    ap.add_argument("--prompts", type=int, nargs="*", default=[256, 1])
    ap.add_argument("--prompt", type=int, default=128)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    torch.manual_seed(0)
    t0 = time.perf_counter()
    (with_witt if args.who.startswith("witt") else alone)(args)
    print(f"### {args.who} {args.model}: {time.perf_counter() - t0:.0f} s in all", flush=True)
