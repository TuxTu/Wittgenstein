"""What monitoring costs, and how soon its events arrive.

A batch of generations reads a probe projection at one layer on every
generated position: once as an ordinary read (returned with the results), once
monitored (reported while the batch runs). Reports decode throughput of each,
when the first event arrived, how events were spread over the run, and how
long after the last event the run returned.

    witt_python scripts/bench_monitor.py [--model Qwen/Qwen3-0.6B] [--engine sglang]
        [--batch 32] [--prompt 128] [--new 64] [--graph]
"""
import argparse
import statistics
import time

import torch

import witt


def batch(m, n, length, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(100, 20000, (n, length), generator=g)
    return m.prompts([row.tolist() for row in ids])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--engine", default="sglang")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--prompt", type=int, default=128)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--graph", action="store_true", help="the read's layer is graph-resident")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    from transformers import AutoConfig
    L = AutoConfig.from_pretrained(args.model).num_hidden_layers // 2
    kw = {"graph_sites": {"resid_post": [L]}} if args.graph else {}
    m = witt.load(args.model, engine=args.engine, **kw)
    u = torch.randn(1, m.spec.hidden_size)
    tokens = args.batch * (args.new - 1)

    def plain(seed):
        gg = batch(m, args.batch, args.prompt, seed).generate(args.new)
        t0 = time.perf_counter()
        witt.compute(gg[:][:][L].resid_post @ u.T)
        return time.perf_counter() - t0, None

    def monitored(seed):
        gg = batch(m, args.batch, args.prompt, seed).generate(args.new)
        mon = witt.monitor(gg, s=gg[:][:][L].resid_post @ u.T)
        t0 = time.perf_counter()
        times = [ev.time for ev in mon]
        return time.perf_counter() - t0, (times, mon.elapsed)

    plain(0), monitored(1)                           # warm-up
    rows = {"read at the end": [], "monitored": []}
    spread = []
    for r in range(args.repeats):
        rows["read at the end"].append(plain(10 + r)[0])
        dt, (times, elapsed) = monitored(20 + r)
        rows["monitored"].append(dt)
        assert len(times) == tokens, (len(times), tokens)
        spread.append((min(times), statistics.median(times), max(times), elapsed))
    print(f"{args.model} on {args.engine}{' (graph-resident read)' if args.graph else ''}: "
          f"batch {args.batch}, prompt {args.prompt}, {args.new} new tokens, read at layer {L}")
    for name, ts in rows.items():
        t = statistics.median(ts)
        print(f"  {name:16s} {t * 1e3:8.1f} ms   {tokens / t:9.0f} generated tok/s")
    ratio = statistics.median(rows["monitored"]) / statistics.median(rows["read at the end"])
    print(f"  monitored / read at the end: {ratio:.3f}")
    first, med, last, elapsed = (statistics.median(x) for x in zip(*spread))
    print(f"  events: first at {first * 1e3:.1f} ms, median {med * 1e3:.1f} ms, last {last * 1e3:.1f} ms; "
          f"run returned at {elapsed * 1e3:.1f} ms ({(elapsed - last) * 1e3:.1f} ms after the last event)")
    m.engine.close()


if __name__ == "__main__":
    main()
